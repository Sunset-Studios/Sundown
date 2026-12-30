#include "common.wgsl"
#include "reflections/ssr_common.wgsl"
#if BVH_REFLECTIONS
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#else
#include "lighting_common.wgsl"
#endif

@group(1) @binding(0) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_smra: texture_2d<f32>;
@group(1) @binding(2) var nearest_depth: texture_2d<f32>;
@group(1) @binding(3) var out_raycast_hit: texture_storage_2d<rgba16float, write>;

#if BVH_REFLECTIONS
@group(1) @binding(4) var<uniform> batch: RTGIBatch;
@group(1) @binding(5) var<storage, read_write> ray_work: array<RTGITraceWork>;
@group(1) @binding(6) var depth_texture: texture_2d<f32>;
@group(1) @binding(7) var motion_texture: texture_2d<f32>;
@group(1) @binding(8) var albedo_texture: texture_2d<f32>;
@group(1) @binding(9) var<storage, read_write> reflection_dispatch: array<atomic<u32>>;
var<workgroup> active_rays: atomic<u32>;
var<workgroup> active_base: u32;
#else
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
#endif

// R2 steps decorrelate GGX directions from the four receiver phases without Halton loops.
const SSR_R2_STEP = vec2<f32>(0.754877666, 0.569840296);
// Retries for ray direction when the sampled direction goes below the surface. Lower = faster, 4 is a good balance.
const SSR_RAY_DIR_RETRIES = 4u;
// Maximum number of steps to trace the ray.
const SSR_MAX_STEPS = 96u;

// Stratify azimuth and GGX radius within each 2x2 trace tile. A shared
// rotation preserves the strata while R2 advances them between frames.
fn ssr_sequence(cell: vec2<u32>, width: u32) -> vec2<f32> {
    let tile = (cell.x >> 1u) + (cell.y >> 1u) * width;
    let rotation = vec2<f32>(rand_float(hash(tile)), rand_float(hash(tile ^ 0x9E3779B9u)));
    let stratum = vec2<u32>(cell.x & 1u, cell.y & 1u);
    let offset = vec2<f32>(0.5, 0.25) * f32(stratum.x) + vec2<f32>(0.25, 0.5) * f32(stratum.y);
    return rotation + offset + f32(u32(frame_info.frame_index) & 4095u) * SSR_R2_STEP;
}

fn clip_to_projected_sample(clip: vec4<f32>) -> vec3<f32> {
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(
        ndc.x * 0.5 + 0.5,
        -ndc.y * 0.5 + 0.5,
        ndc.z
    );
}

// Device depth and UV both vary affinely along the projected segment. Recover
// world travel with reciprocal clip W only after locating a mip-zero crossing.
fn ssr_segment_distance(s: f32, t0: f32, t1: f32, w0: f32, w1: f32) -> f32 {
    return mix(t0 / w0, t1 / w1, s) / mix(1.0 / w0, 1.0 / w1, s);
}

fn ssr_depth_slope(coord: vec2<i32>, axis: vec2<i32>, edge: vec2<i32>, depth: f32, tolerance: f32) -> f32 {
    let forward = textureLoad(depth_texture, min(coord + axis, edge), 0).r - depth;
    let backward = depth - textureLoad(depth_texture, max(coord - axis, vec2<i32>(0)), 0).r;
    let slope = select(backward, forward, abs(forward) < abs(backward));
    return select(0.0, slope, abs(slope) <= tolerance && forward * backward > 0.0);
}

fn trace_hiz(
    origin: vec3<f32>,
    ray_dir: vec3<f32>,
    view_index: u32,
    roughness: f32,
    resolution: vec2<u32>,
) -> vec3<f32> {
    let miss = vec3<f32>(-1.0, -1.0, 0.0);
    let min_trace_distance = 0.05 + roughness * 0.15;
    let max_trace_distance = mix(50.0, 16.0, roughness);
    let view_projection = view_buffer[view_index].view_projection_matrix;
    let clip_origin = view_projection * vec4<f32>(origin, 1.0);
    let clip_direction = view_projection * vec4<f32>(ray_dir, 0.0);
    let clip_start = clip_origin + clip_direction * min_trace_distance;
    if clip_start.w <= 1e-5 || clip_start.z < 0.0 { return miss; }

    var end_t = max_trace_distance;
    if clip_direction.w < 0.0 {
        end_t = min(end_t, (clip_origin.w - 1e-5) / -clip_direction.w);
    }
    if clip_direction.z < 0.0 {
        end_t = min(end_t, clip_origin.z / -clip_direction.z);
    }
    if end_t <= min_trace_distance { return miss; }
    let clip_end = clip_origin + clip_direction * end_t;
    let start = clip_to_projected_sample(clip_start);
    let finish = clip_to_projected_sample(clip_end);
    let velocity = finish - start;
    if any(start < vec3<f32>(0.0)) || any(start >= vec3<f32>(1.0)) { return miss; }

    let direction = sign(velocity.xy);
    let inv_velocity = 1.0 / max(abs(velocity.xy), vec2<f32>(1e-12));
    let pixel_velocity = max(abs(velocity.x) * f32(resolution.x), abs(velocity.y) * f32(resolution.y));
    let step_epsilon = 0.001 / max(pixel_velocity, 1.0);
    var limit = 1.0;
    let bounds = select(vec2<f32>(0.0), vec2<f32>(1.0), direction > vec2<f32>(0.0));
    let exit_s = abs(bounds - start.xy) * inv_velocity;
    if direction.x != 0.0 { limit = min(limit, exit_s.x); }
    if direction.y != 0.0 { limit = min(limit, exit_s.y); }
    if velocity.z > 0.0 { limit = min(limit, (1.0 - start.z) / velocity.z); }

    let max_level = min(6u, textureNumLevels(nearest_depth));
    var level = max_level;
    var s = 0.0;
    for (var i = 0u; i < SSR_MAX_STEPS; i++) {
        if s >= limit { break; }
        let grid_size = select(vec2<f32>(resolution), vec2<f32>(textureDimensions(nearest_depth, max(1u, level) - 1u)), level > 0u);
        let probe = start.xy + velocity.xy * min(s + step_epsilon, limit);
        let cell = clamp(vec2<i32>(floor(probe * grid_size)), vec2<i32>(0), vec2<i32>(grid_size) - 1);
        let boundary = (vec2<f32>(cell) + select(vec2<f32>(0.0), vec2<f32>(1.0), direction > vec2<f32>(0.0))) / grid_size;
        let distance_to_edge = (boundary - start.xy) * direction * inv_velocity;
        var next_s = limit;
        if direction.x != 0.0 { next_s = min(next_s, distance_to_edge.x); }
        if direction.y != 0.0 { next_s = min(next_s, distance_to_edge.y); }
        next_s = min(limit, max(s + step_epsilon, next_s));
        let ray_depth0 = start.z + velocity.z * s;
        let ray_depth1 = start.z + velocity.z * next_s;

        if level > 0u {
            let closest = textureLoad(nearest_depth, cell, i32(level - 1u)).r;
            if closest < 1.0 && max(ray_depth0, ray_depth1) >= closest - 1e-6 {
                level = level - 1u;
                continue;
            }
        } else {
            let depth = textureLoad(depth_texture, cell, 0).r;
            let tolerance = ssr_depth_tolerance(depth, view_buffer[view_index].projection_matrix) + 1e-6;
            if depth < 1.0 && min(ray_depth0, ray_depth1) > depth + tolerance {
                return miss;
            }
            if depth < 1.0 && max(ray_depth0, ray_depth1) >= depth - tolerance {
                let edge = vec2<i32>(resolution) - 1;
                let gradient = vec2<f32>(
                    ssr_depth_slope(cell, vec2<i32>(1, 0), edge, depth, tolerance - 1e-6),
                    ssr_depth_slope(cell, vec2<i32>(0, 1), edge, depth, tolerance - 1e-6)
                );
                let center = vec2<f32>(cell) + 0.5;
                let local0 = (start.xy + velocity.xy * s) * grid_size - center;
                let local1 = (start.xy + velocity.xy * next_s) * grid_size - center;
                let error0 = ray_depth0 - depth - dot(gradient, local0);
                let error1 = ray_depth1 - depth - dot(gradient, local1);
                if error0 > 1e-6 && error1 > 1e-6 {
                    return miss;
                }
                if error0 <= 0.0 && error1 >= 0.0 && error1 > error0 {
                    let hit_s = mix(s, next_s, -error0 / (error1 - error0));
                    let hit_uv = start.xy + velocity.xy * hit_s;
                    let travel = ssr_segment_distance(hit_s, min_trace_distance, end_t, clip_start.w, clip_end.w);
                    return vec3<f32>(hit_uv, travel);
                }
            }
        }
        s = next_s;
        level = min(max_level, level + 1u);
    }
    return miss;
}

fn ssr_prepare(invocation: vec3<u32>) -> bool {
    var needs_bvh_ray = false;
    let full_resolution = textureDimensions(out_raycast_hit);
#if BVH_REFLECTIONS
    let local_index = invocation.x;
    if local_index >= batch.size { return false; }
    let source = batch.size + local_index;
    ray_work[local_index].a.x = RTGI_INACTIVE;
    ray_work[source].trace_index = INVALID_IDX;
    let index = batch.start + local_index;
    let gid = vec2<u32>(index % full_resolution.x, index / full_resolution.x);
#else
    let gid = invocation.xy;
    if (gid.x >= full_resolution.x || gid.y >= full_resolution.y) {
        return false;
    }
#endif
    let full_coord = vec2<i32>(gid);
    let smra = textureLoad(gbuffer_smra, full_coord, 0);
    let roughness = clamp(smra.g, 0.0, 1.0);
    let cell = gid / 2u;
    if roughness > SSR_MIRROR_ROUGHNESS && any(gid != ssr_glossy_receiver(cell, full_resolution)) {
        return false;
    }
    let full_uv = (vec2<f32>(gid) + 0.5) / vec2<f32>(full_resolution);
    let normal_data = textureLoad(gbuffer_normal, full_coord, 0).xyz;
    let reflection_strength = ssr_strength(smra, normal_data);
    if reflection_strength == 0.0 {
        textureStore(out_raycast_hit, full_coord, vec4<f32>(0.0));
        return false;
    }

    let view_index = u32(frame_info.view_index);
#if BVH_REFLECTIONS
    let depth = textureLoad(depth_texture, full_coord, 0).r;
    let correction = textureLoad(motion_texture, full_coord, 0).z;
    let position = visibility_reconstruct_corrected_position(full_uv, depth, correction, view_index);
#else
    let depth = textureLoad(depth_texture, full_coord, 0).r;
    let position = reconstruct_world_position(full_uv, depth, view_index);
#endif
    let normal = safe_normalize(normal_data);
    let view_dir = safe_normalize(view_buffer[view_index].view_position.xyz - position);
#if BVH_REFLECTIONS
    let far_count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    let ranked_sources = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.y > 65535u;
    let source_min_roughness = select(REFLECTION_SOURCE_MIN_ROUGHNESS, PTGI_REFLECTION_MIN_ROUGHNESS, ranked_sources);
    let source_eligible = batch.reflection_mode == 1u && roughness > source_min_roughness && far_count > 0u && far_count <= REFLECTION_SOURCE_CAP && (roughness > 0.2 || layer_bits(textureLoad(gbuffer_normal,full_coord,0).w) == 0u);
    var receiver = SrcReceiver(normal,false);
    if source_eligible {receiver=src_receiver(full_coord,full_resolution,normal,depth,position,depth_texture,motion_texture);}
    let geometric = receiver.normal;
#else
    let geometric = normal;
#endif


    var ray_dir = reflect(-view_dir, normal);
    if roughness > 0.02 {
        let sequence = ssr_sequence(cell, (full_resolution.x + 1u) / 2u);
        for (var retry = 0u; retry < SSR_RAY_DIR_RETRIES; retry++) {
            let xi = fract(sequence + f32(retry) * SSR_R2_STEP);
            let sampled = sample_ggx(normal,roughness,xi.x,xi.y);
            let h = safe_normalize(mix(normal, sampled, smoothstep(0.02, SSR_MIRROR_ROUGHNESS, roughness)));
            ray_dir = reflect(-view_dir, h);
            if dot(normal, ray_dir) > 0.0 && dot(geometric,ray_dir)>0.0 {
                break;
            }
        }
    }
    if dot(normal, ray_dir) <= 0.0 {
        textureStore(out_raycast_hit, full_coord, vec4<f32>(0.0));
        return false;
    }
    // Shading normals select the microfacet lobe; the actual surface
    // hemisphere still constrains transport. Do not send a reflected ray
    // through the receiver or place its origin behind the geometric plane.
    if dot(geometric,ray_dir)<=0.0 {
        textureStore(out_raycast_hit,full_coord,vec4<f32>(0.0,0.0,0.0,-0.001));
        return false;
    }
    let trace = trace_hiz(
        position + geometric * 0.0001,
        ray_dir,
        view_index,
        roughness,
        full_resolution,
    );

#if BVH_REFLECTIONS
    if trace.z == 0.0 && depth < 1.0 {
        needs_bvh_ray = true;
        let lod_error = max(-textureLoad(albedo_texture, full_coord, 0).a, 0.0);
        let origin = rtgi_origin(position, geometric, correction) + geometric * lod_error;
        let seed = hash(index ^ hash(u32(frame_info.frame_index)));
        let light_sample = uint_to_normalized_float(seed);
        ray_work[local_index].a = vec4<u32>(bitcast<vec3<u32>>(ray_dir), bitcast<u32>(light_sample));
        var receiver_class = bitcast<u32>(roughness);
        if source_eligible {
            if ssr_far_receiver_supported(normal,receiver.planar) {receiver_class |= 0x80000000u;}
        }
        ray_work[source] = RTGITraceWork(
            vec4<u32>(bitcast<vec3<u32>>(origin), receiver_class),
            0u, 0u, local_index, seed
        );
    }
#endif
    let out_hit = vec4<f32>(trace.xy, 0.0, trace.z);

    textureStore(out_raycast_hit, full_coord, out_hit);
    return needs_bvh_ray;
}

#if BVH_REFLECTIONS
// Compact only SSR misses that need an actual BVH ray. All receiver/hit
// records keep their original pixel indices; only the trace queue changes.
// Use one global reservation per needs_bvh_ray workgroup and no additional ray pass.
@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) invocation: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let needs_bvh_ray = ssr_prepare(invocation);
    let count = u32(needs_bvh_ray);
    let prefix = subgroupExclusiveAdd(count);
    let total = subgroupAdd(count);
    var subgroup_base = 0u;
    if subgroupElect() && total > 0u {
        subgroup_base = atomicAdd(&active_rays, total);
    }
    subgroup_base = subgroupBroadcastFirst(subgroup_base);
    workgroupBarrier();
    if lane == 0u {
        let group_count = atomicLoad(&active_rays);
        if group_count > 0u {
            active_base = atomicAdd(&reflection_dispatch[0], group_count);
            atomicMax(&reflection_dispatch[1], (active_base + group_count + 63u) / 64u);
        }
    }
    workgroupBarrier();
    if needs_bvh_ray {
        ray_work[batch.size * 2u + active_base + subgroup_base + prefix].trace_index = invocation.x;
    }
}
#else
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) invocation: vec3<u32>) {
    _ = ssr_prepare(invocation);
}
#endif

