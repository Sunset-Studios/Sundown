#include "common.wgsl"
#include "reflections/ssr_common.wgsl"
#if BVH_REFLECTIONS
#include "gi/surface_cache_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"
#else
#include "lighting_common.wgsl"
#endif

@group(1) @binding(0) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_smra: texture_2d<f32>;
@group(1) @binding(2) var hzb_texture: texture_2d<f32>;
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
#endif

// R2 steps decorrelate GGX directions from the four receiver phases without Halton loops.
const SSR_R2_STEP = vec2<f32>(0.754877666, 0.569840296);
// Retries for ray direction when the sampled direction goes below the surface. Lower = faster, 4 is a good balance.
const SSR_RAY_DIR_RETRIES = 4u;
// Maximum number of steps to trace the ray.
const SSR_MAX_STEPS = 32u;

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

fn trace_hiz(
    origin: vec3<f32>,
    ray_dir: vec3<f32>,
    normal: vec3<f32>,
    view_index: u32,
    roughness: f32,
    resolution: vec2<u32>,
    step_jitter: f32,
) -> vec3<f32> {
    let mip_count = textureNumLevels(hzb_texture);
    let max_trace_distance = mix(50.0, 16.0, roughness);
    let min_trace_distance = 0.05 + roughness * 0.15;
    let thickness = mix(0.008, 0.08, roughness * roughness);
    let view_projection = view_buffer[view_index].view_projection_matrix;

    let clip_origin = view_projection * vec4<f32>(origin, 1.0);
    let clip_step = view_projection * vec4<f32>(ray_dir, 0.0);

    var hit_uv = vec2<f32>(-1.0, -1.0);
    var hit_distance = 0.0;
    var mip_level: i32 = 0;

    for (var i = 0u; i < SSR_MAX_STEPS; i++) {
        let sample_t = clamp((f32(i) + 1.0 + step_jitter) / f32(SSR_MAX_STEPS), 0.0, 1.0);
        let step_t = mix(min_trace_distance, max_trace_distance, sample_t);
        let clip_sample = clip_origin + clip_step * step_t;
        if clip_sample.w <= 0.0 { break; }
        let projected = clip_to_projected_sample(clip_sample);

        if any(projected.xy < vec2<f32>(0.0)) || any(projected.xy > vec2<f32>(1.0)) { break; }

        let hzb_depth = textureSampleLevel(hzb_texture, non_filtering_sampler, projected.xy, f32(mip_level)).r;
        let depth_delta = hzb_depth - projected.z;
        let depth_tolerance = thickness * (1.0 + step_t * 0.02);

        mip_level = select(
            max(mip_level - 1, 0),
            min(mip_level + 1, i32(mip_count) - 1),
            depth_delta < -depth_tolerance
        );

        if mip_level == 0 && abs(depth_delta) <= depth_tolerance {
            let sample_pos = origin + ray_dir * step_t;
            let scene_pos = reconstruct_world_position(projected.xy, hzb_depth, view_index);
            let hit_error = distance(scene_pos, sample_pos);
            let hit_tolerance = 0.18 + roughness * 0.55 + step_t * 0.035;

            if hit_error <= hit_tolerance {
#if BVH_REFLECTIONS
                if textureLoad(depth_texture, uv_to_coord(projected.xy, resolution), 0).r >= 1.0 {
                    continue;
                }
#endif
                hit_uv = projected.xy;
                hit_distance = step_t;
                break;
            }
        }
    }

    return vec3<f32>(hit_uv, hit_distance);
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
    let depth = textureSampleLevel(hzb_texture, non_filtering_sampler, full_uv, 0.0).r;
    let position = reconstruct_world_position(full_uv, depth, view_index);
#endif
    let normal = safe_normalize(normal_data);
    let view_dir = safe_normalize(view_buffer[view_index].view_position.xyz - position);

    var ray_dir = reflect(-view_dir, normal);
    var step_jitter = 0.0;
    if roughness > 0.02 {
        let sequence = ssr_sequence(cell, (full_resolution.x + 1u) / 2u);
        for (var retry = 0u; retry < SSR_RAY_DIR_RETRIES; retry++) {
            let xi = fract(sequence + f32(retry) * SSR_R2_STEP);
            let sampled = sample_ggx(normal, roughness, xi.x, xi.y);
            let h = safe_normalize(mix(normal, sampled, smoothstep(0.02, SSR_MIRROR_ROUGHNESS, roughness)));
            ray_dir = reflect(-view_dir, h);
            step_jitter = (xi.x - 0.5) * smoothstep(0.02, 0.15, roughness);
            if dot(normal, ray_dir) > 0.0 {
                break;
            }
        }
    }
    if dot(normal, ray_dir) <= 0.0 {
        textureStore(out_raycast_hit, full_coord, vec4<f32>(0.0));
        return false;
    }
    let trace = trace_hiz(
        position + normal * 0.0001,
        ray_dir,
        normal,
        view_index,
        roughness,
        full_resolution,
        step_jitter
    );

#if BVH_REFLECTIONS
    if trace.z == 0.0 && depth < 1.0 {
        needs_bvh_ray = true;
        let lod_error = max(-textureLoad(albedo_texture, full_coord, 0).a, 0.0);
        let origin = rtgi_origin(position, normal, correction) + normal * lod_error;
        let seed = hash(index ^ hash(u32(frame_info.frame_index)));
        let light_sample = uint_to_normalized_float(seed);
        ray_work[local_index].a = vec4<u32>(bitcast<vec3<u32>>(ray_dir), bitcast<u32>(light_sample));
        ray_work[source] = RTGITraceWork(
            vec4<u32>(bitcast<vec3<u32>>(origin), 0u),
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

