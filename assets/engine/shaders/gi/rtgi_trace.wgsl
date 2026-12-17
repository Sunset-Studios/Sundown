#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/rtgi_ray.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> ray_work: array<RTGIRayWork>;
@group(1) @binding(3) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(4) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(5) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(6) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(7) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(8) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(9) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(10) var<storage, read> dense_lights_buffer: DenseLightsBuffer;
@group(1) @binding(11) var depth_texture: texture_2d<f32>;
@group(1) @binding(12) var normal_texture: texture_2d<f32>;
@group(1) @binding(13) var motion_texture: texture_2d<f32>;

// Include half a binary16 spacing for motion.z and four binary32 epsilons for world coordinates.
fn rtgi_origin(position: vec3<f32>, normal: vec3<f32>, correction: f32) -> vec3<f32> {
    let bias = RTGI_RAY_BIAS + abs(correction) * (1.0 / 2048.0);
    let rounding_margin = dot(abs(position), abs(normal)) * (4.0 / 8388608.0);
    return position + normal * max(bias, rounding_margin);
}

// A random rotation gives each light the same inclusion probability. Resample
// up to four stratified candidates by unoccluded diffuse contribution, then
// trace only the winner. Return its index and reciprocal selection weight.
fn rtgi_visible_light(position: vec3<f32>, hit_normal: vec3<f32>, light_sample: f32, seed: u32) -> vec2<u32> {
    let count = min(dense_lights_buffer.header.light_count, arrayLength(&dense_lights_buffer.lights));
    let hidden = vec2<u32>(INVALID_IDX, 0u);
    let candidates = min(count, 4u);
    let start = min(u32(light_sample * f32(count)), count - 1u);
    var index = INVALID_IDX;
    var selected = 0.0;
    var total = 0.0;
    for (var i = 0u; i < candidates; i++) {
        let id = (start + i * count / candidates) % count;
        let candidate = dense_lights_buffer.lights[id];
        let power = candidate.intensity * luminance(candidate.color.rgb);
        if power <= 0.0 {
            continue;
        }
        let cosine = max(dot(hit_normal, get_light_dir(candidate, position)), 0.0);
        let weight = power * get_light_attenuation(candidate, position) * cosine;
        total         += weight;
        if weight > 0.0 && (index == INVALID_IDX || uint_to_normalized_float(hash(seed + i)) * total < weight) {
            index = id;
            selected = weight;
        }
    }
    if index == INVALID_IDX {
        return hidden;
    }

    let light = dense_lights_buffer.lights[index];
    let origin = rtgi_origin(position, hit_normal, 0.0);
    let to_light = select(light.position.xyz - origin, light.position.xyz, light.light_type == 0.0);
    if dot(hit_normal, to_light) <= 0.0 {
        return hidden;
    }
    let distance = select(length(to_light), params.max_ray_length, light.light_type == 0.0);
    var shadow_ray = rtgi_ray(origin, normalize(to_light), distance * 0.9999);
    let scale = (f32(count) / f32(candidates)) * (total / selected);
    return select(vec2<u32>(index, bitcast<u32>(scale)), hidden, trace_ray_any(&shadow_ray));
}

@compute @workgroup_size(128, 1, 1)
fn cs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let local_index = gid.x;
    if local_index >= batch.size {
        return;
    }
    bvh_stack_lane = lane;

    var source_index = batch.start + local_index;
    var emitter_sequence: u32;
    var position: vec3<f32>;
    var receiver: SrcReceiver;
    var correction = 0.0;
    var pixel: vec2<i32>;
    if batch.cache_mode != 0u {
        source_index = surface_cache_update_index(local_index, params);
        let prepared = ray_work[local_index].a;
        if prepared.w == 0u {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        position = bitcast<vec3<f32>>(prepared.xyz);
        receiver.normal = surface_cache_normal(ray_work[local_index].b.x);
    } else {
        pixel = src_ray_pixel(source_index, params.resolution.x);
        if any(vec2<u32>(pixel) >= params.resolution) {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        let pixel_depth = textureLoad(depth_texture, pixel, 0).r;
        let normal_data = textureLoad(normal_texture, pixel, 0);
        if pixel_depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        correction = textureLoad(motion_texture, pixel, 0).z;
        position = visibility_reconstruct_corrected_position(
            coord_to_uv(pixel, params.resolution),
            pixel_depth,
            correction,
            u32(frame_info.view_index)
        );
        receiver = src_receiver(
            pixel,
            params.resolution,
            safe_normalize(normal_data.xyz),
            pixel_depth,
            position,
            depth_texture,
            motion_texture
        );
    }

    let normal = receiver.normal;
    var light_sample: f32;
    var direction: vec3<f32>;
    if batch.cache_mode == 0u {
        let lod = src_select_lod(position, receiver);
        let ds0 = src_spacing(0u, lod.base);
        let stable_position = src_unjittered_position(pixel, params.resolution, position, normal, ds0);
        let ray_index = src_world_ray_index(stable_position, normal, ds0);
        emitter_sequence = ray_index;
        let primary_index = src_primary_ray_index(ray_index, u32(frame_info.frame_index));
        direction = src_decode_sphere(src_r2(primary_index));
        if dot(direction, normal) < 0.0 {
            direction = -direction;
        }
        light_sample = uint_to_normalized_float(hash(ray_index ^ 0x2c1b3c6du));
    } else {
        let visit = params.frame / SURFACE_CACHE_UPDATE_SLICES;
        let sequence = hash(source_index) + visit;
        emitter_sequence = sequence;
        let sample_uv = src_r2(sequence);
        light_sample = uint_to_normalized_float(surface_cache_light_bits(source_index, visit));
        direction = sample_cosine_hemisphere(sample_uv.x, sample_uv.y, normal);
    }
    let origin = rtgi_origin(position, normal, correction);
    ray_work[batch.size + local_index] = RTGIRayWork(
        vec4<u32>(bitcast<vec3<u32>>(origin), surface_cache_pack_normal(normal)),
        vec4<u32>(surface_cache_pack_normal(direction), 0u, 0u, emitter_sequence)
    );
    var ray = rtgi_ray(origin, direction, params.max_ray_length);
    let hit = trace_ray_closest(&ray);
    let distance_bits = bitcast<u32>(select(hit.t_hit, MAX_HIT_DISTANCE, hit.has_hit == 0u));
    if hit.has_hit == 0u {
        ray_work[local_index] = RTGIRayWork(
            vec4<u32>(INVALID_IDX),
            vec4<u32>(bitcast<vec3<u32>>(direction), distance_bits)
        );
        return;
    }

    let backface = hit.tri_indices.w == 0u;
    if backface && (batch.cache_mode == 0u || hit.t_hit > surface_cache_width(params.cell_size, ray_work[local_index].b.y)) {
        ray_work[local_index] = RTGIRayWork(vec4<u32>(RTGI_BACKFACE, 0u, 0u, 0u), vec4<u32>(0u, 0u, 0u, distance_bits));
        return;
    }
    let entity = entity_index_lookup[hit.prim_store];
    if !backface && dense_lights_buffer.header.light_count == 0u {
        ray_work[local_index] = RTGIRayWork(
            vec4<u32>(entity, hit.tri_indices.xyz),
            vec4<u32>(bitcast<vec2<u32>>(hit.barycentrics), INVALID_IDX, distance_bits)
        );
        return;
    }
    let v0 = vertex_position(vertex_buffer[hit.tri_indices.x]);
    let v1 = vertex_position(vertex_buffer[hit.tri_indices.y]);
    let v2 = vertex_position(vertex_buffer[hit.tri_indices.z]);
    let transform = compact_transforms[entity];
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let hit_normal = safe_normalize(transform_local_direction_from_instance(transform, cross(e1, e2)));
    if backface {
        ray_work[local_index] = RTGIRayWork(
            vec4<u32>(RTGI_BACKFACE, bitcast<vec3<u32>>(origin + direction * hit.t_hit)),
            vec4<u32>(surface_cache_pack_normal(-hit_normal), 0u, 0u, distance_bits)
        );
        return;
    }
    let hit_position = transform_local_point_from_instance(transform, v0 + e1 * hit.barycentrics.x + e2 * hit.barycentrics.y);
    let light = rtgi_visible_light(hit_position, hit_normal, light_sample, hash(emitter_sequence ^ 0x239b961bu));
    ray_work[batch.size + local_index].b.y = light.y;
    ray_work[local_index] = RTGIRayWork(
        vec4<u32>(entity, hit.tri_indices.xyz),
        vec4<u32>(bitcast<vec2<u32>>(hit.barycentrics), light.x, distance_bits)
    );
}
