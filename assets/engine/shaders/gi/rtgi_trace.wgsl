#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "visibility/visibility_position_correction.wgsl"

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

fn rtgi_ray(origin: vec3<f32>, direction: vec3<f32>, distance: f32) -> Ray {
    let inverse = select(vec3<f32>(1.0), vec3<f32>(-1.0), direction < vec3<f32>(0.0)) / max(abs(direction), vec3<f32>(1e-8));
    return Ray(vec4<f32>(origin, 0.0001), vec4<f32>(direction, distance), vec4<f32>(inverse, 0.0));
}

fn rtgi_visible_light(position: vec3<f32>, hit_normal: vec3<f32>, hit_bias: f32, light_sample: f32) -> u32 {
    let count = min(dense_lights_buffer.header.light_count, arrayLength(&dense_lights_buffer.lights));
    if count == 0u {
        return INVALID_IDX;
    }
    let index = min(u32(light_sample * f32(count)), count - 1u);
    let light = dense_lights_buffer.lights[index];
    if light.intensity <= 0.0 || get_light_attenuation(light, position) <= 0.0 {
        return INVALID_IDX;
    }

    let direction = get_light_dir(light, position);
    if dot(hit_normal, direction) <= 0.0 {
        return INVALID_IDX;
    }
    let distance = select(
        length(light.position.xyz - position) - hit_bias,
        params.max_ray_length,
        light.light_type == 0.0
    );
    if !(distance > hit_bias) {
        return INVALID_IDX;
    }
    var shadow_ray = rtgi_ray(position + hit_normal * hit_bias, direction, distance * 0.9999);
    return select(index, INVALID_IDX, trace_ray_any(&shadow_ray));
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
    var position: vec3<f32>;
    var normal: vec3<f32>;
    var pixel_depth = 1.0;
    var pixel: vec2<i32>;
    var lease = params.frame;
    if batch.cache_mode != 0u {
        source_index = surface_cache_update_index(local_index, params);
        let prepared = ray_work[local_index].a;
        lease = prepared.w;
        if lease == 0u {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        position = bitcast<vec3<f32>>(prepared.xyz);
        normal = surface_cache_normal(ray_work[local_index].b.x);
    } else {
        pixel = src_ray_pixel(source_index, params.resolution.x);
        if u32(pixel.x) >= params.resolution.x {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        pixel_depth = textureLoad(depth_texture, pixel, 0).r;
        let normal_data = textureLoad(normal_texture, pixel, 0);
        if pixel_depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
            ray_work[local_index].a.x = RTGI_INACTIVE;
            return;
        }
        normal = src_geometric_normal(
            pixel,
            params.resolution,
            safe_normalize(normal_data.xyz),
            pixel_depth,
            depth_texture
        );
        position = visibility_reconstruct_corrected_position(
            coord_to_uv(pixel, params.resolution),
            pixel_depth,
            textureLoad(motion_texture, pixel, 0).z,
            u32(frame_info.view_index)
        );
    }

    let cache_seed = hash(params.frame) ^ 0x4c957f2du;
    let seed = hash(source_index ^ select(0x97a31d65u, cache_seed, batch.cache_mode != 0u));
    var sample_uv = vec2<f32>(rand_float(seed), rand_float(hash(seed)));
    var light_sample = uint_to_normalized_float(hash(seed ^ 0x2c1b3c6du));
    var direction: vec3<f32>;
    var ray_bias = RTGI_RAY_BIAS;
    if batch.cache_mode == 0u {
        let lod = src_select_lod(position);
        let ds0 = src_spacing(0u, lod.base);
        position = src_unjittered_position(pixel, params.resolution, position, normal, ds0);
        let ray_index = src_world_ray_index(position, normal, ds0);
        direction = src_decode_sphere(src_r2(ray_index));
        if dot(direction, normal) < 0.0 {
            direction = -direction;
        }
        let cam_dist = length(position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
        ray_bias = max(RTGI_RAY_BIAS, cam_dist * 0.0015);
        light_sample = uint_to_normalized_float(hash(ray_index ^ 0x2c1b3c6du));
    } else {
        direction = sample_cosine_hemisphere(sample_uv.x, sample_uv.y, normal);
    }
    let origin = position + normal * ray_bias;
    var ray = rtgi_ray(origin, direction, params.max_ray_length);
    let hit = trace_ray_closest(&ray);
    if batch.cache_mode == 0u {
        lease = bitcast<u32>(select(hit.t_hit, MAX_HIT_DISTANCE, hit.has_hit == 0u));
    }
    if hit.has_hit == 0u {
        ray_work[local_index] = RTGIRayWork(
            vec4<u32>(INVALID_IDX),
            vec4<u32>(bitcast<vec3<u32>>(direction), lease)
        );
        return;
    }

    if hit.tri_indices.w == 0u {
        ray_work[local_index] = RTGIRayWork(vec4<u32>(RTGI_BACKFACE), vec4<u32>(0u, 0u, 0u, lease));
        return;
    }
    let entity = entity_index_lookup[hit.prim_store];
    let v0 = decode_vertex(vertex_buffer[hit.tri_indices.x]).position.xyz;
    let v1 = decode_vertex(vertex_buffer[hit.tri_indices.y]).position.xyz;
    let v2 = decode_vertex(vertex_buffer[hit.tri_indices.z]).position.xyz;
    let hit_normal = safe_normalize(
        transform_local_direction_from_instance(compact_transforms[entity], cross(v1 - v0, v2 - v0))
    );
    let hit_bias = max(RTGI_RAY_BIAS, hit.t_hit * 0.001);
    let light = rtgi_visible_light(origin + direction * hit.t_hit, hit_normal, hit_bias, light_sample);
    ray_work[local_index] = RTGIRayWork(
        vec4<u32>(entity, hit.tri_indices.xyz),
        vec4<u32>(bitcast<vec2<u32>>(hit.barycentrics), light, lease)
    );
}
