#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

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
@group(1) @binding(10) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(11) var motion_texture: texture_2d<f32>;
@group(1) @binding(12) var prev_normal_texture: texture_2d<f32>;
@group(1) @binding(13) var history_texture: texture_2d<f32>;

struct EmitterChoice {
    index: u32,
    weight: f32,
    hit_density: f32,
    total: f32,
};

// Spend a second visibility ray on strong emitters and receivers without stable support.
fn rtgi_extra_sample(pixel: vec2<i32>, motion: vec2<f32>, normal: vec3<f32>, importance: f32) -> bool {
    if importance > 0.5 {
        return true;
    }
    if importance <= 0.05 {
        return false;
    }
    let prev_uv = coord_to_uv(pixel, params.resolution) + motion * vec2<f32>(-0.5, 0.5);
    if any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0)) {
        return true;
    }
    let prev = uv_to_coord(prev_uv, params.resolution);
    return textureLoad(history_texture, prev, 0).w < 4.0 || dot(normal, textureLoad(prev_normal_texture, prev, 0).xyz) < 0.94;
}

// Evaluate both proposals against this receiver's entire candidate distribution.
// The relative density of the primary hit must not depend on which triangle won.
fn rtgi_select_emitter(position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    let base = vec3<i32>(floor(position / RTGI_EMITTER_CELL_SIZE - 0.5));
    var choice = EmitterChoice(INVALID_IDX, 0.0, 0.0, 0.0);
    for (var i = 0u; i < 8u; i++) {
        let cell = base + vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32(i >> 2u));
        let bucket = rtgi_emitter_bucket(cell, RTGI_EMITTER_BUCKETS);
        let slots = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_BUCKETS + bucket];
        if all((slots.a | slots.b) == vec4<u32>(0u)) {
            continue;
        }
        for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {
            let slot = select(slots.a, slots.b, j >= 4u)[j & 3u];
            if slot == 0u {
                continue;
            }
            let index = slot & 0xffffu;
            let light = emitters.lights[index];
            let center = light.position_radius.xyz;
            if any(vec3<i32>(floor(center / RTGI_EMITTER_CELL_SIZE)) != cell) {
                continue;
            }
            let delta = center - position;
            let distance_sq = max(dot(delta, delta), 1e-6);
            let direction = delta * inverseSqrt(distance_sq);
            let projected_area = emissive_projected_area(light, direction, distance_sq);
            let weight = luminance(light.radiance_weight.rgb) * min(projected_area, PI) * max(dot(normal, direction), 0.0);
            choice.total   += weight;
            if all(traced.a == light.triangle) {
                let facing = -dot(primary, light.normal_area.xyz);
                if facing > 0.0 {
                    let distance = bitcast<f32>(traced.b.w);
                    choice.hit_density = weight * rtgi_triangle_pdf(distance * distance, facing, light.normal_area.w);
                }
            }
            if uint_to_normalized_float(hash(seed + i * RTGI_EMITTER_SLOTS + j)) * choice.total < weight {
                choice.index = index;
                choice.weight = weight;
            }
        }
    }
    return choice;
}

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if gid.x >= batch.size {
        return;
    }
    let output_index = batch.size + gid.x;
    bvh_stack_lane = lane;
    let receiver = ray_work[output_index];
    var result = RTGIRayWork(vec4<u32>(INVALID_IDX), vec4<u32>(0u, 0u, 0u, bitcast<u32>(1.0)));
    let index = batch.start + gid.x;
    let pixel = src_ray_pixel(index, params.resolution.x);
    let traced = ray_work[gid.x];
    if emitters.header.light_count == 0u || traced.a.x == RTGI_INACTIVE || u32(pixel.x | 1) >= params.resolution.x {
        ray_work[output_index] = result;
        return;
    }
    let origin = bitcast<vec3<f32>>(receiver.a.xyz);
    let normal = surface_cache_normal(receiver.a.w);
    let primary = bitcast<vec3<f32>>(receiver.b.xyz);
    let choice = rtgi_select_emitter(origin, normal, hash(index ^ hash(params.frame)), traced, primary);
    if choice.index == INVALID_IDX {
        ray_work[output_index] = result;
        return;
    }
    let samples = select(1u, 2u, rtgi_extra_sample(pixel, textureLoad(motion_texture, pixel, 0).xy, normal, choice.total));
    let hit_pdf = choice.hit_density / choice.total;
    result.b.w = bitcast<u32>(rtgi_emission_balance(hit_pdf, uniform_hemisphere_pdf(), samples));
    let light = emitters.lights[choice.index];
    let probability = choice.weight / choice.total;
    let sequence = hash(index ^ 0xd2511f53u) + params.frame;
    let v0 = vertex_position(vertex_buffer[light.triangle.y]);
    let v1 = vertex_position(vertex_buffer[light.triangle.z]);
    let v2 = vertex_position(vertex_buffer[light.triangle.w]);
    let transform = compact_transforms[light.triangle.x];
    var total = 0.0;
    for (var i = 0u; i < samples; i++) {
        let uv = src_r2(sequence + i * 0x80000000u);
        let bary = sqrt(uv.x) * vec2<f32>(1.0 - uv.y, uv.y);
        let point = v0 + (v1 - v0) * bary.x + (v2 - v0) * bary.y;
        let delta = transform_local_point_from_instance(transform, point) - origin;
        let distance_sq = dot(delta, delta);
        if distance_sq <= 1e-8 || distance_sq > params.max_ray_length * params.max_ray_length {
            continue;
        }
        let direction = delta * inverseSqrt(distance_sq);
        let cosine_pdf = cosine_hemisphere_pdf(normal, direction);
        let light_cosine = -dot(direction, light.normal_area.xyz);
        if cosine_pdf <= 0.0 || light_cosine <= 0.0 {
            continue;
        }
        var ray = rtgi_ray(origin, direction, sqrt(distance_sq) * 0.9999);
        if !trace_ray_any(&ray) {
            let pdf = probability * rtgi_triangle_pdf(distance_sq, light_cosine, light.normal_area.w);
            let weight = rtgi_emission_balance(pdf, cosine_pdf, samples);
            total   += weight;
            if result.a.x == INVALID_IDX || rand_float(sequence) * total < weight {
                result.a = light.triangle;
                result.b.x = bitcast<u32>(bary.x);
                result.b.y = bitcast<u32>(bary.y);
            }
        }
    }
    result.b.z = bitcast<u32>(total);
    ray_work[output_index] = result;
}
