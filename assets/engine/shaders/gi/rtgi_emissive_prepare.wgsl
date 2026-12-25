#define BVH_SMALL_GROUP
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
    second_index: u32,
    second_weight: f32,
    hit_density: f32,
    hit_support: f32,
    total: f32,
};

// Spend a second visibility ray on strong emitters and receivers without stable support.
fn rtgi_extra_sample(pixel: vec2<i32>, normal: vec3<f32>, importance: f32) -> bool {
    if importance > 0.5 {
        return true;
    }
    if importance <= 0.05 {
        return false;
    }
    let motion = textureLoad(motion_texture, pixel, 0).xy;
    let prev_uv = coord_to_uv(pixel, params.resolution) + motion * vec2<f32>(-0.5, 0.5);
    if any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0)) {
        return true;
    }
    let prev = uv_to_coord(prev_uv, params.resolution);
    return textureLoad(history_texture, prev, 0).w < 0.15 || dot(normal, textureLoad(prev_normal_texture, prev, 0).xyz) < 0.94;
}

// Evaluate both proposals against this receiver's entire candidate distribution.
// Clip traversal to occupied bounds but retain the original 54-cell RNG indices.
// The relative density of the primary hit must not depend on which triangle won.
fn rtgi_select_emitter(position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    var choice = EmitterChoice(INVALID_IDX, 0.0, INVALID_IDX, 0.0, 0.0, 0.0, 0.0);
    let buckets = arrayLength(&ray_work) - RTGI_EMITTER_RECORDS;
    for (var layer = 0u; layer < RTGI_EMITTER_GRIDS; layer++) {
        let bounds = ray_work[buckets - RTGI_EMITTER_GRIDS + layer];
        let lower = bitcast<vec3<i32>>((~bounds.a.xyz) ^ vec3<u32>(RTGI_CELL_SIGN));
        let upper = bitcast<vec3<i32>>(bounds.b.xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        let width = select(RTGI_EMITTER_CELL_SIZE, RTGI_LARGE_EMITTER_CELL_SIZE, layer != 0u);
        let grid = position / width;
        let base = vec3<i32>(floor(grid)) - 1;
        let first = max(base, lower);
        let last = min(base + 2, upper);
        if any(first > last) {
            continue;
        }
        let extent = last - first;
        for (var z = 0; z <= extent.z; z++) {
            for (var y = 0; y <= extent.y; y++) {
                for (var x = 0; x <= extent.x; x++) {
                    let cell = first + vec3<i32>(x, y, z);
                    let offset = vec3<u32>(cell - base);
                    let i = layer * 27u + offset.z * 9u + offset.y * 3u + offset.x;
                    let bucket = rtgi_emitter_bucket(cell, width);
                    var keys = ray_work[buckets + bucket].a;
                    if keys.x == 0u {
                        continue;
                    }
                    for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {
                        if j == 4u {
                            keys = ray_work[buckets + bucket].b;
                        } else if j == RTGI_EMITTER_RECORD_WORDS {
                            keys = ray_work[buckets + bucket + 1u].a;
                        }
                        let slot = keys[j & 3u];
                        if slot == 0u {
                            break;
                        }
                        let index = slot & 0xffffu;
                        let light = emitters.lights[index];
                        let center = light.position_radius.xyz;
                        if rtgi_emitter_width(light.normal_area.w) != width || any(vec3<i32>(floor(center / width)) != cell) {
                            continue;
                        }
                        let delta = center - position;
                        if dot(light.normal_area.xyz, delta) >= 0.0 || dot(normal, delta) <= 0.0 {
                            continue;
                        }
                        let support = rtgi_emitter_support(delta, width);
                        if support == 0.0 { continue; }
                        let distance_sq = max(dot(delta, delta), 1e-6);
                        let direction = delta * inverseSqrt(distance_sq);
                        let projected_area = emissive_projected_area(light, direction, distance_sq);
                        let weight = support * luminance(light.radiance_weight.rgb) * min(projected_area, PI) * max(dot(normal, direction), 0.0);
                        choice.total       += weight;
                        if all(traced.a == light.triangle) {
                            let facing = -dot(primary, light.normal_area.xyz);
                            if facing > 0.0 {
                                let distance = bitcast<f32>(traced.b.w);
                                choice.hit_density = weight * rtgi_triangle_pdf(distance * distance, facing, light.normal_area.w);
                                choice.hit_support = support;
                            }
                        }
                        let draw = uint_to_normalized_float(hash(seed + i * RTGI_EMITTER_SLOTS + j));
                        if draw * choice.total < weight {
                            choice.index = index;
                            choice.weight = weight;
                        }
                        if fract(draw + 0.5) * choice.total < weight {
                            choice.second_index = index;
                            choice.second_weight = weight;
                        }
                    }
                }
            }
        }
    }
    return choice;
}

@compute @workgroup_size(BVH_TRAVERSAL_WORKGROUP_SIZE, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if gid.x >= batch.size {
        return;
    }
    let output_index = batch.size + gid.x;
    bvh_stack_lane = lane;
    let receiver = ray_work[output_index];
    var result = RTGIRayWork(vec4<u32>(INVALID_IDX), vec4<u32>(0u, receiver.b.y, 0u, bitcast<u32>(1.0)));
    let index = batch.start + gid.x;
    let pixel = src_ray_pixel(index, params.resolution.x);
    let traced = ray_work[gid.x];
    let cache = batch.cache_mode != 0u;
    if emitters.header.light_count == 0u || traced.a.x == RTGI_INACTIVE {
        ray_work[output_index] = result;
        return;
    }
    let origin = bitcast<vec3<f32>>(receiver.a.xyz);
    let normal = surface_cache_normal(receiver.a.w);
    let primary = surface_cache_normal(receiver.b.x);
    let sequence = receiver.b.w;
    let choice = rtgi_select_emitter(origin, normal, hash(sequence ^ 0xa73349b9u), traced, primary);
    if choice.index == INVALID_IDX {
        ray_work[output_index] = result;
        return;
    }
    var samples = 1u;
    if !cache && rtgi_extra_sample(pixel, normal, choice.total) {
        samples = 2u;
    }
    let hit_pdf = choice.hit_density / choice.total;
    let primary_pdf = select(uniform_hemisphere_pdf(), cosine_hemisphere_pdf(normal, primary), cache);
    if hit_pdf > 0.0 {
        result.b.w = bitcast<u32>(mix(1.0, rtgi_primary_weight(hit_pdf, primary_pdf, samples), choice.hit_support));
    }
    var total = 0.0;
    for (var i = 0u; i < samples; i++) {
        let light = emitters.lights[select(choice.index, choice.second_index, i != 0u)];
        let probability = select(choice.weight, choice.second_weight, i != 0u) / choice.total;
        let v0 = vertex_position(vertex_buffer[light.triangle.y]);
        let v1 = vertex_position(vertex_buffer[light.triangle.z]);
        let v2 = vertex_position(vertex_buffer[light.triangle.w]);
        let transform = compact_transforms[light.triangle.x];
        let uv = src_r2(hash(sequence ^ 0xd2511f53u) + i * 0x80000000u);
        let point = sqrt(uv.x) * vec2<f32>(1.0 - uv.y, uv.y);
        let center = light.position_radius.xyz - origin;
        let radius = light.position_radius.w;
        let strata = select(1u, 4u, dot(center, center) < 16.0 * radius * radius);
        var bary = vec2<f32>(0.0);
        var selected_delta = vec3<f32>(0.0);
        var weight = 0.0;
        for (var j = 0u; j < strata; j++) {
            let candidate = select(point, rtgi_triangle_stratum(point, j), strata > 1u);
            let local = v0 + (v1 - v0) * candidate.x + (v2 - v0) * candidate.y;
            let delta = transform_local_point_from_instance(transform, local) - origin;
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
            let pdf = probability * rtgi_triangle_pdf(distance_sq, light_cosine, light.normal_area.w);
            let score = rtgi_guided_weight(pdf, select(uniform_hemisphere_pdf(), cosine_pdf, cache), cosine_pdf, samples);
            weight                       += score;
            if uint_to_normalized_float(hash(sequence ^ (0x7f4a7c15u + i * 4u + j))) * weight < score {
                bary = candidate;
                selected_delta = delta;
            }
        }
        if weight <= 0.0 {
            continue;
        }
        weight       *= rtgi_emitter_support(center, rtgi_emitter_width(light.normal_area.w)) / f32(strata);
        var ray = rtgi_ray(origin, normalize(selected_delta), length(selected_delta) * 0.9999);
        if !trace_ray_any(&ray) {
            total                                 += weight;
            if result.a.x == INVALID_IDX || uint_to_normalized_float(hash(sequence ^ 0x6284d7a1u)) * total < weight {
                result.a = light.triangle;
                result.b.x = pack2x16unorm(bary);
            }
        }
    }
    result.b.z = bitcast<u32>(total);
    ray_work[output_index] = result;
}
