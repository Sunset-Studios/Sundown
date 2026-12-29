#define BVH_SMALL_GROUP
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/src_common.wgsl"

#if RTGI_WORLD_PACKET
const WORLD_PACKET = true;
#else
const WORLD_PACKET = false;
#endif
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> ray_work: array<RTGITraceWork>;
@group(1) @binding(3) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(4) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(5) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(6) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(7) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(8) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(9) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(10) var<storage, read> dense_lights_buffer: DenseLightsBuffer;
#if RTGI_REFLECTION_COMPACT
@group(1) @binding(11) var<uniform> reflection_dispatch: vec4<u32>;
#endif

fn store_hit(index: u32, a: vec4<u32>, b: vec4<u32>) {
    ray_work[index] = RTGITraceWork(a, b.x, b.y, b.z, b.w);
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
        total                       += weight;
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

@compute @workgroup_size(BVH_TRAVERSAL_WORKGROUP_SIZE, 1, 1)
fn cs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
#if RTGI_REFLECTION_COMPACT
    if gid.x >= reflection_dispatch.x { return; }
    var local_index = ray_work[2u * batch.size + gid.x].trace_index;
#else
    if gid.x >= batch.size { return; }
    var local_index = ray_work[batch.size + gid.x].trace_index;
    if WORLD_PACKET { local_index = ray_work[2u * batch.size + gid.x].trace_index; }
#endif
    bvh_stack_lane = lane;
    if local_index == INVALID_IDX {
        return;
    }
    let prepared = ray_work[local_index].a;
    let direction = bitcast<vec3<f32>>(prepared.xyz);
    let light_sample = bitcast<f32>(prepared.w);
    let source = ray_work[batch.size + local_index];
    let origin = bitcast<vec3<f32>>(source.a.xyz);
    let emitter_sequence = source.sequence;
#if RTGI_REFLECTION_COMPACT
#else
    if batch.cache_mode == 0u && ray_work[local_index].direction_or_level == RTGI_WORLD_DEFERRED {
        store_hit(local_index,vec4<u32>(RTGI_WORLD_DEFERRED,0u,0u,0u),vec4<u32>(bitcast<vec3<u32>>(direction),bitcast<u32>(MAX_HIT_DISTANCE)));
        return;
    }
#endif
    var ray_limit = params.max_ray_length;
    if WORLD_PACKET {
        let packed = ray_work[local_index].direction_or_level;
        let level = packed & 3u;
        if level < 3u {
            let far = min(src_interval_limit(packed >> 4u) * exp2(f32(2u * level)),params.max_ray_length);
            // The interval never uses hits beyond far. Include the exact
            // boundary despite closest-hit's strict maximum comparison.
            ray_limit = min(params.max_ray_length,far + max(far * 1e-6,1e-6));
        }
    }
    var ray = rtgi_ray(origin, direction, ray_limit);
    let hit = trace_ray_closest(&ray);
    let distance_bits = bitcast<u32>(select(hit.t_hit, MAX_HIT_DISTANCE, hit.has_hit == 0u));
    if WORLD_PACKET {
        let packed = ray_work[local_index].direction_or_level;
        let level = packed & 3u;
        let t0 = src_interval_limit(packed >> 4u);
        let near = t0 * exp2(f32(2u * (max(level,1u) - 1u)));
        let far = min(t0 * exp2(f32(2u * level)),params.max_ray_length);
        let distance = bitcast<f32>(distance_bits);
        // No terminal shading or guide MIS is needed for an interval
        // this ray never reached, or fully traversed.
        let stopped_before = level > 0u && distance <= near;
        let traversed = level < 3u && far < params.max_ray_length && distance > far;
        if stopped_before || traversed {
            store_hit(local_index,vec4<u32>(RTGI_WORLD_INTERVAL_SKIP,0u,0u,0u),vec4<u32>(0u,0u,0u,distance_bits));
            return;
        }
    }
    if hit.has_hit == 0u {
        store_hit(
            local_index,
            vec4<u32>(INVALID_IDX),
            vec4<u32>(bitcast<vec3<u32>>(direction), distance_bits)
        );
        return;
    }

    let backface = hit.tri_indices.w == 0u;
    if WORLD_PACKET && batch.cache_mode > 2u {
        ray_work[2u * batch.size + local_index].a = vec4<u32>(entity_index_lookup[hit.prim_store], hit.mesh_id, hit.tri_id_local, 0u);
    }
    if backface && (batch.cache_mode != 1u || hit.t_hit > surface_cache_width(params.cell_size, ray_work[local_index].direction_or_level)) {
        store_hit(local_index, vec4<u32>(RTGI_BACKFACE, 0u, 0u, 0u), vec4<u32>(0u, 0u, 0u, distance_bits));
        return;
    }
    let entity = entity_index_lookup[hit.prim_store];
    if !backface && dense_lights_buffer.header.light_count == 0u {
        store_hit(
            local_index,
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
        store_hit(
            local_index,
            vec4<u32>(RTGI_BACKFACE, bitcast<vec3<u32>>(origin + direction * hit.t_hit)),
            vec4<u32>(surface_cache_pack_normal(-hit_normal), 0u, 0u, distance_bits)
        );
        return;
    }
    let hit_position = transform_local_point_from_instance(transform, v0 + e1 * hit.barycentrics.x + e2 * hit.barycentrics.y);
    let light = rtgi_visible_light(hit_position, hit_normal, light_sample, hash(emitter_sequence ^ 0x239b961bu));
    ray_work[batch.size + local_index].light_scale = light.y;
    store_hit(
        local_index,
        vec4<u32>(entity, hit.tri_indices.xyz),
        vec4<u32>(bitcast<vec2<u32>>(hit.barycentrics), light.x, distance_bits)
    );
}
