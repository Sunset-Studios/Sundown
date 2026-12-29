#define BVH_SMALL_GROUP
#define BVH_ANY_WITNESS
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(3) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(4) var<storage,read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(5) var<storage,read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(6) var<storage,read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(7) var<storage,read> index_buffer: array<u32>;
@group(1) @binding(8) var<storage,read> entity_index_lookup: array<u32>;
@group(1) @binding(9) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(10) var probe_metadata: texture_2d<u32>;
@group(1) @binding(11) var witnesses: texture_storage_2d<rgba32uint,write>;
#include "gi/src_far_opaque_geometry.wgsl"
const FAR_PROBE_SAMPLES = 8u;
fn source_word(word: u32) -> u32 {
    let record = ray_work[rtgi_far_list_base(arrayLength(&ray_work)) + (word >> 3u)];
    return select(record.a[word & 3u],record.b[word & 3u],(word & 4u) != 0u);
}
var<private> pool: array<vec4<u32>,SRC_FAR_PROBE_WITNESSES>;
var<private> tags: array<u32,SRC_FAR_PROBE_WITNESSES>;
var<private> found: u32;
fn add_witness(witness: vec4<u32>, source: u32) {
    if witness.x == INVALID_IDX {return;}
    for (var j = 0u; j < found; j++) {
        if all(pool[j] == witness) {if tags[j] != source {tags[j] = 255u;}return;}
    }
    if found == SRC_FAR_PROBE_WITNESSES {return;}
    pool[found] = witness;tags[found] = source;found++;
}
fn known_hit(ray: ptr<function,Ray>, source: u32) -> bool {
    for (var j = 0u; j < found; j++) {
        let w = pool[j];var local = bvh_build_local_ray(ray,w.x);
        if intersect_triangle_any(&local,vertex_position(vertex_buffer[w.y]),vertex_position(vertex_buffer[w.z]),vertex_position(vertex_buffer[w.w])) {if tags[j] != source {tags[j] = 255u;}return true;}
    }
    return false;
}
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id)id: vec3<u32>, @builtin(local_invocation_index)lane: u32) {
    if id.x >= SRC_FAR_PROBE_COLS || id.y >= SRC_FAR_PROBE_ROWS {return;}
    let index = id.y * SRC_FAR_PROBE_COLS + id.x;
    let packed = textureLoad(probe_metadata,vec2<i32>(id.xy),0);
    let count = source_word(0u);
    if packed.w == INVALID_IDX || count == 0u || count > RTGI_FAR_LIST_CAP {return;}
    bvh_stack_lane = lane;
    let level = src_far_upper_level(index);
    if level == 1u {return;}

    let probe = SrcProbe(bitcast<vec3<i32>>(packed.xyz),packed.w);
    let normal = src_world_normal(probe.lod);
    let origin = rtgi_origin(src_world_point(probe,level),normal,0.0);
    let pad = src_spacing(level,src_parent_lod(probe.lod)) * 0.75;
    let t0 = src_interval_limit(src_parent_lod(probe.lod));
    let near = select(max(0.0,t0 * exp2(f32(2u * (level - 1u))) - pad),0.0,level == 3u);
    let far = select(min(t0 * exp2(f32(2u * level)) + pad,params.max_ray_length),params.max_ray_length,level == 3u);
    // The compact light list may be produced in a different order by the
    // GPU each frame. Order by physical emitter coordinates, not list slot.
    var ordered: array<u32,RTGI_FAR_LIST_CAP>;
    var keys: array<u32,RTGI_FAR_LIST_CAP>;
    var ordered_count = 0u;
    for (var i = 0u; i < count; i++) {
        let light = emitters.lights[source_word(i + 1u)];
        let delta = light.position_radius.xyz - origin;
        if rtgi_far_support(delta,params.max_ray_length) <= 0.0 || dot(light.normal_area.xyz,delta) >= 0.0 || dot(normal,delta) + light.position_radius.w <= 0.0 {continue;}
        let p = bitcast<vec3<u32>>(light.position_radius.xyz);
        let n = bitcast<vec3<u32>>(light.normal_area.xyz);
        let key = hash(p.x ^ hash(p.y) ^ hash(p.z) ^ hash(n.x) ^ hash(n.y) ^ hash(n.z));
        var j = ordered_count;
        while j > 0u && key < keys[j - 1u] {keys[j] = keys[j - 1u];ordered[j] = ordered[j - 1u];j--;}
        keys[j] = key;ordered[j] = i;ordered_count++;
    }
    found = 0u;
    for (var sample = 0u; sample < FAR_PROBE_SAMPLES && found < SRC_FAR_PROBE_WITNESSES; sample++) {
        for (var rank = 0u; rank < ordered_count && found < SRC_FAR_PROBE_WITNESSES; rank++) {
            let i = ordered[rank];
            let light = emitters.lights[source_word(i + 1u)];
            let delta = light.position_radius.xyz - origin;
            if rtgi_far_support(delta,params.max_ray_length) <= 0.0 || dot(light.normal_area.xyz,delta) >= 0.0 {continue;}
            let base = rtgi_far_vertex_base(arrayLength(&ray_work)) + i * 2u;
            let a = bitcast<vec3<f32>>(ray_work[base].a.xyz) - origin;
            let b = bitcast<vec3<f32>>(ray_work[base].b.xyz) - origin;
            let c = bitcast<vec3<f32>>(ray_work[base + 1u].a.xyz) - origin;
            var uv = fract(vec2<f32>(0.333333333) + f32(sample) * vec2<f32>(0.754877666,0.569840296));
            if uv.x + uv.y > 1.0 {uv = vec2<f32>(1.0) - uv;}
            let point = a + (b - a) * uv.x + (c - a) * uv.y;
            let distance = length(point);
            if distance > params.max_ray_length || distance <= 0.0001 || dot(normal,point) <= 0.0 {continue;}
            let end = min(distance * 0.9999,far);
            if end <= near {continue;}
            var ray = rtgi_ray(origin,point / distance,end);ray.origin_and_tmin.w = max(ray.origin_and_tmin.w,near);
            if known_hit(&ray,i) || !trace_ray_any(&ray) {continue;}
            let witness = vec4<u32>(bvh_any_witness_entity,bvh_any_witness_vertices);
            add_witness(witness,i);
            add_witness(src_far_neighbor(witness.x,bvh_any_witness_mesh,bvh_any_witness_triangle,witness.yzw),i);
        }
    }
    var header = vec4<u32>(found,0u,0u,0u);
    for (var i = 0u; i < found; i++) {
        header[1u + (i >> 2u)] |= tags[i] << ((i & 3u) * 8u);
        textureStore(witnesses,src_far_witness_coord(index,i + 1u),pool[i]);
    }
    textureStore(witnesses,src_far_witness_coord(index,0u),header);
}
