#define BVH_SMALL_GROUP
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
#include "gi/src_anchor_common.wgsl"
@group(1) @binding(0) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(1) var<uniform> counter: SrcCounter;
@group(1) @binding(2) var<storage, read_write> anchors: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(4) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(5) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(6) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(7) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(8) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(9) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(10) var<uniform> stage: SrcStageParams;
@group(1) @binding(11) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(12) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"
fn src_anchor_hit_normal(hit: RayHitCompact) -> vec3<f32> {
    let a = vertex_position(vertex_buffer[hit.tri_indices.x]);
    let b = vertex_position(vertex_buffer[hit.tri_indices.y]);
    let c = vertex_position(vertex_buffer[hit.tri_indices.z]);
    let tr = compact_transforms[entity_index_lookup[hit.prim_store]];
    return safe_normalize(transform_local_direction_from_instance(tr,cross(b - a,c - a)));
}
// A center can lie on the correct receiver plane but be buried inside a
// transverse wall. Verify a closed slab with opposed axial backfaces of the
// same instance, then relocate only to its unique in-cell exit. Ordinary
// front-face contacts and a single backface remain genuine occlusion.
@compute @workgroup_size(BVH_TRAVERSAL_WORKGROUP_SIZE)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if id.x >= min(counter.probe_count, src_max_probes(stage.level)) { return; }
    let index = src_probe_offset(stage.level) + id.x;
    anchors[index] = vec4<f32>(0.0);
    src_refinement_disabled = capacity._pad1 != 0u;
    let probe = probes[index];
    if capacity.mode >= 2u || (capacity.mode == 1u && src_parent_lod(probe.lod) != 1u && !src_refinement_probe(probe,stage.level)) {return;}
    let normal = src_world_normal(probe.lod);
    if dot(normal,normal) < 0.5 { return; }
    bvh_stack_lane = lane;
    let point = src_world_point(probe,stage.level);
    let tolerance = SRC_BASE_SPACING * 0.55;
    let origin = point + normal * tolerance;
    var ray = rtgi_ray(origin, -normal, tolerance * 2.0);
    let hit = trace_ray_closest(&ray);
    if hit.has_hit == 0u || hit.tri_indices.w == 0u { return; }
    let v0 = vertex_position(vertex_buffer[hit.tri_indices.x]);
    let v1 = vertex_position(vertex_buffer[hit.tri_indices.y]);
    let v2 = vertex_position(vertex_buffer[hit.tri_indices.z]);
    let e = entity_index_lookup[hit.prim_store];
    let transform = compact_transforms[e];
    let actual = safe_normalize(transform_local_direction_from_instance(transform, cross(v1 - v0,v2 - v0)));
    if dot(actual,normal) < 0.999 { return; }
    let position = transform_local_point_from_instance(transform, v0 + (v1 - v0) * hit.barycentrics.x + (v2 - v0) * hit.barycentrics.y);
    if abs(dot(position - point,normal)) > tolerance {return;}
    var candidate = position;
    let spacing = src_spacing(stage.level,src_parent_lod(probe.lod));
    let axis = ((probe.lod >> 4u) & 3u) - 1u;
    for (var j = 1u; j <= 2u; j++) {
        let tangent = (axis + j) % 3u;
        var direction = vec3<f32>(0.0);
        direction[tangent] = 1.0;
        let sample_origin = rtgi_origin(candidate,normal,0.0);
        var positive = rtgi_ray(sample_origin,direction,spacing * 1.5);
        let hi = trace_ray_closest(&positive);
        if hi.has_hit == 0u || hi.tri_indices.w != 0u { continue; }
        var negative = rtgi_ray(sample_origin,-direction,spacing * 1.5);
        let lo = trace_ray_closest(&negative);
        if lo.has_hit == 0u || lo.tri_indices.w != 0u || hi.prim_store != lo.prim_store { continue; }
        if dot(src_anchor_hit_normal(hi),direction) < 0.999 || dot(src_anchor_hit_normal(lo),-direction) < 0.999 { continue; }
        let exits = src_anchor_slab_exits(candidate[tangent],point[tangent],spacing,lo.t_hit,hi.t_hit);
        if exits.y == 0.0 { return; }
        candidate[tangent] = exits.x;
    }
    if any(candidate != position) {
        var check_ray = rtgi_ray(candidate + normal * tolerance,-normal,tolerance * 2.0);
        let check = trace_ray_closest(&check_ray);
        if check.has_hit == 0u || check.tri_indices.w == 0u {return;}
        let a = vertex_position(vertex_buffer[check.tri_indices.x]);
        let b = vertex_position(vertex_buffer[check.tri_indices.y]);
        let c = vertex_position(vertex_buffer[check.tri_indices.z]);
        let tr = compact_transforms[entity_index_lookup[check.prim_store]];
        let check_normal = safe_normalize(transform_local_direction_from_instance(tr,cross(b - a,c - a)));
        if dot(check_normal,normal) < 0.999 {return;}
        let checked = transform_local_point_from_instance(tr,a + (b - a) * check.barycentrics.x + (c - a) * check.barycentrics.y);
        if abs(dot(checked - position,normal)) > 0.002 {return;}
        candidate = checked;
    }
    anchors[index] = vec4<f32>(candidate,1.0);
}
