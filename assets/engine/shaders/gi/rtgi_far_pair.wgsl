#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

@group(1) @binding(0) var<storage,read_write> ray_work: array<RTGIRayWork>;
@group(1) @binding(1) var<storage,read> emitters: EmissiveLightsBuffer;

fn far_list_word(word: u32) -> u32 {
    let rec = ray_work[rtgi_far_list_base(arrayLength(&ray_work)) + (word >> 3u)];
    return select(rec.a[word & 3u],rec.b[word & 3u],(word & 4u) != 0u);
}
fn far_triangle_vertices(slot: u32) -> array<vec3<f32>,3> {
    let base = rtgi_far_vertex_base(arrayLength(&ray_work)) + slot * 2u;
    return array<vec3<f32>,3>(bitcast<vec3<f32>>(ray_work[base].a.xyz),bitcast<vec3<f32>>(ray_work[base].b.xyz),bitcast<vec3<f32>>(ray_work[base + 1u].a.xyz));
}
// Pair only convex coplanar emitter triangles with identical radiance.
// Mutual deterministic preference prevents overlapping pair ownership.
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = far_list_word(0u);
    if id.x >= count || count > RTGI_FAR_LIST_CAP {return;}
    let index = far_list_word(id.x + 1u);
    let light = emitters.lights[index];
    let a = far_triangle_vertices(id.x);
    var best = INVALID_IDX;
    var best_identity = vec4<u32>(INVALID_IDX);
    var mapping = 0u;
    for (var j = 0u; j < count; j++) {
        if j == id.x {continue;}
        let other_index = far_list_word(j + 1u);
        let other = emitters.lights[other_index];
        if !rtgi_far_identity_before(other.triangle,best_identity) || other.triangle.x != light.triangle.x || any(other.radiance_weight.rgb != light.radiance_weight.rgb) || dot(other.normal_area.xyz,light.normal_area.xyz) < 0.99999 {continue;}
        let b = far_triangle_vertices(j);
        var shared_indices: array<u32,2>;
        var count_common = 0u;
        var unique_a = 0u;
        var used = 0u;
        for (var i = 0u; i < 3u; i++) {
            var found = false;
            for (var k = 0u; k < 3u; k++) {
                if distance(a[i],b[k]) < 0.001 && (used & (1u << k)) == 0u {found = true;used       |= 1u << k;break;}
            }
            if found {if count_common < 2u {shared_indices[count_common] = i;}count_common++;} else {unique_a = i;}
        }
        if count_common != 2u {continue;}
        var unique_b = 0u;
        for (var k = 0u; k < 3u; k++) {let available = (used & (1u << k)) == 0u;if available {unique_b = k;}}
        let diagonal = b[unique_b] - a[unique_a];
        let d0 = dot(cross(diagonal,a[shared_indices[0]] - a[unique_a]),light.normal_area.xyz);
        let d1 = dot(cross(diagonal,a[shared_indices[1]] - a[unique_a]),light.normal_area.xyz);
        if d0 * d1 >= 0.0 {continue;}
        best = j;best_identity = other.triangle;
        mapping = unique_a | (shared_indices[0] << 2u) | (shared_indices[1] << 4u) | (unique_b << 6u);
    }
    let base = rtgi_far_pair_base(arrayLength(&ray_work)) + id.x;
    ray_work[base].a = vec4<u32>(select(best + 1u,0u,best == INVALID_IDX),mapping,0u,0u);
    ray_work[base].b = light.triangle;
}
