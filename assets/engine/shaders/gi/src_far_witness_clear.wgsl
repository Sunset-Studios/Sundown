#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(0) var witnesses: texture_storage_2d<rgba32uint, write>;
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    if count <= 32u || count > RTGI_FAR_LIST_CAP {return;}
    if id.x >= SRC_FAR_PROBE_COLS || id.y >= SRC_FAR_PROBE_ROWS { return; }
    let index = id.y * SRC_FAR_PROBE_COLS + id.x;
    textureStore(witnesses, src_far_witness_coord(index, 0u), vec4<u32>(0u));
}
