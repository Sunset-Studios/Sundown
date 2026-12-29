#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
@group(1) @binding(0) var witnesses: texture_storage_2d<rgba32uint, write>;
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= SRC_FAR_PROBE_COLS || id.y >= SRC_FAR_PROBE_ROWS { return; }
    let index = id.y * SRC_FAR_PROBE_COLS + id.x;
    textureStore(witnesses, src_far_witness_coord(index, 0u), vec4<u32>(0u));
}
