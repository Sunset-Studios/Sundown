#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"

@group(1) @binding(0) var<storage, read_write> cells: array<SurfaceCacheCell>;

// WGSL atomics are relaxed. Only a later dispatch can safely expose newly written
// geometry to feedback lanes that compare keys and receiver planes.
@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= arrayLength(&cells) {
        return;
    }
    let lease = cells[gid.x].lease;
    if lease > SURFACE_CACHE_FRAME_MASK {
        cells[gid.x].lease = lease & SURFACE_CACHE_FRAME_MASK;
    }
}
