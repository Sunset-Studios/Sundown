#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(3) var<storage, read_write> ray_work: array<RTGIRayWork>;

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= batch.size {
        return;
    }
    let index = surface_cache_update_index(gid.x, params);
    let lease = cells[index].lease & SURFACE_CACHE_FRAME_MASK;
    if !surface_cache_is_live(lease, params) {
        ray_work[gid.x].a.w = 0u;
        return;
    }
    ray_work[gid.x].a = vec4<u32>(bitcast<vec3<u32>>(cells[index].position), lease);
    ray_work[gid.x].b.x = cells[index].packed_normal;
    ray_work[gid.x].b.y = u32(cells[index].key.w) >> 3u;
}
