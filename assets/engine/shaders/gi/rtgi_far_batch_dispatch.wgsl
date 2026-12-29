#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage, read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(1)
fn cs() {
    let count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    let enabled = count > 0u && count <= RTGI_FAR_LIST_CAP;
    let prepare = (batch.size + 1023u) / 1024u;
    let emissive = (batch.size + 63u) / 64u;
    args[0] = select(prepare, 0u, enabled);
    args[1] = 1u;
    args[2] = 1u;
    args[3] = select(0u, prepare, enabled);
    args[4] = 1u;
    args[5] = 1u;
    args[6] = select(emissive, 0u, enabled);
    args[7] = 1u;
    args[8] = 1u;
    args[9] = select(0u, emissive, enabled);
    args[10] = 1u;
    args[11] = 1u;
}
