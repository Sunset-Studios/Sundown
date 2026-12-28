#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
@group(1) @binding(0) var<uniform> batch:RTGIBatch;
@group(1) @binding(1) var<storage,read_write> compact:array<atomic<u32>>;
@group(1) @binding(2) var<storage,read_write> ray_work:array<RTGITraceWork>;
@compute @workgroup_size(128)
fn cs(@builtin(local_invocation_index) lane:u32) {
    let count=min(atomicLoad(&compact[0]),batch.size);
    let trace_groups=(count+63u)/64u;
    let shade_groups=(count+127u)/128u;
    if lane==0u {
        atomicStore(&compact[1],trace_groups);atomicStore(&compact[2],1u);atomicStore(&compact[3],1u);
        atomicStore(&compact[4],shade_groups);atomicStore(&compact[5],1u);atomicStore(&compact[6],1u);
    }
    let pad=count+lane;
    if pad<min(batch.size,shade_groups*128u) {ray_work[2u*batch.size+pad].trace_index=INVALID_IDX;}
}
