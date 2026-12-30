#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<uniform> batch: RTGIBatch;
@group(1) @binding(1) var<storage,read_write> compact: array<atomic<u32>>;
@group(1) @binding(2) var<storage,read_write> ray_work: array<RTGITraceWork>;
@group(1) @binding(3) var<storage,read> original_dispatch: array<u32>;
@compute @workgroup_size(128)
fn cs(@builtin(local_invocation_index) lane: u32) {
    let count = min(atomicLoad(&compact[0]),batch.size);
    let trace_groups = (count + 63u) / 64u;
    let shade_groups = (count + 127u) / 128u;
    if lane == 0u {
        atomicStore(&compact[1],trace_groups);atomicStore(&compact[2],1u);atomicStore(&compact[3],1u);
        atomicStore(&compact[4],shade_groups);atomicStore(&compact[5],1u);atomicStore(&compact[6],1u);
        let far_count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
        let enabled = far_count > 0u && far_count <= RTGI_FAR_LIST_CAP;
        let dense_groups = original_dispatch[(batch.start / 262144u) * 12u + 3u];
        let emissive_groups = select(trace_groups,dense_groups,batch.cache_mode == 2u);
        atomicStore(&compact[7],select(emissive_groups,0u,enabled));atomicStore(&compact[8],1u);atomicStore(&compact[9],1u);
        atomicStore(&compact[10],select(0u,emissive_groups,enabled));atomicStore(&compact[11],1u);atomicStore(&compact[12],1u);
        let witness_groups = dense_groups >> (2u * (max(batch.cache_mode, 3u) - 3u));
        atomicStore(&compact[13], select(0u, witness_groups, enabled && far_count > 32u && batch.cache_mode > 2u));atomicStore(&compact[14], 1u);atomicStore(&compact[15], 1u);
    }
    let pad = count + lane;
    if pad < min(batch.size,shade_groups * 128u) {ray_work[2u * batch.size + pad].trace_index = INVALID_IDX;}
}
