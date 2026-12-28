#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(1) var<storage,read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage,read_write> ranges: SrcRayRanges;
@group(1) @binding(3) var<storage,read_write> extra_counts: array<atomic<u32>>;
@group(1) @binding(4) var<storage,read_write> counter: SrcCounterAtomic;
@compute @workgroup_size(128)fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if capacity.enabled == 0u {return;}
    let i = id.x;
    if i < SRC_HASH_SIZE_0 {atomicStore(&hashmaps[i].tag,0u);atomicStore(&hashmaps[i].probe_index,0u);atomicStore(&ranges.cursor[i],0u);}
    if i < 2u * SRC_HASH_SIZE_0 {atomicStore(&extra_counts[i],0u);}
    if i == 0u {atomicStore(&counter.probe_count,0u);counter._pad0 = capacity.mode;counter._pad4 = capacity._pad1;atomicStore(&counter._pad1,0u);atomicStore(&counter._pad2,0u);atomicStore(&counter._pad3,0u);atomicStore(&counter.thread_dispatch_x,0u);atomicStore(&counter.probe_dispatch_x,0u);counter.probe_dispatch_y = 1u;}
}
