#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read> counter: SrcCounter;
@group(1) @binding(1) var<storage, read_write> ranges: SrcRayRanges;

// The last cascade reserves absolute ranges. Lower levels already have
// offsets relative to their parents from the bottom-up count passes.
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= min(counter.probe_count, SRC_MAX_PROBES_3) { return; }
    let slot = ranges.slot[SRC_PROBE_OFFSET_3 + gid.x];
    let count = atomicLoad(&ranges.cursor[slot]);
    let start = atomicAdd(&ranges.global_cursor, count);
    atomicStore(&ranges.cursor[slot], start);
}
