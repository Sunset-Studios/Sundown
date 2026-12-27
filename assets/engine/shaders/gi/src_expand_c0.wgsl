#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(1) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read_write> counter_0: SrcCounterAtomic;
@group(1) @binding(3) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(4) var<storage, read> extra_counts: array<u32>;
@group(1) @binding(5) var<uniform> baseline_counter: SrcCounter;

#include "gi/src_insert_c0.wgsl"

// The immutable baseline counter and extra counts were published by the
// preceding pass. Optional requests run after all baseline allocation and
// cannot grow the hash map past the fixed C0 probe budget.
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let count = baseline_counter.probe_count;
    if !src_allow_broad_shells(count) || gid.x >= count {
        return;
    }
    let p = probes[SRC_PROBE_OFFSET_0 + gid.x];
    let slot = ranges.slot[gid.x];
    let observations = extra_counts[slot];
    if observations == 0u || src_parent_lod(p.lod) >= SRC_MAX_LOD {
        return;
    }
    let next = src_insert_c0(p.grid >> vec3<u32>(1u), p.lod + 1u);
    if next != INVALID_IDX {
        atomicAdd(&ranges.cursor[next], observations);
    }
}
