#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(1) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read_write> counter_0: SrcCounterAtomic;
@group(1) @binding(3) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(4) var<storage, read> extra_counts: array<u32>;
@group(1) @binding(5) var<uniform> baseline_counter: SrcCounter;

#include "gi/src_insert_c0.wgsl"

// Primary allocation is finished before either guarded or optional next-shell
// requests. Counts are read from immutable scratch storage so an expansion
// into another primary probe does not accidentally expand its observations.
fn src_expand_probe(gid: vec3<u32>, low_support: bool) {
    let count = baseline_counter.probe_count;
    if gid.x >= min(count, SRC_MAX_PROBES_0) {
        return;
    }
    let p = probes[SRC_PROBE_OFFSET_0 + gid.x];
    let slot = ranges.slot[gid.x];
    let observations = src_overlap_observations(count, extra_counts[slot], extra_counts[SRC_HASH_SIZE_0 + slot], low_support);
    if observations == 0u || src_parent_lod(p.lod) >= SRC_MAX_LOD {
        return;
    }
    let next = src_insert_c0(p.grid >> vec3<u32>(1u), p.lod + 1u);
    if next != INVALID_IDX {
        atomicAdd(&ranges.cursor[next], observations);
    }
}


@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_expand_probe(gid, false);
}

@compute @workgroup_size(64)
fn cs_small(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_expand_probe(gid, true);
}
