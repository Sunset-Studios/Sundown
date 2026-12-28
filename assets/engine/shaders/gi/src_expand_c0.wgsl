#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(1) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read_write> counter_0: SrcCounterAtomic;
@group(1) @binding(3) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(4) var<storage, read> extra_counts: array<u32>;
@group(1) @binding(5) var<uniform> baseline_counter: SrcCounter;

@group(1) @binding(6) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(7) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"
#include "gi/src_insert_c0.wgsl"

// Primary allocation is finished before either guarded or optional next-shell
// requests. Counts are read from immutable scratch storage so an expansion
// into another primary probe does not accidentally expand its observations.
fn src_expand_probe(gid: vec3<u32>, low_support: bool) {
    if capacity.enabled == 0u {return;}
    src_refinement_disabled = capacity._pad1 != 0u;
    let count = baseline_counter.probe_count;
    if gid.x >= min(count, SRC_MAX_PROBES_0) {
        return;
    }
    let p = probes[SRC_PROBE_OFFSET_0 + gid.x];
    let slot = ranges.slot[gid.x];
    let plane = ((p.lod >> 4u) & 3u) != 0u;
    let guarded = extra_counts[SRC_HASH_SIZE_0 + slot];
    if plane && (capacity.mode == 0u || (capacity.mode == 1u && src_refinement_probe(p,0u))) {return;}
    let observations = src_overlap_observations(count, extra_counts[slot], guarded, low_support);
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

// A fixed world packet can populate probes with no projected pixel. Reserve
// the exact tangent-space reconstruction halo before parent construction.
// Primaries and the existing next-shell requests already own their slots.
@compute @workgroup_size(64)
fn cs_world_halo(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_refinement_disabled = capacity._pad1 != 0u;
    if capacity.enabled == 0u || capacity.mode >= 2u || gid.x >= min(baseline_counter.probe_count,SRC_MAX_PROBES_0) {return;}
    let p = probes[gid.x];
    let axis = (p.lod >> 4u) & 3u;
    if axis == 0u || (capacity.mode == 1u && ((src_parent_lod(p.lod) != 1u && !src_refinement_probe(p,0u)) || baseline_counter.probe_count > SRC_MAX_PROBES_0 / 4u)) {return;}
    let x = axis % 3u;
    let y = (axis + 1u) % 3u;
    for (var k = 0u; k < 9u; k++) {
        var offset = vec3<i32>(0);
        offset[x] = i32(k % 3u) - 1;
        offset[y] = i32(k / 3u) - 1;
        let unused = src_insert_c0(p.grid + offset,p.lod);
    }
}
