#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> src_counter: SrcCounter;
@group(1) @binding(4) var<storage, read_write> dst_counter: SrcCounterAtomic;

@group(1) @binding(5) var<storage, read_write> ranges: SrcRayRanges;

fn src_insert_parent(level: u32, grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let offset = src_hash_offset(level);
    let mask = src_hash_size(level) - 1u;
    let max_probes = src_max_probes(level);
    let probe_base = src_probe_offset(level);
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let slot = offset + ((kh.x + probe) & mask);
        // Lookup stops at the first empty slot; never skip one on a
        // spurious weak-CAS failure.
        var observed = 0u;
        for (var retry = 0u; retry < 4u; retry++) {
            let res = atomicCompareExchangeWeak(&hashmaps[slot].tag, 0u, kh.y);
            if res.exchanged {
                let idx = atomicAdd(&dst_counter.probe_count, 1u);
                if idx < max_probes {
                    probes[probe_base + idx] = SrcProbe(grid, lod);
                    ranges.slot[probe_base + idx] = slot;
                    atomicStore(&hashmaps[slot].probe_index, idx + 1u);
                    atomicMax(&dst_counter.thread_dispatch_x, (idx >> 6u) + 1u);
                    atomicMax(&dst_counter.probe_dispatch_x, idx + 1u);
                }
                return slot;
            }
            observed = res.old_value;
            if observed != 0u {
                break;
            }
        }
        if observed == kh.y { return slot; }
        if observed == 0u { break; }
    }
    return INVALID_IDX;
}

// End sparse plane ranges locally as angular resolution quadruples. A sibling
// may still supply a compatible parent for interval deposit.
@compute @workgroup_size(64, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let level = stage.level;
    let count = min(src_counter.probe_count, src_max_probes(level));
    if gid.x >= count {
        return;
    }
    let index = src_probe_offset(level) + gid.x;
    let p = probes[index];
    let slot = ranges.slot[index];
    let count_rays = atomicLoad(&ranges.cursor[slot]);
    let min_rays = 4u << (2u * level);
    var parent = INVALID_IDX;
    if p.lod <= SRC_MAX_LOD || count_rays >= min_rays {
        parent = src_insert_parent(level + 1u, p.grid >> vec3<u32>(1u), p.lod);
    }
    ranges.parent[slot] = parent;
    var start: u32;
    if parent == INVALID_IDX {
        start = atomicAdd(&ranges.global_cursor, count_rays);
    } else {
        start = atomicAdd(&ranges.cursor[parent], count_rays);
    }
    atomicStore(&ranges.cursor[slot], start);
}
