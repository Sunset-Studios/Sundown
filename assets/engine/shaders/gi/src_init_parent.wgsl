#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> src_counter: SrcCounter;
@group(1) @binding(4) var<storage, read_write> dst_counter: SrcCounterAtomic;

fn src_insert_parent(level: u32, grid: vec3<i32>, lod: u32) {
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
                    atomicStore(&hashmaps[slot].probe_index, idx + 1u);
                    atomicMax(&dst_counter.thread_dispatch_x, (idx >> 6u) + 1u);
                    atomicMax(&dst_counter.probe_dispatch_x, idx + 1u);
                }
                return;
            }
            observed = res.old_value;
            if observed != 0u {
                break;
            }
        }
        if observed == 0u || observed == kh.y {
            return;
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let level = stage.level;
    let count = min(src_counter.probe_count, src_max_probes(level));
    if gid.x >= count {
        return;
    }
    let p = probes[src_probe_offset(level) + gid.x];
    src_insert_parent(level + 1u, p.grid >> vec3<u32>(1u), p.lod & SRC_FACE_LOD_MASK);
}
