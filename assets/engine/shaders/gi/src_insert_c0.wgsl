fn src_insert_c0(grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let mask = SRC_HASH_SIZE_0 - 1u;
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let slot = SRC_HASH_OFFSET_0 + ((kh.x + probe) & mask);
        // Lookup stops at the first empty slot; never skip one on a
        // spurious weak-CAS failure.
        var observed = 0u;
        for (var retry = 0u; retry < 4u; retry++) {
            let res = atomicCompareExchangeWeak(&hashmaps[slot].tag, 0u, kh.y);
            if res.exchanged {
                let idx = atomicAdd(&counter_0._pad3, 1u);
                if idx < SRC_MAX_PROBES_0 {
                    probes[SRC_PROBE_OFFSET_0 + idx] = SrcProbe(grid, lod);
                    ranges.slot[idx] = slot;
                    atomicStore(&hashmaps[slot].probe_index, idx + 1u);
                    atomicMax(&counter_0.probe_count, idx + 1u);
                    if idx % 64u == 0u {
                        atomicAdd(&counter_0.thread_dispatch_x, 1u);
                    }
                    if idx == 0u {
                        counter_0.probe_dispatch_y = 2u;
                    }
                    if idx % 2u == 0u {
                        atomicAdd(&counter_0.probe_dispatch_x, 1u);
                    }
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
