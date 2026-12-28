struct SrcParentReservation {slot:u32, claimed:bool};
fn src_reserve_parent(level:u32, grid:vec3<i32>, lod:u32)->SrcParentReservation {
    let kh=src_probe_key_hash(grid,lod);
    let offset=src_hash_offset(level);let mask=src_hash_size(level)-1u;
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let slot = offset + ((kh.x + probe) & mask);
        var observed=0u;
        for (var retry = 0u; retry < 4u; retry++) {
            let res = atomicCompareExchangeWeak(&hashmaps[slot].tag, 0u, kh.y);
            if res.exchanged {return SrcParentReservation(slot,true);}
            observed = res.old_value;
            if observed != 0u { break; }
        }
        if observed == kh.y { return SrcParentReservation(slot, false); }
        if observed == 0u { break; }
    }
    return SrcParentReservation(INVALID_IDX,false);
}
fn src_publish_parent(level:u32,slot:u32,grid:vec3<i32>,lod:u32)->bool {
    let idx=atomicAdd(&dst_counter._pad1,1u);
    if idx>=src_max_probes(level){atomicAdd(&dst_counter._pad2,1u);atomicStore(&hashmaps[slot].probe_index,0u);return false;}
    let base=src_probe_offset(level);
    probes[base+idx]=SrcProbe(grid,lod);ranges.slot[base+idx]=slot;
    atomicStore(&hashmaps[slot].probe_index,idx+1u);
    atomicMax(&dst_counter.probe_count,idx+1u);
    atomicMax(&dst_counter.thread_dispatch_x,(idx>>6u)+1u);
    atomicMax(&dst_counter.probe_dispatch_x,idx+1u);
    return true;
}
fn src_insert_parent(level:u32,grid:vec3<i32>,lod:u32)->u32 {
    let reservation=src_reserve_parent(level,grid,lod);
    if reservation.slot==INVALID_IDX {atomicAdd(&dst_counter._pad2,1u);return INVALID_IDX;}
    if reservation.claimed {let ok=src_publish_parent(level,reservation.slot,grid,lod);}
    return reservation.slot;
}
fn src_parent_halo_bucket(grid:vec3<i32>,lod:u32)->u32 {
    let kh=src_probe_key_hash(grid,lod);return hash(kh.x^kh.y)&15u;
}
