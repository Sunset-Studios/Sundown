// Geometry observations belong to actual upper SRC probes. The world key
// and interval remain independent of screen coverage and dispatch order.
const SRC_FAR_PROBE_COLS = 256u;
const SRC_FAR_PROBE_ROWS = 88u;
const SRC_FAR_PROBE_WITNESSES = 12u;
const SRC_FAR_PROBE_STRIDE = SRC_FAR_PROBE_WITNESSES + 1u;
fn src_far_upper_index(level: u32, slot: u32) -> u32 {return src_probe_offset(level) - SRC_MAX_PROBES_0 + slot;}
fn src_far_upper_level(index: u32) -> u32 {
    return select(select(1u,2u,index >= SRC_MAX_PROBES_1),3u,index >= SRC_MAX_PROBES_1 + SRC_MAX_PROBES_2);
}
fn src_far_upper_coord(index: u32) -> vec2<i32> {return vec2<i32>(i32(index % SRC_FAR_PROBE_COLS),i32(index / SRC_FAR_PROBE_COLS));}
fn src_far_witness_coord(index: u32, slot: u32) -> vec2<i32> {let c = src_far_upper_coord(index);return vec2<i32>(c.x * i32(SRC_FAR_PROBE_STRIDE) + i32(slot),c.y);}
