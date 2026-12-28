// A world-space ray packet has a fixed angular cardinality and phase.
// It must not depend on camera pixels, frame index or allocation order.
const SRC_WORLD_PACKET_RAYS = 16u;
fn src_world_normal(key: u32) -> vec3<f32> {
    let axis = (key >> 4u) & 3u;
    var n = vec3<f32>(0.0);
    if axis != 0u { n[axis - 1u] = select(1.0, -1.0, (key & 64u) != 0u); }
    return n;
}
fn src_world_packet_rays(level: u32) -> u32 { return SRC_WORLD_PACKET_RAYS << (2u * level); }
fn src_world_direction_index(key: u32, sample_index: u32, level: u32) -> u32 {
    // Shared physical phase across camera shells and tangential neighbors.
    return (hash(key & ~15u) & ~(src_world_packet_rays(level) - 1u)) | sample_index;
}
fn src_world_point(probe: SrcProbe, level: u32) -> vec3<f32> {
    var point = (vec3<f32>(probe.grid) + 0.5) * src_spacing(level, src_parent_lod(probe.lod));
    let axis = (probe.lod >> 4u) & 3u;
    if axis != 0u { point[axis - 1u] = f32(bitcast<i32>(probe.lod) >> 7u) * SRC_BASE_SPACING; }
    return point;
}

fn src_world_request_word(level: u32, slot: u32, cone: u32) -> u32 {
    let offset = select(select(0u,16384u,level == 2u),32768u,level == 3u);
    let words = 1u << (2u * (level - 1u));
    return offset + slot * words + (cone >> 5u);
}

// The angular bins are an exact nested Morton partition for axis-aligned
// anchors. Reverse Morton digit order, then fold the antipodal counterpart.
fn src_world_reverse_digits(value: u32, level: u32) -> u32 {
    let reversed = (reverseBits(value) >> (32u - 2u * (level + 2u))) & (src_world_packet_rays(level) - 1u);
    return ((reversed & 0x55555555u) << 1u) | ((reversed & 0xaaaaaaaau) >> 1u);
}
fn src_world_fold(key: u32, canonical: u32, level: u32) -> bool {
    let axis = (key >> 4u) & 3u;
    let sign = (key & 64u) != 0u;
    let top = 1u << (2u * (level + 1u));
    let negative = select(select(false,(canonical & top) != 0u,axis == 1u),(canonical & (top << 1u)) == 0u,axis == 2u);
    return negative != sign;
}
fn src_world_bin(key: u32, ordinal: u32, level: u32) -> u32 {
    let canonical = src_world_reverse_digits(ordinal,level);
    let half = src_world_packet_rays(level);
    let mask = (half - 1u) & 0xaaaaaaaau;
    return select(canonical,half | (canonical ^ mask),src_world_fold(key,canonical,level));
}
