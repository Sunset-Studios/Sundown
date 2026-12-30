// A native volume probe can share a cell with multiple disconnected surface
// planes. Give each observed geometric chart its own source angular packet.
const SRC_CHART_SLOTS = 16u;
const SRC_CHART_WORDS = 3u;
const SRC_CHART_STRIDE = 1u + SRC_CHART_SLOTS * SRC_CHART_WORDS;
const SRC_CHART_HEADER = 12u;
fn src_chart_primary(slot: u32) -> u32 {
    return SRC_CHART_HEADER + slot * SRC_CHART_STRIDE;
}
fn src_chart_record(slot: u32, chart: u32) -> u32 {
    return src_chart_primary(slot) + 1u + chart * SRC_CHART_WORDS;
}
fn src_chart_normal(packed: u32) -> vec3<f32> {
    return decode_octahedral(vec2<f32>(f32(packed & 32767u),f32((packed >> 15u) & 32767u)) / 32767.0);
}
fn src_chart_key(position: vec3<f32>, packed: u32) -> u32 {
    let n = src_chart_normal(packed);
    let oct = vec2<u32>(clamp(floor(encode_octahedral_normalized(n) * 8.0),vec2<f32>(0.0),vec2<f32>(7.0)));
    let layer = bitcast<u32>(i32(round(dot(position,n) / SRC_BASE_SPACING)));
    return max(1u,((layer << 6u) | (oct.y << 3u) | oct.x) + 1u);
}
