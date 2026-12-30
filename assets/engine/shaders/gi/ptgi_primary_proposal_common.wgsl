// Same-frame receiver-owned proposal table. Each hash slot selects one
// representative receiver; exact key validation makes collisions fall back.
const PTGI_PROPOSAL_SLOTS = 8192u;
const PTGI_PROPOSAL_CAP = 192u;
const PTGI_PROPOSAL_HEADER_WORDS = 32u;
const PTGI_PROPOSAL_NEAR_CAP = 16u;
const PTGI_PROPOSAL_TABLE_WORDS = PTGI_PROPOSAL_SLOTS * (2u + PTGI_PROPOSAL_HEADER_WORDS + 2u * PTGI_PROPOSAL_CAP);
const PTGI_PROPOSAL_RECORDS = PTGI_PROPOSAL_TABLE_WORDS / 8u;
fn ptgi_proposal_base(records: u32) -> u32 { return (ptgi_tree_base(records) - PTGI_PROPOSAL_RECORDS) * 8u; }
const PTGI_PROPOSAL_CELL_WIDTH = 0.5;
fn ptgi_proposal_width(key: vec4<i32>) -> f32 {
    return PTGI_PROPOSAL_CELL_WIDTH * f32(1u << (u32(key.w) >> 8u));
}
fn ptgi_proposal_radius(key: vec4<i32>) -> f32 {
    return 1.5 * ptgi_proposal_width(key);
}

fn ptgi_proposal_key(receiver: vec4<u32>) -> vec4<i32> {
    let position = bitcast<vec3<f32>>(receiver.xyz);
    let n = min(vec2<u32>(unpack2x16unorm(receiver.w) * 16.0), vec2<u32>(15u));
    let distance = length(position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
    let level = min(u32(floor(log2(max(distance / 8.0, 1.0)))), 3u);
    let width = PTGI_PROPOSAL_CELL_WIDTH * f32(1u << level);
    return vec4<i32>(vec3<i32>(floor(position / width)), i32(n.x | (n.y << 4u) | (level << 8u)));
}
fn ptgi_proposal_slot(receiver: vec4<u32>) -> u32 {
    let key = ptgi_proposal_key(receiver);
    return surface_cache_hash(key).hash_value & (PTGI_PROPOSAL_SLOTS - 1u);
}
fn ptgi_proposal_header(slot: u32) -> u32 {
    return 2u * PTGI_PROPOSAL_SLOTS + slot * PTGI_PROPOSAL_HEADER_WORDS;
}
fn ptgi_proposal_cdf(slot: u32, offset: u32) -> u32 {
    return PTGI_PROPOSAL_SLOTS * (2u + PTGI_PROPOSAL_HEADER_WORDS) + (slot * PTGI_PROPOSAL_CAP + offset) * 2u;
}
