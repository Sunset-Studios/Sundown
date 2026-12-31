// Each contiguous packet of primary wavefront rays owns one complete source-tree cut.
const PTGI_PROPOSAL_CAP = 48u;
const PTGI_PROPOSAL_HEADER_WORDS = 8u;
const PTGI_PROPOSAL_PACKET_WORDS = PTGI_PROPOSAL_HEADER_WORDS + 2u * PTGI_PROPOSAL_CAP;
const PTGI_PROPOSAL_TRIANGLE = 0x80000000u;

fn ptgi_proposal_base(records: u32) -> u32 {
    return ptgi_tree_base(records) * 8u - ptgi_packet_count(ptgi_sample_resolution(params).x, batch.start, batch.size) * PTGI_PROPOSAL_PACKET_WORDS;
}
fn ptgi_proposal_header(slot: u32) -> u32 {
    return slot * PTGI_PROPOSAL_PACKET_WORDS;
}
fn ptgi_proposal_cdf(slot: u32, offset: u32) -> u32 {
    return ptgi_proposal_header(slot) + PTGI_PROPOSAL_HEADER_WORDS + 2u * offset;
}
fn ptgi_cut_key(level: u32, index: u32) -> u32 {
    return (level << 16u) | index;
}
fn ptgi_cut_level(key: u32) -> u32 { return (key >> 16u) & 7u; }
fn ptgi_cut_index(key: u32) -> u32 { return key & 0xffffu; }

fn ptgi_packet_index(local_index: u32) -> u32 {
    let width = ptgi_sample_resolution(params).x;
    let pixel = batch.start + local_index;
    return ((pixel / width) / 4u - (batch.start / width) / 4u) * ptgi_packet_columns(width) + (pixel % width) / 4u;
}
