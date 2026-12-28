// Coarse, world-anchored conservative influence of bright small emitters.
// Hash collisions may only add optional fine receiver coverage.
const SRC_EMITTER_INFLUENCE_WIDTH = 6.0;
const SRC_EMITTER_INFLUENCE_MASK = 262143u;
const SRC_EMITTER_REFINED_LOD = 3u;
fn src_emitter_influence_hash(cell: vec3<i32>) -> u32 {
    let c = bitcast<vec3<u32>>(cell);
    return hash(hash(c.x + 0x9e3779b9u) ^ hash(c.y + 0x85ebca6bu) ^ hash(c.z + 0xc2b2ae35u));
}
fn src_emitter_influence_bits(cell: vec3<i32>) -> vec2<u32> {
    let h = src_emitter_influence_hash(cell);
    return vec2<u32>(h,hash(h ^ 0x916ab5cfu)) & vec2<u32>(SRC_EMITTER_INFLUENCE_MASK);
}
