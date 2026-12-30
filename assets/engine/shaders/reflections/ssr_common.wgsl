const SSR_MIRROR_ROUGHNESS = 0.05;
const REFLECTION_SOURCE_CAP = 32u;
const REFLECTION_SOURCE_MIN_ROUGHNESS = 0.08;
const PTGI_REFLECTION_MIN_ROUGHNESS = 0.24;

fn ssr_far_receiver_supported(normal: vec3<f32>, planar: bool) -> bool {
    return planar || normal.y >= 0.9;
}

// Only glossy receivers share a ray across a 2x2 block. Clamp partial edge blocks.
fn ssr_glossy_phase() -> vec2<u32> {
    let frame = u32(frame_info.frame_index);
    return vec2<u32>(frame & 1u, (frame >> 1u) & 1u);
}

fn ssr_glossy_receiver(cell: vec2<u32>, resolution: vec2<u32>) -> vec2<u32> {
    return min(cell * 2u + ssr_glossy_phase(), resolution - 1u);
}

fn ssr_strength(smra: vec4<f32>, normal: vec3<f32>) -> f32 {
    let roughness = clamp(smra.g, 0.0, 1.0);
    let strength = (1.0 - roughness) * max(smra.r, smra.b);
    return select(0.0, strength, roughness < 0.7 && strength > 0.001 && dot(normal, normal) >= 1e-5);
}

// Square-root encoding preserves short contact rays. Half floats represent all integers through 2048 exactly. Reserve zero for no support.
fn ssr_pack_support(strength: f32, hit_ratio: f32) -> f32 {
    return 1.0 + round(saturate(strength) * 31.0) * 64.0 + round(sqrt(saturate(hit_ratio)) * 63.0);
}

fn ssr_unpack_strength(support: f32) -> f32 {
    return floor((support - 1.0) / 64.0) / 31.0;
}

fn ssr_unpack_hit_ratio(support: f32) -> f32 {
    let encoded = f32(u32(max(support - 1.0, 0.0)) & 63u) / 63.0;
    return encoded * encoded;
}

// Perspective depth minus its asymptote is proportional to inverse camera distance.
fn ssr_depth_tolerance(depth: f32, projection: mat4x4<f32>) -> f32 {
    let relative = 0.03 * abs(depth + projection[2].z);
    return select(max(relative, 1e-6), 0.03 * abs(projection[2].z), abs(projection[3].w) >= 0.5);
}
