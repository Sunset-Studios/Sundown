// Cycle through all four quadrants of each trace cell, including at odd resolutions.
fn ssr_receiver_offset() -> vec2<f32> {
    let frame = u32(frame_info.frame_index);
    let phase = vec2<u32>(frame & 1u, (frame >> 1u) & 1u);
    return 0.25 + 0.5 * vec2<f32>(phase);
}

fn ssr_receiver(cell: vec2<u32>, trace_size: vec2<u32>, resolution: vec2<u32>) -> vec2<i32> {
    let offset = ssr_receiver_offset();
    return uv_to_coord((vec2<f32>(cell) + offset) / vec2<f32>(trace_size), resolution);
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
