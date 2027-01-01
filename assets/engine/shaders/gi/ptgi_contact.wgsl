// Use all 14 * 1024 normal binary16 codes below one. Zero remains invalid.
fn ptgi_contact_pack(near_mass: f32, confidence: f32, previous: f32) -> f32 {
    let near_bin = u32(round(clamp(near_mass * 25.0, 0.0, 15.0)));
    let support = u32(round(saturate(confidence) * 13.0));
    let history = u32(round(clamp(previous * 128.0, 0.0, 63.0)));
    return unpack2x16float(0x0400u + near_bin + (history << 4u) + (support << 10u)).x;
}

fn ptgi_contact_unpack(metadata: f32) -> vec3<f32> {
    let bits = max(0x0400u, pack2x16float(vec2<f32>(metadata, 0.0))) - 0x0400u;
    return vec3<f32>(f32(bits & 15u) / 25.0, f32(bits >> 10u) / 13.0, f32((bits >> 4u) & 63u) / 128.0);
}

fn ptgi_contact_width(signals: vec3<f32>) -> f32 {
    let contact = max(signals.z, 0.65 * signals.x * signals.y);
    return 0.96 - 0.76 * smoothstep(0.04, 0.32, contact);
}

// Track the short-hit CDF and the conditional darkening on different time scales.
// Release unsupported bins fast enough to escape the last half-precision code.
fn ptgi_contact_update(current: vec2<f32>, prior: vec2<f32>, age: f32) -> vec2<f32> {
    let persistence = vec2<f32>(0.68, 0.78) * smoothstep(0.0, 2.0, age);
    let release = select(persistence, min(persistence, vec2<f32>(0.42)), current < vec2<f32>(0.02, 0.04));
    return mix(current, prior, release);
}
