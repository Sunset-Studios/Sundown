// Four equal cosine-measure azimuth sectors. The uniform component preserves
// full support; the learned mass changes only the proposal, never visibility.
fn ptgi_guide_probabilities(mass: vec4<f32>) -> vec4<f32> {
    let total = dot(mass, vec4<f32>(1.0));
    return mix(vec4<f32>(0.25), mass / max(total, 1e-8), select(0.0, 0.5, total > 1e-8));
}

fn ptgi_guide_decode(packed: u32) -> vec4<f32> {
    let v = unpack4x8unorm(packed);
    return v / max(dot(v, vec4<f32>(1.0)), 1e-8);
}

fn ptgi_guide_sector(normal: vec3<f32>, direction: vec3<f32>) -> u32 {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.y) > 0.999);
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    let x = dot(tangent, direction);
    let y = dot(bitangent, direction);
    return select(select(2u, 3u, x >= 0.0), select(1u, 0u, x >= 0.0), y >= 0.0);
}

fn ptgi_guide_ratio(normal: vec3<f32>, direction: vec3<f32>, probability: vec4<f32>) -> f32 {
    return 4.0 * probability[ptgi_guide_sector(normal, direction)];
}

fn ptgi_guide_sample(u: f32, probability: vec4<f32>) -> f32 {
    var remaining = u;
    var sector = 0u;
    for (var i = 0u; i < 3u; i++) {
        if remaining < probability[sector] { break; }
        remaining   -= probability[sector];
        sector++;
    }
    return (f32(sector) + clamp(remaining / max(probability[sector], 1e-8), 0.0, 0.999999)) * 0.25;
}
