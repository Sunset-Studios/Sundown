struct OnlinePrior {
    rgb: vec3<f32>,
    count: f32,
    variance: f32,
    shadow: f32,
    contact: vec2<f32>,
};

// Thin edges can flip a depth-derived normal. Permit a closer shading-plane match
// only when the bilinear footprint has failed the geometric test.
fn online_prior(query: ReceiverToken, pixel: vec2<i32>, distance: f32) -> OnlinePrior {
    var prior: OnlinePrior;
    if update_params.z == 0u {return prior;}
    let size = params.resolution;
    let motion = textureLoad(motion_texture, pixel, 0);
    let uv = coord_to_uv(pixel, size) + motion.xy * vec2<f32>(-0.5, 0.5);
    let border = 1.0 / vec2<f32>(size);
    if any(uv < -border) || any(uv >= 1.0 + border) {return prior;}
    let surface = src_receiver(pixel, size, query.normal, textureLoad(depth_texture, pixel, 0).r, query.position, depth_texture, motion_texture);
    let texel = uv * vec2<f32>(size) - 0.5;
    let fraction = fract(texel);
    let tolerance = max(0.015, distance * 0.0015);
    let look = safe_normalize(query.position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
    var mass = 0.0;
    for (var i = 0u; i < 29u; i++) {
        if i == 4u {
            if mass >= 0.125 {break;}
            prior = OnlinePrior();
            mass = 0.0;
        }
        let fallback = i >= 4u;
        let offset = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let index = max(i, 4u) - 4u;
        let neighbor = vec2<i32>(i32(index % 5u), i32(index / 5u)) - 2;
        let p = select(vec2<i32>(floor(texel)) + offset, vec2<i32>(round(texel)) + neighbor, fallback);
        if any(vec2<u32>(p) >= size) {continue;}
        let sample = textureLoad(previous_color, p, 0);
        let state = textureLoad(previous_state, p, 0);
        if sample.w < 1.0 {continue;}
        let previous_normal = decode_octahedral(state.zw);
        let geometric = dot(surface.normal, previous_normal) >= 0.95;
        if !geometric && (!fallback || dot(query.normal, previous_normal) < 0.65) {continue;}
        let depth = textureLoad(previous_depth, p, 0).r;
        let delta = ptgi_previous_position(coord_to_uv(p, size), depth, bitcast<f32>(textureLoad(previous_tail, p, 0).w), u32(frame_info.view_index)) - query.position;
        let plane = select(query.normal, surface.normal, geometric);
        let grazing = abs(dot(plane, look));
        let reach = select(8.0, 16.0, fallback && params.primary_sampling == PTGI_HIT_DISTANCE);
        let radius = select(3.0, reach, geometric) / max(0.35, grazing);
        if abs(dot(delta, plane)) > tolerance || length(delta) > radius * tolerance {continue;}
        let factors = select(1.0 - fraction, fraction, offset != vec2<i32>(0));
        let displacement = vec2<f32>(p) - texel;
        let weight = select(factors.x * factors.y, 1.0 / (1.0 + dot(displacement, displacement)), fallback);
        prior.rgb = prior.rgb + weight * sample.rgb;
        prior.count = prior.count + weight * min(floor(sample.w), select(4.0, 2.0, fallback));
        prior.variance = prior.variance + weight * state.y;
        prior.shadow = prior.shadow + weight * fract(sample.w);
        if params.primary_sampling == PTGI_HIT_DISTANCE && !fallback && state.x > 0.0 && state.x < 1.0 {
            prior.contact = prior.contact + weight * ptgi_contact_unpack(state.x).xy;
        }
        mass = mass + weight;
    }
    if mass < 0.05 {return OnlinePrior();}
    prior.rgb = prior.rgb / mass;
    prior.count = clamp(prior.count / mass, 1.0, 4.0);
    prior.variance = prior.variance / mass;
    prior.shadow = prior.shadow / mass;
    prior.contact = prior.contact / mass;
    return prior;
}
