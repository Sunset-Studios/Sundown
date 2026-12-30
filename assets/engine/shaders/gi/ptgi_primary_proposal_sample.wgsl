// The CDF is built at a stable world-cell center projected onto the
// representative receiver plane. It is only a sampling proposal.
fn ptgi_build_proposal(slot: u32) {
    let owner = ptgi_proposal_read(slot);
    if owner == 0u { return; }
    let header = ptgi_proposal_header(slot);
    ptgi_packet_count_set(slot, 0u);
    if ptgi_proposal_read(PTGI_PROPOSAL_SLOTS + slot) < 3u { return; }
    let receiver = ray_work[batch.size + owner - 1u].a;
    let key = ptgi_proposal_key(receiver);
    let n = surface_cache_normal(receiver.w);
    let pos = bitcast<vec3<f32>>(receiver.xyz);
    let center = (vec3<f32>(key.xyz) + 0.5) * ptgi_proposal_width(key);
    let anchor = center + n * dot(n, pos - center);
    ptgi_packet_count_set(slot, 0u);
    ptgi_proposal_write(header + 10u, 0u);
    ptgi_proposal_write(header + 27u, bitcast<u32>(ptgi_proposal_radius(key)));
    ptgi_proposal_write(header + 1u, 0u);
    ptgi_proposal_write(header + 2u, bitcast<u32>(anchor.x));
    ptgi_proposal_write(header + 3u, bitcast<u32>(anchor.y));
    ptgi_proposal_write(header + 4u, bitcast<u32>(anchor.z));
    ptgi_proposal_write(header + 5u, receiver.w);
    for (var j = 0u; j < 4u; j++) { ptgi_proposal_write(header + 6u + j, bitcast<u32>(key[j])); }
    let unused_hit = RTGIRayWork(vec4<u32>(INVALID_IDX), vec4<u32>(0u));
    let choice = rtgi_select_emitter_impl(anchor, n, 0u, unused_hit, n, true, false, false, true, slot);
    ptgi_proposal_write(header + 1u, bitcast<u32>(choice.total));
}

fn ptgi_packet_valid(slot: u32, receiver: vec4<u32>) -> bool {
    if slot >= PTGI_PROPOSAL_SLOTS || ptgi_proposal_read(slot) == 0u { return false; }
    let header = ptgi_proposal_header(slot);
    let count = ptgi_packet_count_get(slot);
    if count == 0u || count > PTGI_PROPOSAL_CAP || bitcast<f32>(ptgi_proposal_read(header + 1u)) <= 0.0 { return false; }
    let key = vec4<i32>(bitcast<i32>(ptgi_proposal_read(header+6u)), bitcast<i32>(ptgi_proposal_read(header+7u)), bitcast<i32>(ptgi_proposal_read(header+8u)), bitcast<i32>(ptgi_proposal_read(header+9u)));
    if any(key != ptgi_proposal_key(receiver)) { return false; }
    let anchor = bitcast<vec3<f32>>(vec3<u32>(ptgi_proposal_read(header+2u), ptgi_proposal_read(header+3u), ptgi_proposal_read(header+4u)));
    let delta = bitcast<vec3<f32>>(receiver.xyz) - anchor;
    let n = surface_cache_normal(receiver.w);
    let other = surface_cache_normal(ptgi_proposal_read(header+5u));
    let radius = ptgi_proposal_radius(key);
    return dot(delta, delta) <= radius * radius && dot(n, other) >= 0.98 && abs(dot(delta, other)) < max(0.04, ptgi_proposal_width(key) * 0.12);
}

fn ptgi_packet_prefix(packet: u32, offset: u32) -> f32 {
    return bitcast<f32>(ptgi_proposal_read(ptgi_proposal_cdf(packet, offset) + 1u));
}

fn ptgi_packet_mass(packet: u32, offset: u32) -> f32 {
    var lower = 0.0;
    if offset > 0u { lower = ptgi_packet_prefix(packet, offset - 1u); }
    return max(ptgi_packet_prefix(packet, offset) - lower, 0.0);
}

fn ptgi_packet_sample(packet: u32, u: f32) -> vec2<u32> {
    let cdf_target = min(u, 0.99999994) * bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(packet) + 1u));
    var low = 0u;
    var high = ptgi_packet_count_get(packet) - 1u;
    while low < high {
        let mid = (low + high) >> 1u;
        if cdf_target < ptgi_packet_prefix(packet, mid) { high = mid; } else { low = mid + 1u; }
    }
    return vec2<u32>(ptgi_proposal_read(ptgi_proposal_cdf(packet, low)), bitcast<u32>(ptgi_packet_mass(packet, low)));
}

fn ptgi_proposal_local_member(slot: u32, index: u32) -> bool {
    let header = ptgi_proposal_header(slot);
    let count = min(ptgi_proposal_read(header + 10u), PTGI_PROPOSAL_NEAR_CAP);
    for (var j = 0u; j < count; j++) {
        let offset = ptgi_proposal_read(header + 11u + j);
        if ptgi_proposal_read(ptgi_proposal_cdf(slot, offset)) == index && ptgi_packet_mass(slot, offset) > 0.0 { return true; }
    }
    return false;
}

fn ptgi_proposal_support(light: EmissiveLight, position: vec3<f32>) -> f32 {
    let width = rtgi_emitter_width(light.normal_area.w);
    let support_width = width * f32(rtgi_proposal_radius(width, false, emitters.header.light_count));
    let bounds = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - 1u];
    return select(rtgi_emitter_support(light.position_radius.xyz - position, support_width), 1.0, width == RTGI_LARGE_EMITTER_CELL_SIZE && ptgi_broad_full_reach(bounds.b.w));
}

fn ptgi_proposal_local(slot: u32, position: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let header = ptgi_proposal_header(slot);
    let count = min(ptgi_proposal_read(header + 10u), PTGI_PROPOSAL_NEAR_CAP);
    var result = vec3<f32>(0.0);
    for (var j = 0u; j < count; j++) {
        let offset = ptgi_proposal_read(header + 11u + j);
        if ptgi_packet_mass(slot, offset) <= 0.0 { continue; }
        let light = emitters.lights[ptgi_proposal_read(ptgi_proposal_cdf(slot, offset))];
        let delta = light.position_radius.xyz - position;
        if dot(delta, light.normal_area.xyz) >= 0.0 || !rtgi_near_emitter(light, position) { continue; }
        let support = ptgi_proposal_support(light, position);
        if support <= 0.0 { continue; }
        let tri = rtgi_emitter_triangle(light, position, true);
        let projected = rtgi_projected_solid_angle(tri, normal);
        let fraction = rtgi_local_fraction(tri, light, projected);
        if fraction > 0.0 {
            result += rtgi_local_unoccluded(light.radiance_weight.rgb, projected, support, fraction * rtgi_local_visibility(tri, position, normal));
        }
    }
    return result;
}

fn ptgi_packet_select(packet: u32, position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    let total = bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(packet) + 1u));
    let u = uint_to_normalized_float(hash(seed ^ 0xcbd271adu));
    let first = ptgi_packet_sample(packet, u);
    let second = ptgi_packet_sample(packet, fract(u + 0.5));
    var choice = EmitterChoice(first.x, bitcast<f32>(first.y), second.x, bitcast<f32>(second.y), 0.0, 0.0, 0.0, total, ptgi_proposal_local(packet, position, normal));
    // A primary-hit emitter may be absent from the anchor CDF. In that
    // case it keeps its original path weight, rather than losing energy.
    if rtgi_maybe_emissive(traced.a) {
        let count = ptgi_packet_count_get(packet);
        for (var j = 0u; j < count; j++) {
            let source = emitters.lights[ptgi_proposal_read(ptgi_proposal_cdf(packet, j))];
            if any(source.triangle != traced.a) { continue; }
            let delta = source.position_radius.xyz - position;
            let facing = -dot(primary, source.normal_area.xyz);
            if facing <= 0.0 { break; }
            let distance = bitcast<f32>(traced.b.w);
            var density = rtgi_triangle_pdf(distance * distance, facing, source.normal_area.w);
            if rtgi_near_emitter(source, position) {
                let tri = rtgi_emitter_triangle(source, position, true);
                if tri.solid_angle > 0.0 { density = 1.0 / tri.solid_angle; }
                if ptgi_proposal_local_member(packet, ptgi_proposal_read(ptgi_proposal_cdf(packet, j))) {
                    choice.hit_local = rtgi_local_fraction(tri, source, rtgi_projected_solid_angle(tri, normal));
                }
            }
            choice.hit_support = ptgi_proposal_support(source, position);
            choice.hit_density = ptgi_packet_mass(packet, j) * density;
            break;
        }
    }
    return choice;
}
