// A complete adaptive source-tree cut. Refinement replaces a parent with
// all nonempty children. The cut is never truncated; coarse entries are
// sampled conditionally by the same tree with matching hit probabilities.
fn ptgi_cut_triangle_mass(index: u32, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let light = emitters.lights[index];
    let d = light.position_radius.xyz - position;
    return max(ptgi_tree_leaf_weight(light, position, normal),
        0.001 * light.radiance_weight.w / (1.0 + dot(d, d)));
}

fn ptgi_cut_node_mass(level: u32, index: u32, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let node = ptgi_tree_node(ptgi_tree_level_base(level) + index);
    if node.lo_power.w <= 0.0 { return 0.0; }
    let d = clamp(position, node.lo_power.xyz, node.hi_radius.xyz) - position;
    return max(ptgi_tree_importance(node, position, normal),
        0.001 * node.lo_power.w / (1.0 + dot(d, d)));
}

struct PtgiReceiverBounds {
    lo: vec3<f32>,
    hi: vec3<f32>,
    normal: vec3<f32>,
    normal_spread: f32,
};

// Reject only if the entire receiver packet is out of range, behind the
// source planes, or cannot see any part of the source above its horizon.
fn ptgi_cut_reachable(node: PtgiLightNode, receivers: PtgiReceiverBounds) -> bool {
    if node.lo_power.w <= 0.0 { return false; }
    let lo = node.lo_power.xyz - receivers.hi;
    let hi = node.hi_radius.xyz - receivers.lo;
    let nearest = max(max(lo, -hi), vec3<f32>(0.0));
    let reach = params.max_ray_length + node.hi_radius.w;
    if dot(nearest, nearest) > reach * reach + 0.001 { return false; }
    let far = select(lo, hi, receivers.normal >= vec3<f32>(0.0));
    let extent = length(max(abs(lo), abs(hi))) + node.hi_radius.w;
    if dot(receivers.normal, far) + node.hi_radius.w + receivers.normal_spread * extent < -0.001 { return false; }
    let facing = u32(node.normal_sum.w);
    if ((facing & 64u) != 0u) { return true; }
    for (var axis = 0u; axis < 3u; axis++) {
        let positive = (facing & (1u << (2u * axis))) != 0u;
        let negative = (facing & (1u << (2u * axis + 1u))) != 0u;
        if positive && receivers.hi[axis] >= node.lo_power[axis] - 0.001 { return true; }
        if negative && receivers.lo[axis] <= node.hi_radius[axis] + 0.001 { return true; }
    }
    return false;
}

fn ptgi_build_proposal(slot: u32) {
    let header = ptgi_proposal_header(slot);
    let resolution = ptgi_sample_resolution(params);
    let width = resolution.x;
    let columns = ptgi_packet_columns(width);
    let row = (batch.start / width) / 4u + slot / columns;
    let column = slot % columns;
    let origin_pixel = vec2<u32>(column * 4u, row * 4u);
    var owner = INVALID_IDX;
    var receiver_lo = vec3<f32>(1e30);
    var receiver_hi = vec3<f32>(-1e30);
    var representative_normal = vec3<f32>(0.0);
    var normal_spread = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let lane = (i + 10u) & 15u;
        let pixel = origin_pixel + vec2<u32>(lane & 3u, lane >> 2u);
        if pixel.x >= width || pixel.y >= resolution.y { continue; }
        let global_index = pixel.y * width + pixel.x;
        if global_index < batch.start || global_index >= batch.start + batch.size { continue; }
        let candidate = global_index - batch.start;
        if ray_work[candidate].a.x != RTGI_INACTIVE {
            let data = ray_work[batch.size + candidate].a;
            let n = surface_cache_normal(data.w);
            if owner == INVALID_IDX {
                owner = candidate;
                representative_normal = n;
            }
            normal_spread = max(normal_spread, length(n - representative_normal));
            let p = bitcast<vec3<f32>>(data.xyz);
            receiver_lo = min(receiver_lo, p);
            receiver_hi = max(receiver_hi, p);
        }
    }
    ptgi_proposal_write(header, 0u);
    ptgi_proposal_write(header + 2u, 0u);
    ptgi_proposal_write(header + 3u, 0u);
    if owner == INVALID_IDX { return; }
    let receiver = ray_work[batch.size + owner].a;
    let position = bitcast<vec3<f32>>(receiver.xyz);
    let normal = representative_normal;
    let receivers = PtgiReceiverBounds(receiver_lo, receiver_hi, normal, normal_spread);
    if !ptgi_cut_reachable(ptgi_tree_node(ptgi_tree_level_base(4u)), receivers) { return; }
    var keys: array<u32, PTGI_PROPOSAL_CAP>;
    var masses: array<f32, PTGI_PROPOSAL_CAP>;
    var queue: array<u32, PTGI_PROPOSAL_CAP>;
    keys[0] = ptgi_cut_key(4u, 0u);
    masses[0] = ptgi_cut_node_mass(4u, 0u, position, normal);
    var frontier_mass = masses[0];
    queue[0] = 0u;
    var queued = 1u;
    var count = 1u;
    let records = arrayLength(&ray_work);
    let leaf_metadata = ptgi_tree_leaf_meta_base(records);
    let leaf_cdf = ptgi_tree_leaf_cdf_base(records);
    for (var iteration = 0u; iteration < PTGI_PROPOSAL_CAP * 2u; iteration++) {
        if queued == 0u { break; }
        let selected = queue[0u];
        let old_mass = masses[selected];
        if old_mass <= 0.001 * frontier_mass { break; }
        queued--;
        if queued > 0u {
            let last = queue[queued];
            var parent = 0u;
            loop {
                let left = parent * 2u + 1u;
                if left >= queued { break; }
                var child = left;
                if left + 1u < queued && masses[queue[left + 1u]] > masses[queue[left]] { child = left + 1u; }
                if masses[last] >= masses[queue[child]] { break; }
                queue[parent] = queue[child];
                parent = child;
            }
            queue[parent] = last;
        }
        let key = keys[selected];
        let level = ptgi_cut_level(key);
        let index = ptgi_cut_index(key);
        let available = PTGI_PROPOSAL_CAP - count + 1u;
        var n = 0u;
        var child_mask = 0u;
        if level > 0u {
            for (var j = 0u; j < 8u; j++) {
                let node = ptgi_tree_node(ptgi_tree_level_base(level - 1u) + index * 8u + j);
                if ptgi_cut_reachable(node, receivers) { child_mask |= 1u << j; n++; }
            }
        } else {
            n = ptgi_tree_word(leaf_metadata + 2u * index + 1u);
        }
        if n == 0u {
            masses[selected] = 0.0;
            frontier_mass -= old_mass;
            continue;
        }
        if n > available { continue; }
        frontier_mass -= old_mass;
        let begin = select(0u, ptgi_tree_word(leaf_metadata + 2u * index), level == 0u);
        for (var j = 0u; j < n; j++) {
            let dest = select(count + j - 1u, selected, j == 0u);
            var new_mass = 0.0;
            if level > 0u {
                let child = index * 8u + firstTrailingBit(child_mask);
                child_mask &= child_mask - 1u;
                keys[dest] = ptgi_cut_key(level - 1u, child);
                new_mass = ptgi_cut_node_mass(level - 1u, child, position, normal);
            } else {
                let emitter = ptgi_tree_word(leaf_cdf + 2u * (begin + j));
                keys[dest] = PTGI_PROPOSAL_TRIANGLE | emitter;
                new_mass = ptgi_cut_triangle_mass(emitter, position, normal);
            }
            masses[dest] = new_mass;
            frontier_mass += new_mass;
            if level > 0u {
                var current = queued;
                queued++;
                while current > 0u {
                    let parent = (current - 1u) / 2u;
                    if masses[queue[parent]] >= new_mass { break; }
                    queue[current] = queue[parent];
                    current = parent;
                }
                queue[current] = dest;
            }
        }
        count += n - 1u;
        if count == PTGI_PROPOSAL_CAP { break; }
    }
    var total = 0.0;
    var near_mask = vec2<u32>(0u);
    for (var i = 0u; i < count; i++) {
        let key = keys[i];
        if (((key & PTGI_PROPOSAL_TRIANGLE) == 0u) && ptgi_cut_level(key) == 0u) {
            let leaf = ptgi_cut_index(key);
            let begin = ptgi_tree_word(leaf_metadata + 2u * leaf);
            let n = ptgi_tree_word(leaf_metadata + 2u * leaf + 1u);
            if n > 0u && n <= 8u {
                var mass = 0.0;
                for (var j = 0u; j < n; j++) {
                    mass += ptgi_cut_triangle_mass(ptgi_tree_word(leaf_cdf + 2u * (begin + j)), position, normal);
                }
                masses[i] = mass;
            }
        }
        total += masses[i];
        ptgi_packet_store(slot, i, key, total);
        var near_bound = false;
        if ((key & PTGI_PROPOSAL_TRIANGLE) != 0u) {
            let light = emitters.lights[ptgi_cut_index(key)];
            let d = clamp(light.position_radius.xyz, receiver_lo, receiver_hi) - light.position_radius.xyz;
            let radius = 4.0 * light.position_radius.w;
            let n = light.normal_area.xyz;
            let plane_lo = dot(select(receiver_hi, receiver_lo, n >= vec3<f32>(0.0)) - light.position_radius.xyz, n);
            let plane_hi = dot(select(receiver_lo, receiver_hi, n >= vec3<f32>(0.0)) - light.position_radius.xyz, n);
            near_bound = dot(d, d) < radius * radius + 1e-4 && plane_hi >= -0.0001 && plane_lo <= 1.0001;
        } else {
            let node = ptgi_tree_node(ptgi_tree_level_base(ptgi_cut_level(key)) + ptgi_cut_index(key));
            let d = max(max(receiver_lo - node.hi_radius.xyz, node.lo_power.xyz - receiver_hi), vec3<f32>(0.0));
            let radius = 4.0 * node.hi_radius.w;
            near_bound = dot(d, d) < radius * radius + 1e-4 && ptgi_near_plane_possible(node, receiver_lo, receiver_hi);
        }
        near_mask[i >> 5u] |= u32(near_bound && masses[i] > 0.0) << (i & 31u);
    }
    ptgi_proposal_write(header + 2u, near_mask.x);
    ptgi_proposal_write(header + 3u, near_mask.y);
    ptgi_proposal_write(header + 1u, bitcast<u32>(total));
    ptgi_packet_count_set(slot, count);
}

fn ptgi_packet_prefix(packet: u32, offset: u32) -> f32 {
    return bitcast<f32>(ptgi_proposal_read(ptgi_proposal_cdf(packet, offset) + 1u));
}
fn ptgi_packet_mass(packet: u32, offset: u32) -> f32 {
    var lower = 0.0;
    if offset > 0u { lower = ptgi_packet_prefix(packet, offset - 1u); }
    return max(ptgi_packet_prefix(packet, offset) - lower, 0.0);
}
fn ptgi_packet_sample(packet: u32, u: f32) -> vec3<u32> {
    let cdf_target = min(u, 0.99999994) * bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(packet) + 1u));
    var low = 0u;
    var high = ptgi_packet_count_get(packet) - 1u;
    while low < high {
        let mid = (low + high) >> 1u;
        if cdf_target < ptgi_packet_prefix(packet, mid) { high = mid; } else { low = mid + 1u; }
    }
    let mass = ptgi_packet_mass(packet, low);
    let previous = ptgi_packet_prefix(packet, low) - mass;
    let coordinate = clamp((cdf_target - previous) / max(mass, 1e-24), 0.0, 0.99999994);
    return vec3<u32>(ptgi_proposal_read(ptgi_proposal_cdf(packet, low)), bitcast<u32>(mass), bitcast<u32>(coordinate));
}

fn ptgi_cut_draw(key: u32, position: vec3<f32>, normal: vec3<f32>, coordinate: f32) -> PtgiTreeDraw {
    if ((key & PTGI_PROPOSAL_TRIANGLE) != 0u) {
        return PtgiTreeDraw(ptgi_cut_index(key), 1.0);
    }
    return ptgi_tree_stratified_subtree(position, normal, coordinate, ptgi_cut_level(key), ptgi_cut_index(key));
}

fn ptgi_cut_pdf(packet: u32, emitter: u32, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let leaf = ptgi_tree_get_leaf(emitters.lights[emitter].position_radius.xyz);
    for (var i = 0u; i < ptgi_packet_count_get(packet); i++) {
        let key = ptgi_proposal_read(ptgi_proposal_cdf(packet, i));
        if ((key & PTGI_PROPOSAL_TRIANGLE) != 0u) {
            if ptgi_cut_index(key) == emitter { return ptgi_packet_mass(packet, i); }
        } else {
            let level = ptgi_cut_level(key);
            if ((leaf >> (level * 3u)) == ptgi_cut_index(key)) {
                return ptgi_packet_mass(packet, i) * ptgi_tree_pdf_subtree(emitter, position, normal, level, 0u);
            }
        }
    }
    return 0.0;
}

// The packet also conservatively covers every near source that could
// contribute to a member receiver. Evaluate its actual geometry per pixel.
fn ptgi_packet_local(packet: u32, position: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    var result = vec3<f32>(0.0);
    for (var word = 0u; word < 2u; word++) {
        var mask = ptgi_proposal_read(ptgi_proposal_header(packet) + 2u + word);
        while mask != 0u {
            let i = word * 32u + firstTrailingBit(mask);
            mask &= mask - 1u;
            let key = ptgi_proposal_read(ptgi_proposal_cdf(packet, i));
            if ((key & PTGI_PROPOSAL_TRIANGLE) != 0u) {
                result += ptgi_tree_local_light(ptgi_cut_index(key), position, normal);
            } else {
                result += ptgi_tree_local_subtree(position, normal, ptgi_cut_level(key), ptgi_cut_index(key));
            }
        }
    }
    return result;
}

fn ptgi_packet_select(packet: u32, position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    var choice = EmitterChoice(INVALID_IDX, 0.0, INVALID_IDX, 0.0, 0.0, 0.0, 0.0, 1.0, ptgi_packet_local(packet, position, normal));
    let total = bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(packet) + 1u));
    if total <= 0.0 || ptgi_packet_count_get(packet) == 0u { return choice; }
    let u = uint_to_normalized_float(hash(seed ^ 0xcbd271adu));
    let first = ptgi_packet_sample(packet, u);
    let a = ptgi_cut_draw(first.x, position, normal, bitcast<f32>(first.z));
    choice.total = total;
    choice.index = a.index;
    choice.weight = (bitcast<f32>(first.y) / total) * a.probability * choice.total;
    if total > 0.5 {
        let second = ptgi_packet_sample(packet, fract(u + 0.5));
        let b = ptgi_cut_draw(second.x, position, normal, bitcast<f32>(second.z));
        choice.second_index = b.index;
        choice.second_weight = bitcast<f32>(second.y) * b.probability;
    }
    let hit = ptgi_tree_find_hit(traced.a);
    if hit != INVALID_IDX {
        let light = emitters.lights[hit];
        let facing = -dot(primary, light.normal_area.xyz);
        if facing > 0.0 {
            let distance = bitcast<f32>(traced.b.w);
            var density = rtgi_triangle_pdf(distance * distance, facing, light.normal_area.w);
            if rtgi_near_emitter(light, position) {
                let tri = rtgi_emitter_triangle(light, position, true);
                if tri.solid_angle > 0.0 {
                    density = 1.0 / tri.solid_angle;
                    choice.hit_local = rtgi_local_fraction(tri, light, rtgi_projected_solid_angle(tri, normal));
                }
            }
            choice.hit_density = ptgi_cut_pdf(packet, hit, position, normal) * density * choice.total / total;
            choice.hit_support = 1.0;
        }
    }
    return choice;
}
