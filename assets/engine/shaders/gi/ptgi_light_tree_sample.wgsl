// Included after receiver-local spherical integration helpers.
fn ptgi_tree_word(i: u32) -> u32 {
    let r = ray_work[i >> 3u];
    return select(r.a[i & 3u],r.b[i & 3u],(i & 4u) != 0u);
}

fn ptgi_tree_node(index: u32) -> PtgiLightNode {
    let offset = ptgi_tree_base(arrayLength(&ray_work)) + 2u * index;
    let a = ray_work[offset];
    let b = ray_work[offset+1u];
    return PtgiLightNode(bitcast<vec4<f32>>(a.a),bitcast<vec4<f32>>(a.b),bitcast<vec4<f32>>(b.a),bitcast<vec4<f32>>(b.b));
}

fn ptgi_tree_get_leaf(position: vec3<f32>) -> u32 {
    let bounds = arrayLength(&ray_work)-RTGI_EMITTER_RECORDS-RTGI_EMITTER_GRIDS;
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var layer = 0u; layer < 2u; layer++) {
        let r = ray_work[bounds+layer];
        let a = bitcast<vec3<i32>>(~r.a.xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        let b = bitcast<vec3<i32>>(r.b.xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        if all(a<=b) {
            let width = select(RTGI_EMITTER_CELL_SIZE,RTGI_LARGE_EMITTER_CELL_SIZE,layer!=0u);
            lo = min(lo,vec3<f32>(a)*width);
            hi = max(hi,(vec3<f32>(b)+1.0)*width);
        }
    }
    return ptgi_tree_leaf(position,lo,hi);
}

// A source is ineligible only when no point of any triangle in the node
// can produce a valid ray in the engine's hemisphere and trace distance.
fn ptgi_tree_reachable(node: PtgiLightNode, position: vec3<f32>, normal: vec3<f32>) -> bool {
    if node.lo_power.w<=0.0 { return false; }
    let closest = clamp(position,node.lo_power.xyz,node.hi_radius.xyz)-position;
    let reach = params.max_ray_length+node.hi_radius.w;
    if dot(closest,closest)>reach*reach + 0.001 { return false; }
    let corner = select(node.lo_power.xyz,node.hi_radius.xyz,normal>=vec3<f32>(0.0));
    if dot(normal,corner-position)+node.hi_radius.w < -0.001 { return false; }
    let facing = u32(node.normal_sum.w);
    if ((facing & 64u)!=0u) { return true; }
    for (var axis=0u; axis<3u; axis++) {
        let positive = (facing & (1u << (2u * axis))) != 0u;
        let negative = (facing & (1u << (2u * axis + 1u))) != 0u;
        if positive && position[axis] > node.lo_power[axis] - 0.001 { return true; }
        if negative && position[axis] < node.hi_radius[axis] + 0.001 { return true; }
    }
    return false;
}

// Node importance is only a proposal, never a visibility or energy estimate.
// Soft facing floors retain support even when a normal cluster is mixed.
fn ptgi_tree_importance(node: PtgiLightNode, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if !ptgi_tree_reachable(node,position,normal) { return 0.0; }
    let flux = node.lo_power.w;
    let center = node.center_sum.xyz / flux;
    let mean_radius_sq = node.center_sum.w / flux;
    let nearest = clamp(position,node.lo_power.xyz,node.hi_radius.xyz);
    let span = node.hi_radius.xyz-node.lo_power.xyz;
    let centroid_delta = center-position;
    let near_delta = nearest-position;
    // Nearby parts of a long strip dominate its flux. A centroid-only
    // inverse-square proxy would miss this; blending toward the nearest
    // centroid bound is substantially less sensitive to cluster extent.
    let d2 = max(dot(near_delta,near_delta)+0.2*min(dot(span,span),dot(centroid_delta,centroid_delta)),0.25*mean_radius_sq+1e-4);
    let representative = mix(center,nearest,0.5)-position;
    let direction = safe_normalize(representative);
    let normal_mean = node.normal_sum.xyz/flux;
    let radius_spread = min(sqrt(mean_radius_sq/d2),1.0);
    let spatial_spread = min(length(span)*inverseSqrt(d2),1.0);
    let facing_corner = select(node.lo_power.xyz,node.hi_radius.xyz,normal>=vec3<f32>(0.0));
    let receiver_bound = clamp(dot(normal,facing_corner-position)*inverseSqrt(d2)+radius_spread,0.0,1.0);
    let receiver_facing = max(0.002,0.8*max(dot(direction,normal),0.0)+0.2*receiver_bound);
    let emitter_facing = max(0.002,dot(-direction,normal_mean)+0.5*(1.0-length(normal_mean))+0.1*spatial_spread);
    return flux * min(emitter_facing,1.0) * min(receiver_facing,1.0) / d2;
}

fn ptgi_tree_leaf_weight(light: EmissiveLight, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let delta = light.position_radius.xyz-position;
    let reach=params.max_ray_length+light.position_radius.w;
    if dot(delta,delta)>reach*reach+0.001 || dot(normal,delta)+light.position_radius.w<=0.0 || dot(light.normal_area.xyz,delta)>=0.0 { return 0.0; }
    let distance_sq = max(dot(delta,delta),1e-6);
    let direction = delta * inverseSqrt(distance_sq);
    var projected = min(emissive_projected_area(light,direction,distance_sq),PI)*max(dot(normal,direction),0.0);
    if !CACHE_RAYS && dot(light.normal_area.xyz,delta)<0.0 &&
       (rtgi_near_emitter(light,position) || dot(normal,delta)<light.position_radius.w) {
        let tri = rtgi_emitter_triangle(light,position,false);
        projected = rtgi_projected_solid_angle(tri,normal);
    }
    return max(luminance(light.radiance_weight.rgb)*projected,
        0.0001*light.radiance_weight.w/max(distance_sq,0.001));
}

struct PtgiTreeDraw {
    index: u32,
    probability: f32,
};

fn ptgi_tree_leaf_prefix(cdf: u32, index: u32) -> f32 {
    return bitcast<f32>(ptgi_tree_word(cdf + 2u * index + 1u));
}

fn ptgi_tree_leaf_probability(cdf: u32, begin: u32, end: u32, index: u32) -> f32 {
    let total = ptgi_tree_leaf_prefix(cdf, end);
    var previous = 0.0;
    if index > begin { previous = ptgi_tree_leaf_prefix(cdf, index - 1u); }
    return max(ptgi_tree_leaf_prefix(cdf, index) - previous, 0.0) / max(total, 1e-24);
}

fn ptgi_tree_fast_leaf_draw(leaf: u32, coordinate: f32) -> PtgiTreeDraw {
    let records = arrayLength(&ray_work);
    let leaf_metadata = ptgi_tree_leaf_meta_base(records) + 2u * leaf;
    let begin = ptgi_tree_word(leaf_metadata);
    let count = ptgi_tree_word(leaf_metadata + 1u);
    if count == 0u { return PtgiTreeDraw(INVALID_IDX, 0.0); }
    let end = begin + count - 1u;
    let cdf = ptgi_tree_leaf_cdf_base(records);
    let total = ptgi_tree_leaf_prefix(cdf, end);
    let sample_mass = min(coordinate, 0.99999994) * total;
    var low = begin;
    var high = end;
    while low < high {
        let mid = low + (high - low) / 2u;
        if sample_mass < ptgi_tree_leaf_prefix(cdf, mid) { high = mid; } else { low = mid + 1u; }
    }
    return PtgiTreeDraw(ptgi_tree_word(cdf + 2u * low), ptgi_tree_leaf_probability(cdf, begin, end, low));
}

fn ptgi_tree_fast_leaf_pdf(leaf: u32, emitter: u32) -> f32 {
    let records = arrayLength(&ray_work);
    let leaf_metadata = ptgi_tree_leaf_meta_base(records) + 2u * leaf;
    let begin = ptgi_tree_word(leaf_metadata);
    let count = ptgi_tree_word(leaf_metadata + 1u);
    let item = ptgi_tree_word(ptgi_tree_leaf_offset_base(records) + emitter);
    if count == 0u || item < begin || item >= begin + count { return 0.0; }
    return ptgi_tree_leaf_probability(ptgi_tree_leaf_cdf_base(records), begin, begin + count - 1u, item);
}

// Mix receiver-dependent target with a small flux component at every
// branch. This avoids extreme importance ratios for isolated bright
// triangles in a geometrically heterogeneous cluster.
fn ptgi_tree_children(parent: u32, level: u32, position: vec3<f32>, normal: vec3<f32>) -> array<f32,8> {
    let child_base = ptgi_tree_level_base(level)+parent*8u;
    var projected: array<f32,8>;
    var powers: array<f32,8>;
    var projected_sum = 0.0;
    var power_sum = 0.0;
    for (var child = 0u; child<8u; child++) {
        let node = ptgi_tree_node(child_base+child);
        projected[child] = ptgi_tree_importance(node,position,normal);
        powers[child] = select(0.0,node.lo_power.w,projected[child]>0.0);
        projected_sum += projected[child];
        power_sum += powers[child];
    }
    for (var child = 0u; child<8u; child++) {
        projected[child] = 0.9 * projected[child]/max(projected_sum,1e-24) + 0.1*powers[child]/max(power_sum,1e-24);
    }
    return projected;
}

fn ptgi_tree_draw_subtree(position: vec3<f32>, normal: vec3<f32>, seed: u32, start_level: u32, start_index: u32, cut_level: u32) -> PtgiTreeDraw {
    var index = start_index;
    var probability = 1.0;
    // Descend only to the last parent. At the final cut, evaluate exact
    // triangle proposal weights over all eight child leaves.
    for (var level = start_level; level>cut_level; level--) {
        let weights = ptgi_tree_children(index,level-1u,position,normal);
        let threshold = uint_to_normalized_float(hash(seed ^ (level*0x9e3779b9u)));
        var cumulative = 0.0;
        var selected = 0u;
        for (var child = 0u; child < 8u; child++) {
            if weights[child]>0.0 { selected = child; }
            cumulative += weights[child];
            if threshold < cumulative { break; }
        }
        if weights[selected]<=0.0 { return PtgiTreeDraw(INVALID_IDX,0.0); }
        probability *= weights[selected];
        index = index*8u+selected;
    }
#if PTGI_PRIMARY_SHARED
    let drawn = ptgi_tree_fast_leaf_draw(index, uint_to_normalized_float(hash(seed ^ 0x85ebca6bu)));
    return PtgiTreeDraw(drawn.index, probability * drawn.probability);
#else
    let base = ptgi_tree_link_base(arrayLength(&ray_work));
    var result = PtgiTreeDraw(INVALID_IDX,0.0);
    var sum = 0.0;
    var best = 1e30;
    let leaf_count = 1u << (3u*cut_level);
    for (var leaf = 0u; leaf<leaf_count; leaf++) {
        var link = ptgi_tree_word(base+index*leaf_count+leaf);
        while link != 0u {
            let emitter = link-1u;
            let light = emitters.lights[emitter];
            let weight = ptgi_tree_leaf_weight(light,position,normal);
            sum += weight;
            let draw = max(uint_to_normalized_float(hash(seed ^ rtgi_emitter_triangle_hash(light.triangle) ^ 0x85ebca6bu)),1e-7);
            let score = -log(draw)/max(weight,1e-24);
            if weight>0.0 && score < best {
                result = PtgiTreeDraw(emitter,weight);
                best = score;
            }
            link = ptgi_tree_word(base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+emitter);
        }
    }
    result.probability *= probability/max(sum,1e-24);
    return result;
#endif
}

fn ptgi_tree_stratified_subtree(position: vec3<f32>, normal: vec3<f32>, coordinate: f32, start_level: u32, start_index: u32) -> PtgiTreeDraw {
    var index = start_index;
    var probability = 1.0;
    var u = coordinate;
    for (var level = start_level; level > 0u; level--) {
        let weights = ptgi_tree_children(index, level - 1u, position, normal);
        var cumulative = 0.0;
        var lower = 0.0;
        var selected = INVALID_IDX;
        for (var child = 0u; child < 8u; child++) {
            let weight = weights[child];
            if weight <= 0.0 { continue; }
            selected = child;
            lower = cumulative;
            cumulative += weight;
            if u < cumulative { break; }
        }
        if selected == INVALID_IDX { return PtgiTreeDraw(INVALID_IDX, 0.0); }
        probability *= weights[selected];
        u = clamp((u - lower) / weights[selected], 0.0, 0.99999994);
        index = index * 8u + selected;
    }
    let draw = ptgi_tree_fast_leaf_draw(index, u);
    return PtgiTreeDraw(draw.index, probability * draw.probability);
}

fn ptgi_tree_draw(position: vec3<f32>, normal: vec3<f32>, seed: u32) -> PtgiTreeDraw {
    return ptgi_tree_draw_subtree(position, normal, seed, 4u, 0u, select(1u, 0u, CACHE_RAYS));
}

fn ptgi_tree_find_hit(tri: vec4<u32>) -> u32 {
    if !rtgi_maybe_emissive(tri) { return INVALID_IDX; }
    let base = ptgi_tree_link_base(arrayLength(&ray_work));
    let slot = rtgi_emitter_triangle_hash(tri) & (PTGI_TREE_HASH-1u);
    var link = ptgi_tree_word(base+PTGI_TREE_LEAVES+slot);
    while link != 0u {
        let emitter = link-1u;
        if all(emitters.lights[emitter].triangle == tri) { return emitter; }
        link = ptgi_tree_word(base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+PTGI_TREE_CAP+emitter);
    }
    return INVALID_IDX;
}

fn ptgi_tree_pdf_subtree(emitter: u32, position: vec3<f32>, normal: vec3<f32>, start_level: u32, cut_level: u32) -> f32 {
    let leaf = ptgi_tree_get_leaf(emitters.lights[emitter].position_radius.xyz);
    var probability = 1.0;
    for (var level = cut_level; level < start_level; level++) {
        let index = leaf >> (level*3u);
        let weights = ptgi_tree_children(index>>3u,level,position,normal);
        probability *= weights[index&7u];
    }
#if PTGI_PRIMARY_SHARED
    return probability * ptgi_tree_fast_leaf_pdf(leaf, emitter);
#else
    let base = ptgi_tree_link_base(arrayLength(&ray_work));
    var sum = 0.0;
    var own = 0.0;
    let leaf_count = 1u << (3u*cut_level);
    let parent = leaf & ~(leaf_count-1u);
    for (var offset=0u; offset<leaf_count; offset++) {
        var link = ptgi_tree_word(base+parent+offset);
        while link != 0u {
            let index = link-1u;
            let weight = ptgi_tree_leaf_weight(emitters.lights[index],position,normal);
            sum += weight;
            if index == emitter { own = weight; }
            link = ptgi_tree_word(base+PTGI_TREE_LEAVES+PTGI_TREE_HASH+index);
        }
    }
    return probability*own/max(sum,1e-24);
#endif
}

fn ptgi_tree_pdf(emitter: u32, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    return ptgi_tree_pdf_subtree(emitter, position, normal, 4u, select(1u, 0u, CACHE_RAYS));
}

// Deterministic near-field integration uses a conservative, stackless
// traversal. Pruning only rejects nodes whose nearest centroid exceeds
// every member's near radius. A separate exact local term is essential:
// the stochastic tree cannot replace this high-frequency control variate.
// Receiver-local transfer is zero beyond one metre of the light's plane.
fn ptgi_near_plane_possible(node: PtgiLightNode, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let facing = u32(node.normal_sum.w);
    if ((facing & 64u) != 0u) { return true; }
    let min_delta = lo - node.hi_radius.xyz;
    let max_delta = hi - node.lo_power.xyz;
    for (var axis = 0u; axis < 3u; axis++) {
        let positive = (facing & (1u << (2u * axis))) != 0u;
        let negative = (facing & (1u << (2u * axis + 1u))) != 0u;
        if positive && max_delta[axis] >= -0.0001 && min_delta[axis] <= 1.0001 { return true; }
        if negative && min_delta[axis] <= 0.0001 && max_delta[axis] >= -1.0001 { return true; }
    }
    return false;
}

fn ptgi_tree_local_light(emitter: u32, position: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let light = emitters.lights[emitter];
    let delta = light.position_radius.xyz - position;
    let plane = dot(delta, light.normal_area.xyz);
    if plane >= 0.0 || plane < -1.0001 || dot(normal, delta) + light.position_radius.w <= 0.0 || !rtgi_near_emitter(light, position) {
        return vec3<f32>(0.0);
    }
    let tri = rtgi_emitter_triangle(light, position, true);
    let projected = rtgi_projected_solid_angle(tri, normal);
    let fraction = rtgi_local_fraction(tri, light, projected);
    if fraction <= 0.0 { return vec3<f32>(0.0); }
    return rtgi_local_unoccluded(light.radiance_weight.rgb, projected, 1.0, fraction * rtgi_local_visibility(tri, position, normal));
}

fn ptgi_tree_local_subtree(position: vec3<f32>, normal: vec3<f32>, start_level: u32, start_index: u32) -> vec3<f32> {
    var level = start_level;
    var index = start_index;
    var result = vec3<f32>(0.0);
    let base = ptgi_tree_link_base(arrayLength(&ray_work));
    loop {
        let node = ptgi_tree_node(ptgi_tree_level_base(level) + index);
        let closest = clamp(position, node.lo_power.xyz, node.hi_radius.xyz) - position;
        let eligible = ptgi_tree_reachable(node, position, normal) && dot(closest, closest) < 16.0 * node.hi_radius.w * node.hi_radius.w + 1e-4 && ptgi_near_plane_possible(node, position, position);
        if eligible {
            if level > 0u {
                level--;
                index *= 8u;
                continue;
            }
            var link = ptgi_tree_word(base + index);
            while link != 0u {
                let emitter = link - 1u;
                result += ptgi_tree_local_light(emitter, position, normal);
                link = ptgi_tree_word(base + PTGI_TREE_LEAVES + PTGI_TREE_HASH + emitter);
            }
        }
        while level < start_level && (index & 7u) == 7u {
            level++;
            index >>= 3u;
        }
        if level == start_level { break; }
        index++;
    }
    return result;
}

fn ptgi_tree_local(position: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    return ptgi_tree_local_subtree(position, normal, 4u, 0u);
}

fn ptgi_tree_select(position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    var choice = EmitterChoice(INVALID_IDX,0.0,INVALID_IDX,0.0,0.0,0.0,0.0,0.0,vec3<f32>(0.0));
    let root = ptgi_tree_node(ptgi_tree_level_base(4u));
    choice.total = select(1.0, max(ptgi_tree_importance(root,position,normal),1e-12), CACHE_RAYS);
    let first = ptgi_tree_draw(position,normal,hash(seed));
    choice.index = first.index;
    choice.weight = first.probability*choice.total;
    if !CACHE_RAYS {
        choice.local_unoccluded = ptgi_tree_local(position,normal);
        // Keep the existing two-sample threshold; tree importance gives the
        // equivalent proposal-scale estimate, independent of selected light.
        if choice.total>0.5 {
            let second = ptgi_tree_draw(position,normal,hash(seed ^ 0x9e3779b9u));
            choice.second_index = second.index;
            choice.second_weight = second.probability*choice.total;
        }
    }
    let hit = ptgi_tree_find_hit(traced.a);
    if hit != INVALID_IDX {
        let light = emitters.lights[hit];
        let facing = -dot(primary,light.normal_area.xyz);
        if facing>0.0 {
            let distance = bitcast<f32>(traced.b.w);
            var density = rtgi_triangle_pdf(distance*distance,facing,light.normal_area.w);
            if !CACHE_RAYS && rtgi_near_emitter(light,position) {
                let tri = rtgi_emitter_triangle(light,position,true);
                if tri.solid_angle>0.0 {
                    density = 1.0/tri.solid_angle;
                    choice.hit_local = rtgi_local_fraction(tri,light,rtgi_projected_solid_angle(tri,normal));
                }
            }
            choice.hit_density = ptgi_tree_pdf(hit,position,normal)*density*choice.total;
            choice.hit_support = 1.0;
        }
    }
    return choice;
}
