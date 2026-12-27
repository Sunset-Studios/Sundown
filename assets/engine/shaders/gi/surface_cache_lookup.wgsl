// Signed confidence distinguishes unrefreshed entries from an absent cell.
fn surface_cache_lookup_cell(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32, width: f32, key: vec4<i32>) -> vec4<f32> {
    let key_hash = surface_cache_hash(key);
    for (var probe = 0u; probe < SURFACE_CACHE_PROBES; probe++) {
        let index = surface_cache_probe(key_hash.hash_value, probe, params.cell_count);
        let checksum = cells[index].checksum;
        if checksum == 0u {
            break;
        }
        if checksum != key_hash.checksum || !surface_cache_is_live(cells[index].lease, params) {
            continue;
        }
        if any(cells[index].key != key) {
            continue;
        }

        let delta = cells[index].position - position;
        if !surface_cache_matches(delta, packed_normal, cells[index].packed_normal, width) {
            continue;
        }
        if surface_cache_blocked(delta, cells[index].blocker, width) {
            continue;
        }
        let support = surface_cache_support(delta, hit_distance, width);
        if support <= 0.0 {
            continue;
        }
        let refreshed = (cells[index].lease & SURFACE_CACHE_FRAME_MASK) == params.frame;
        let elapsed = surface_cache_elapsed(sample_frame, index);
        let radiance = surface_cache_resolve(cells[index].filtered, cells[index].irradiance, elapsed);
        let confidence = min(cells[index].irradiance.w * 0.125, 1.0) * support;
        // Normalizing a lone tap cancels its weight, so gate energy separately.
        return vec4<f32>(radiance * support, select(-confidence, confidence, refreshed));
    }
    return vec4<f32>(0.0);
}

// Bilinear footprint on the dominant projection. Only the key moves; plane,
// blocker and short-ray tests always use the actual reflection hit.
fn surface_cache_lookup_level(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32, level: u32, filtered: bool) -> vec4<f32> {
    let width = surface_cache_width(params.cell_size, level);
    let key = surface_cache_key(position, packed_normal, width, level);
    if !filtered {
        return surface_cache_lookup_cell(position, packed_normal, hit_distance, sample_frame, width, key);
    }

    let n = surface_cache_normal(packed_normal);
    let axis = (u32(key.w) & 7u) >> 1u;
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let grid = position / width + n * 0.005;
    let f = fract(vec2<f32>(grid[u], grid[v]) - 0.5);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<u32>(i & 1u, i >> 1u);
        let weight = select(1.0 - f, f, corner != vec2<u32>(0u));
        let offset = vec2<f32>(corner) - f;
        var neighbor = grid;
        neighbor[u]     += offset.x;
        neighbor[v]     += offset.y;
        neighbor[axis]     -= (offset.x * n[u] + offset.y * n[v]) / n[axis];
        let tap_key = vec4<i32>(vec3<i32>(floor(neighbor)), key.w);
        let tap = surface_cache_lookup_cell(position, packed_normal, hit_distance, sample_frame, width, tap_key);
        sum     += vec4<f32>(tap.rgb, 1.0) * (weight.x * weight.y * abs(tap.w));
    }
    return vec4<f32>(sum.rgb / max(sum.w, 1e-8), sum.w);
}

// Skip pixel feedback only when both contributing cells were refreshed.
fn surface_cache_sample(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32, filtered: bool) -> vec4<f32> {
    let lod = surface_cache_receiver_lod(position);
    let lo = surface_cache_lookup_level(position, packed_normal, hit_distance, sample_frame, u32(lod), filtered);
    let blend = fract(lod);
    if blend == 0.0 {
        return lo;
    }
    let hi = surface_cache_lookup_level(position, packed_normal, hit_distance, sample_frame, u32(lod) + 1u, filtered);
    let weights = vec2<f32>(1.0 - blend, blend) * abs(vec2<f32>(lo.w, hi.w));
    let value = (lo.rgb * weights.x + hi.rgb * weights.y) / max(weights.x + weights.y, 1e-8);
    let confidence = weights.x + weights.y;
    return vec4<f32>(value, select(-confidence, confidence, min(lo.w, hi.w) > 0.0));
}

fn surface_cache_lookup(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32) -> vec4<f32> {
    return surface_cache_sample(position, packed_normal, hit_distance, sample_frame, false);
}
