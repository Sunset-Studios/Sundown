// Signed confidence distinguishes unrefreshed entries from an absent cell.
fn surface_cache_lookup_level(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32, level: u32) -> vec4<f32> {
    let width = surface_cache_width(params.cell_size, level);
    let key = surface_cache_key(position, packed_normal, width, level);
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
        let refreshed = (cells[index].lease & SURFACE_CACHE_FRAME_MASK) == params.frame;
        let elapsed = surface_cache_elapsed(sample_frame, index);
        let radiance = surface_cache_resolve(cells[index].filtered, cells[index].irradiance, elapsed);
        let confidence = min(cells[index].irradiance.w * 0.125, 1.0);
        return vec4<f32>(radiance * support, select(-confidence, confidence, refreshed));
    }
    return vec4<f32>(0.0);
}

// Skip pixel feedback only when both contributing cells were refreshed.
fn surface_cache_lookup(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32) -> vec4<f32> {
    let lod = surface_cache_receiver_lod(position);
    let lo = surface_cache_lookup_level(position, packed_normal, hit_distance, sample_frame, u32(lod));
    let blend = fract(lod);
    if blend == 0.0 {
        return lo;
    }
    let hi = surface_cache_lookup_level(position, packed_normal, hit_distance, sample_frame, u32(lod) + 1u);
    let weights = vec2<f32>(1.0 - blend, blend) * abs(vec2<f32>(lo.w, hi.w));
    let value = (lo.rgb * weights.x + hi.rgb * weights.y) / max(weights.x + weights.y, 1e-8);
    let confidence = weights.x + weights.y;
    return vec4<f32>(value, select(-confidence, confidence, min(lo.w, hi.w) > 0.0));
}
