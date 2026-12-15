// W marks entries already refreshed by a previous pixel batch this frame.
// These hits need no second hash walk or lease atomics during pixel feedback.
fn surface_cache_lookup(position: vec3<f32>, packed_normal: u32, hit_distance: f32, sample_frame: u32) -> vec4<f32> {
    let key = surface_cache_key(position, packed_normal, params.cell_size);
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
        if !surface_cache_matches(delta, packed_normal, cells[index].packed_normal, params.cell_size) {
            continue;
        }
        if surface_cache_blocked(delta, cells[index].blocker, params.cell_size) {
            continue;
        }
        let support = surface_cache_support(delta, hit_distance, params.cell_size);
        let refreshed = (cells[index].lease & SURFACE_CACHE_FRAME_MASK) == params.frame;
        let elapsed = surface_cache_elapsed(sample_frame, index);
        let radiance = surface_cache_resolve(cells[index].filtered, cells[index].irradiance, elapsed);
        return vec4<f32>(radiance * support, f32(refreshed));
    }
    return vec4<f32>(0.0);
}
