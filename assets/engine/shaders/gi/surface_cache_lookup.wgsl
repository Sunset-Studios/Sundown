// One exact descriptor, with geometric rejection rather than spatial weighting.
fn surface_cache_lookup(position: vec3<f32>, packed_normal: u32) -> vec3<f32> {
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
        let estimate = cells[index].irradiance;
        return estimate.xyz * min(estimate.w * 0.25, 1.0);
    }
    return vec3<f32>(0.0);
}
