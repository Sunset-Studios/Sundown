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

        let normal = surface_cache_normal(packed_normal);
        let cell_normal = surface_cache_normal(cells[index].packed_normal);
        let delta = cells[index].position - position;
        let plane_gap = abs(dot(cell_normal, delta));
        if dot(normal, cell_normal) < 0.5 || plane_gap > params.cell_size * 0.45 {
            return vec3<f32>(0.0);
        }
        return cells[index].irradiance.xyz;
    }
    return vec3<f32>(0.0);
}
