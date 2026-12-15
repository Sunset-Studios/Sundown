#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> cells: array<SurfaceCacheWritableCell>;
@group(1) @binding(3) var<storage, read> ray_work: array<RTGIRayWork>;

fn surface_cache_allocate(position: vec3<f32>, packed_normal: u32, lease: u32) {
    let key = surface_cache_key(position, packed_normal, params.cell_size);
    let key_hash = surface_cache_hash(key);
    var free_index = INVALID_IDX;
    var free_lease = 0u;
    for (var probe = 0u; probe < SURFACE_CACHE_PROBES; probe++) {
        let index = surface_cache_probe(key_hash.hash_value, probe, params.cell_count);
        let observed = atomicLoad(&cells[index].lease);
        // A concurrent claim owns this probe. Drop this request, rather than
        // spinning or inserting a duplicate while the owner publishes its key.
        let locked = (observed & SURFACE_CACHE_LOCK) != 0u;
        if locked {
            return;
        }
        let live = surface_cache_is_live(observed, params);
        let checksum = atomicLoad(&cells[index].checksum);
        if live && checksum == key_hash.checksum && all(cells[index].key == key) {
            let delta = cells[index].position - position;
            if !surface_cache_matches(delta, packed_normal, cells[index].packed_normal, params.cell_size) {
                continue;
            }
            if surface_cache_blocked(delta, atomicLoad(&cells[index].blocker), params.cell_size) {
                continue;
            }
            // Refresh only the stamp. Geometry and history are immutable during
            // refresh, including when this batch writes the cell's new sample.
            let observed_age = (params.frame - observed) & SURFACE_CACHE_FRAME_MASK;
            let requested_age = (params.frame - lease) & SURFACE_CACHE_FRAME_MASK;
            if requested_age < observed_age {
                _ = atomicCompareExchangeWeak(&cells[index].lease, observed, lease);
            }
            return;
        }
        if !live && free_index == INVALID_IDX {
            free_index = index;
            free_lease = observed;
        }
        if observed == 0u {
            break;
        }
    }

    if free_index == INVALID_IDX {
        return;
    }
    let claim = atomicCompareExchangeWeak(&cells[free_index].lease, free_lease, lease | SURFACE_CACHE_LOCK);
    if !claim.exchanged {
        return;
    }
    cells[free_index].position = position;
    cells[free_index].filtered = 0u;
    cells[free_index].packed_normal = packed_normal;
    atomicStore(&cells[free_index].blocker, 0u);
    cells[free_index].key = key;
    cells[free_index].irradiance = vec4<f32>(0.0);
    atomicStore(&cells[free_index].checksum, key_hash.checksum);
}

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_index = gid.x;
    if local_index >= batch.size {
        return;
    }
    let work = ray_work[local_index];
    let lease = work.b.w & SURFACE_CACHE_FRAME_MASK;
    if lease == 0u {
        return;
    }

    let has_hit = (work.b.w & RTGI_HIT_FLAG) != 0u;
    if batch.cache_mode != 0u {
        // Only this lane writes this source's history. The allocator can only
        // replace expired cells, and the trace pass only queued live sources.
        let source_index = surface_cache_update_index(local_index, params);
        let old_blocker = atomicLoad(&cells[source_index].blocker);
        let has_geometry = has_hit || any(work.a != vec4<u32>(0u));
        if has_geometry || old_blocker != 0u {
            let delta = cells[source_index].position - bitcast<vec3<f32>>(work.a.yzw);
            let blocker = surface_cache_blocker(old_blocker, delta, work.a.x, cells[source_index].packed_normal, params.cell_size, has_geometry);
            if blocker != old_blocker {
                atomicStore(&cells[source_index].blocker, blocker);
            }
        }
        let previous = cells[source_index].irradiance;
        let count = min(previous.w + 1.0, params.history_limit);
        let sample = safe_clamp_vec3_max(bitcast<vec3<f32>>(work.b.xyz), 64.0);
        let mean = mix(previous.xyz, sample, 1.0 / count);
        let endpoint = surface_cache_resolve(cells[source_index].filtered, previous, SURFACE_CACHE_UPDATE_SLICES);
        cells[source_index].filtered = surface_cache_encode(endpoint);
        cells[source_index].irradiance = vec4<f32>(mean, count);
    }

    if has_hit {
        // Secondary rays inherit the last primary observation instead of
        // refreshing one another forever after the camera leaves.
        surface_cache_allocate(bitcast<vec3<f32>>(work.a.yzw), work.a.x, lease);
    }
}
