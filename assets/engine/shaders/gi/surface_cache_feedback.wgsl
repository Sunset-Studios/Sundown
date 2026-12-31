#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

#if RTGI_WORLD_PACKET
const WORLD_PACKET = true;
#else
const WORLD_PACKET = false;
#endif
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> cells: array<SurfaceCacheWritableCell>;
@group(1) @binding(3) var<storage, read> ray_work: array<RTGIRayWork>;
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
@group(1) @binding(5) var normal_texture: texture_2d<f32>;
@group(1) @binding(6) var motion_texture: texture_2d<f32>;
#if PTGI_MODE
@group(1) @binding(7) var<storage, read> update_queue: array<u32>;
@group(1) @binding(8) var<storage, read_write> cache_guides: array<vec4<f32>>;
#else
@group(1) @binding(7) var<storage, read_write> receiver_samples: array<u32>;
@group(1) @binding(8) var<storage, read> update_queue: array<u32>;
#endif

fn surface_cache_allocate_level(position: vec3<f32>, packed_normal: u32, lease: u32, level: u32) {
    let width = surface_cache_width(params.cell_size, level);
    let key = surface_cache_key(position, packed_normal, width, level);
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
            if !surface_cache_matches(delta, packed_normal, cells[index].packed_normal, width) {
                continue;
            }
            if surface_cache_blocked(delta, atomicLoad(&cells[index].blocker), width) {
                continue;
            }
            // Refresh only the stamp. Geometry and history are immutable during
            // refresh, including when this batch writes the cell's new sample.
            var current = observed;
            let requested_age = (params.frame - lease) & SURFACE_CACHE_FRAME_MASK;
            for (var attempt = 0u; attempt < 4u; attempt++) {
                if requested_age >= ((params.frame - current) & SURFACE_CACHE_FRAME_MASK) { break; }
                let refresh = atomicCompareExchangeWeak(&cells[index].lease, current, lease);
                if refresh.exchanged { break; }
                current = refresh.old_value;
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
    var claimed = false;
    for (var attempt = 0u; attempt < 4u; attempt++) {
        let claim = atomicCompareExchangeWeak(&cells[free_index].lease, free_lease, lease | SURFACE_CACHE_LOCK);
        if claim.exchanged {
            claimed = true;
            break;
        }
        if claim.old_value != free_lease { return; }
    }
    if !claimed { return; }
    cells[free_index].position = position;
    cells[free_index].filtered = 0u;
    cells[free_index].sample_state = 0u;
    cells[free_index].packed_normal = packed_normal;
    atomicStore(&cells[free_index].blocker, 0u);
    cells[free_index].key = key;
    cells[free_index].irradiance = vec3<f32>(0.0);
#if PTGI_MODE
    cache_guides[free_index] = vec4<f32>(0.0);
#endif
    atomicStore(&cells[free_index].checksum, key_hash.checksum);
}

fn surface_cache_allocate(position: vec3<f32>, packed_normal: u32, lease: u32) {
    let lod = surface_cache_receiver_lod(position,params.world_mode);
    surface_cache_allocate_level(position, packed_normal, lease, u32(lod));
    if fract(lod) > 0.0 {
        surface_cache_allocate_level(position, packed_normal, lease, u32(lod) + 1u);
    }
}

// A visible surface facing open sky may never be hit by a secondary ray.
// Visit one pixel per 2x2 tile each frame, cycling all phases in four frames.
fn surface_cache_observe_receiver(index: u32) {
    let size = params.resolution;
    let pixel = src_ray_pixel(index, size.x);
    let phase = u32(frame_info.frame_index) & 3u;
    if any(vec2<u32>(pixel) >= size) || (u32(pixel.x) & 1u) + (u32(pixel.y) & 1u) * 2u != phase {
        return;
    }
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal.w <= 0.0 || dot(normal.xyz, normal.xyz) <= 1e-8 {
        return;
    }
    let correction = textureLoad(motion_texture, pixel, 0).z;
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, correction, u32(frame_info.view_index));
    let receiver = src_receiver(pixel, size, safe_normalize(normal.xyz), depth, position, depth_texture, motion_texture);
    let stable = src_probe_position(pixel, size, position, receiver);
    surface_cache_allocate(stable, surface_cache_pack_normal(receiver.normal), params.frame);
}

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_world_mode = params.world_mode;
    if gid.x >= batch.size {return;}
    var local_index = gid.x;
    if WORLD_PACKET {local_index = ray_work[2u * batch.size + gid.x].b.z;}
    if local_index >= batch.size {
        return;
    }
    if batch.cache_mode == 0u {
        var pixel = src_ray_pixel(batch.start + local_index, params.resolution.x);
        if params.primary_sampling != 0u {
            let tile = src_ray_pixel(batch.start + local_index, ptgi_sample_resolution(params).x);
            let phase = u32(frame_info.frame_index) & 3u;
            pixel = tile * 2 + vec2<i32>(i32(phase & 1u), i32(phase >> 1u));
        }
        if all(vec2<u32>(pixel) < params.resolution) {
            surface_cache_observe_receiver(u32(pixel.y) * params.resolution.x + u32(pixel.x));
        }
#if PTGI_MODE
#else
        receiver_samples[params.resolution.x * params.resolution.y + batch.start + local_index] = src_encode_signed_radiance(bitcast<vec3<f32>>(ray_work[batch.size + local_index].a.xyz));
#endif
    }
    let work = ray_work[local_index];
    let lease = work.b.w & SURFACE_CACHE_FRAME_MASK;
    if lease == 0u {
        return;
    }

    let has_hit = (work.b.w & RTGI_HIT_FLAG) != 0u;
    if batch.cache_mode == 1u {
        // Only this lane writes this source's history. The allocator can only
        // replace expired cells, and the trace pass only queued live sources.
        let offset = surface_cache_queue_offset(local_index, update_queue[0], update_queue[1], params.cell_count);
        let source_index = update_queue[offset];
        let old_blocker = atomicLoad(&cells[source_index].blocker);
        let has_geometry = has_hit || any(work.a != vec4<u32>(0u));
        if has_geometry || old_blocker != 0u {
            let delta = cells[source_index].position - bitcast<vec3<f32>>(work.a.yzw);
            let width = surface_cache_width(params.cell_size, u32(cells[source_index].key.w) >> 3u);
            let blocker = surface_cache_blocker(old_blocker, delta, work.a.x, cells[source_index].packed_normal, width, has_geometry);
            if blocker != old_blocker {
                atomicStore(&cells[source_index].blocker, blocker);
            }
        }
        let previous = cells[source_index].irradiance;
        let state = cells[source_index].sample_state;
#if PTGI_MODE
        let training = ray_work[2u * batch.size + local_index].a;
        let sector = min(training.x, 3u);
        let luminance = bitcast<f32>(training.y);
        var observation = vec4<f32>(0.0);
        observation[sector] = 4.0 * luminance;
        let visits = min(f32(surface_cache_visit(state) + 1u), 16.0);
        cache_guides[source_index] = mix(cache_guides[source_index], observation, 1.0 / visits);
#endif
        let sample = safe_clamp_vec3_max(bitcast<vec3<f32>>(work.b.xyz), 64.0);
        let next = surface_cache_accumulate(previous, surface_cache_count(state), sample, params.history_limit);
        let endpoint = select(surface_cache_resolve(cells[source_index].filtered, previous, state, params.frame), next.rgb, surface_cache_count(state) == 0u);
        cells[source_index].filtered = surface_cache_encode(endpoint);
        cells[source_index].irradiance = next.rgb;
        cells[source_index].sample_state = surface_cache_state(u32(next.w), surface_cache_visit(state) + 1u, params.frame);
    }

    if has_hit {
        // Secondary rays inherit the last primary observation instead of
        // refreshing one another forever after the camera leaves.
        surface_cache_allocate(bitcast<vec3<f32>>(work.a.yzw), work.a.x, lease);
    }
}
