#include "gi/gi_common.wgsl"
#include "hashmap.wgsl"

const SURFACE_CACHE_PROBES: u32 = 12u;
const SURFACE_CACHE_LOCK: u32 = 0x80000000u;
const SURFACE_CACHE_FRAME_MASK: u32 = 0x7fffffffu;
const SURFACE_CACHE_UPDATE_SLICES: u32 = 4u;
const RTGI_INACTIVE: u32 = INVALID_IDX - 1u;
const RTGI_BACKFACE: u32 = INVALID_IDX - 2u;
const RTGI_WORLD_DEFERRED: u32 = INVALID_IDX - 3u;
const RTGI_WORLD_INTERVAL_SKIP: u32 = INVALID_IDX - 4u;
const RTGI_HIT_FLAG: u32 = 0x80000000u;
const RTGI_RAY_BIAS: f32 = 0.001;

struct SurfaceCacheParams {
    resolution: vec2<u32>,
    frame: u32,
    cell_count: u32,
    cell_size: f32,
    max_ray_length: f32,
    lifetime: u32,
    history_limit: f32,
    world_mode: u32,
    _pad0: u32,
    _pad1: u32,
    primary_sampling: u32,
};

struct RTGIBatch {
    start: u32,
    size: u32,
    cache_mode: u32,
    reflection_mode: u32,
};

// Scrambled quarter-rate sampling with first-bounce travel stored in sparse alpha.
const PTGI_HIT_DISTANCE = 4u;

// A quarter-rate PTGI lattice owns one rotating sample per 2x2 receiver block.
fn ptgi_sample_resolution(p: SurfaceCacheParams) -> vec2<u32> {
    return select(p.resolution, (p.resolution + 1u) / 2u, p.primary_sampling != 0u);
}

fn ptgi_sample_phase(tile: vec2<u32>, p: SurfaceCacheParams) -> u32 {
    let scramble = select(0u, hash(tile.x ^ hash(tile.y)), p.primary_sampling >= 2u);
    return (p.frame + scramble) & 3u;
}

fn ptgi_sample_pixel(index: u32, p: SurfaceCacheParams, b: RTGIBatch) -> vec2<i32> {
    let width = ptgi_sample_resolution(p).x;
    if p.primary_sampling == 0u || b.cache_mode != 0u {
        return vec2<i32>(i32(index % p.resolution.x), i32(index / p.resolution.x));
    }
    let tile = vec2<u32>(index % width, index / width);
    let phase = ptgi_sample_phase(tile, p);
    return vec2<i32>(min(tile * 2u + vec2<u32>(phase & 1u, phase >> 1u), p.resolution - 1u));
}

// The read and write views have identical layouts (64 bytes). Read passes are
// separate from feedback so no ray can observe a partly initialized payload.
struct SurfaceCacheCell {
    lease: u32,
    checksum: u32,
    packed_normal: u32,
    blocker: u32,
    position: vec3<f32>,
    filtered: u32,
    key: vec4<i32>,
    irradiance: vec3<f32>, // irradiance / pi
    sample_state: u32,
};

struct SurfaceCacheWritableCell {
    lease: atomic<u32>,
    checksum: atomic<u32>,
    packed_normal: u32,
    blocker: atomic<u32>,
    position: vec3<f32>,
    filtered: u32,
    key: vec4<i32>,
    irradiance: vec3<f32>,
    sample_state: u32,
};

// Cache setup: origin / lease, then packed normal and source cell level.
// Trace: entity + triangle vertices, then barycentrics / visible light / hit distance.
// Shade: packed hit normal + hit position, then radiance / lease + front-face flag.
// Nearby backfaces retain geometry for occlusion only, with zero radiance.
// A miss stores its direction in the first three words of b instead.
struct RTGIRayWork {
    a: vec4<u32>,
    b: vec4<u32>,
};

// Same 32-byte stride as RTGIRayWork. Scalar fields keep sorted queue writes
// independent of receiver writes, even when they belong to different workgroups.
struct RTGITraceWork {
    a: vec4<u32>,
    direction_or_level: u32,
    light_scale: u32,
    trace_index: u32,
    sequence: u32,
};

// Include half a binary16 spacing for motion.z and four binary32 epsilons for world coordinates.
fn rtgi_origin(position: vec3<f32>, normal: vec3<f32>, correction: f32) -> vec3<f32> {
    let bias = RTGI_RAY_BIAS + abs(correction) * (1.0 / 2048.0);
    let rounding_margin = dot(abs(position), abs(normal)) * (4.0 / 8388608.0);
    return position + normal * max(bias, rounding_margin);
}

fn surface_cache_is_live(lease: u32, params: SurfaceCacheParams) -> bool {
    return lease != 0u && ((params.frame - lease) & SURFACE_CACHE_FRAME_MASK) <= params.lifetime;
}

fn surface_cache_pack_normal(normal: vec3<f32>) -> u32 {
    return pack2x16unorm(encode_octahedral_normalized(normal));
}

fn surface_cache_normal(packed: u32) -> vec3<f32> {
    return decode_octahedral(unpack2x16unorm(packed));
}

fn surface_cache_normal_bin(normal: vec3<f32>) -> i32 {
    let an = abs(normal);
    if an.x >= an.y && an.x >= an.z {
        return select(0, 1, normal.x >= 0.0);
    }
    if an.y >= an.z {
        return select(2, 3, normal.y >= 0.0);
    }
    return select(4, 5, normal.z >= 0.0);
}

// The low three bits of key.w hold the signed normal axis. Cells remain
// world-anchored as the camera moves between overlapping distance shells.
const SURFACE_CACHE_MAX_LOD = 6u;

fn surface_cache_lod(radius: f32) -> f32 {
    let level = min(u32(floor(log2(max(1.0, radius / 3.0)))), SURFACE_CACHE_MAX_LOD);
    let boundary = 6.0 * f32(1u << level);
    return f32(level) + select(smoothstep(0.75 * boundary, boundary, radius), 0.0, level == SURFACE_CACHE_MAX_LOD);
}

fn surface_cache_receiver_lod(position: vec3<f32>, mode: u32) -> f32 {
    if mode == 0u {return 1.0;}
    let delta = abs(position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
    let lod = surface_cache_lod(max(delta.x,max(delta.y,delta.z)));
    return min(f32(SURFACE_CACHE_MAX_LOD),select(lod,max(1.0,lod),mode == 1u) + f32(max(mode,2u) - 2u));
}

fn surface_cache_width(base: f32, level: u32) -> f32 {
    return base * f32(1u << level);
}

fn surface_cache_key(position: vec3<f32>, packed_normal: u32, cell_size: f32, level: u32) -> vec4<i32> {
    let normal = surface_cache_normal(packed_normal);
    let grid_position = vec3<i32>(floor(position / cell_size + normal * 0.005));
    return vec4<i32>(grid_position, surface_cache_normal_bin(normal) | i32(level << 3u));
}

// Both planes must agree before a hit can borrow or renew a cache entry.
fn surface_cache_matches(delta: vec3<f32>, packed_normal: u32, cell_packed_normal: u32, cell_size: f32) -> bool {
    let normal = surface_cache_normal(packed_normal);
    let cell_normal = surface_cache_normal(cell_packed_normal);
    let gap = max(abs(dot(normal, delta)), abs(dot(cell_normal, delta)));
    return dot(normal, cell_normal) >= 0.95 && gap <= min(cell_size * 0.01, 0.0075);
}

// A short ray cannot justify borrowing irradiance across an entire cell.
fn surface_cache_support(delta: vec3<f32>, distance: f32, width: f32) -> f32 {
    if distance >= width {
        return 1.0;
    }
    let extent = abs(delta);
    let span = max(max(extent.x, extent.y), extent.z);
    let reach = max(distance, RTGI_RAY_BIAS);
    let local = 1.0 - smoothstep(reach, reach + 0.5 * width, span);
    return mix(local, 1.0, smoothstep(width * 0.5, width, distance));
}

// Store the displayed estimate as RGBE in the spare word following position.
// The running mean stays full precision so the filter never quantizes its input.
fn surface_cache_encode(rgb: vec3<f32>) -> u32 {
    let peak = max(max(rgb.r, rgb.g), max(rgb.b, 1e-8));
    let exponent = (bitcast<u32>(peak) >> 23u) + 1u;
    let scale = bitcast<f32>(exponent << 23u);
    return pack4x8unorm(vec4<f32>(rgb / scale, 0.0)) | (exponent << 24u);
}

fn surface_cache_decode(packed: u32) -> vec3<f32> {
    return unpack4x8unorm(packed).xyz * bitcast<f32>((packed >> 1u) & 0x7f800000u);
}

// Deterministic unoccluded direct light and signed residual use the same
// sampling density. Keep the residual signed until final light combination.
fn rtgi_local_unoccluded(proxy: vec3<f32>, projected: f32, support: f32, fraction: f32) -> vec3<f32> {
    return proxy * (projected / PI) * support * fraction;
}
fn rtgi_local_blocked(proxy: vec3<f32>, weight: f32, fraction: f32) -> vec3<f32> {
    return proxy * (weight * fraction);
}
fn rtgi_local_visible_residual(weighted: vec3<f32>, proxy: vec3<f32>, weight: f32, fraction: f32) -> vec3<f32> {
    return (weighted - proxy * weight) * fraction;
}

fn src_encode_signed_radiance(rgb: vec3<f32>) -> u32 {
    let v = abs(rgb);
    let peak = max(max(v.x, v.y), max(v.z, 1e-8));
    let exponent = (bitcast<u32>(peak) >> 23u) + 1u;
    let scale = bitcast<f32>(exponent << 23u);
    let q = round(clamp(v / scale, vec3<f32>(0.0), vec3<f32>(1.0)) * 127.0);
    let r = u32(q.x) | select(0u, 128u, rgb.x < 0.0);
    let g = u32(q.y) | select(0u, 128u, rgb.y < 0.0);
    let b = u32(q.z) | select(0u, 128u, rgb.z < 0.0);
    return r | (g << 8u) | (b << 16u) | (exponent << 24u);
}

fn src_decode_signed_channel(q: u32) -> f32 {
    return f32(q & 127u) * select(1.0, -1.0, (q & 128u) != 0u);
}

fn src_decode_signed_radiance(packed: u32) -> vec3<f32> {
    let scale = bitcast<f32>((packed >> 1u) & 0x7f800000u) / 127.0;
    return vec3<f32>(src_decode_signed_channel(packed), src_decode_signed_channel(packed >> 8u), src_decode_signed_channel(packed >> 16u)) * scale;
}

// Keep actual visit ordinal separate from effective irradiance history.
// The 64-byte cell retains its RGBE endpoint and stores count (5 bits),
// actual visit ordinal (19 bits), and last update frame (8 bits).
fn surface_cache_count(state: u32) -> u32 { return state & 31u; }
fn surface_cache_visit(state: u32) -> u32 { return (state >> 5u) & 0x7ffffu; }
fn surface_cache_state(count: u32, visit: u32, frame: u32) -> u32 {
    return min(count, 31u) | ((visit & 0x7ffffu) << 5u) | ((frame & 255u) << 24u);
}

// The interpolation follows actual completed observations, not a nominal
// round-robin phase. A preempted or cold update cannot restart a fade.
fn surface_cache_resolve(filtered: u32, irradiance: vec3<f32>, state: u32, frame: u32) -> vec3<f32> {
    let count = surface_cache_count(state);
    if count == 0u { return vec3<f32>(0.0); }
    if count == 1u { return irradiance; }
    let elapsed = min((frame - (state >> 24u)) & 255u, SURFACE_CACHE_UPDATE_SLICES);
    let visits = clamp(f32(count) * 0.25, 1.0, 4.0);
    let response = f32(elapsed) / (f32(SURFACE_CACHE_UPDATE_SLICES) * visits);
    return mix(surface_cache_decode(filtered), irradiance, response);
}

fn surface_cache_accumulate(previous: vec3<f32>, count: u32, incoming: vec3<f32>, history_limit: f32) -> vec4<f32> {
    let weight = min(f32(count) + 1.0, history_limit);
    return vec4<f32>(mix(previous, incoming, 1.0 / weight), weight);
}

fn surface_cache_can_seed(state: u32) -> bool {
    let count = surface_cache_count(state);
    return count <= 4u && count == surface_cache_visit(state);
}

fn surface_cache_seed_estimate(previous: vec3<f32>, count: u32, prior: vec3<f32>) -> vec4<f32> {
    let weight = 4.0 + f32(count);
    return vec4<f32>(mix(prior, previous, f32(count) / weight), weight);
}

// Pack a transverse plane facing the anchor into the former padding word.
// Keep the closest observation for up to 16 slice visits without renewal.
fn surface_cache_blocker(previous: u32, delta: vec3<f32>, packed_normal: u32, source_normal: u32, width: f32, has_hit: bool) -> u32 {
    let aged = select(0u, previous - 0x01000000u, previous >= 0x02000000u);
    if !has_hit || dot(delta, delta) > width * width {
        return aged;
    }
    let normal = surface_cache_normal(packed_normal);
    let gap = dot(delta, normal) / width;
    let old_gap = unpack4x8unorm(aged).z;
    if gap < 0.0 || gap > 0.95 || (aged != 0u && gap > old_gap + 0.005) {
        return aged;
    }
    if abs(dot(normal, surface_cache_normal(source_normal))) >= 0.95 {
        return aged;
    }
    return pack4x8unorm(vec4<f32>(unpack2x16unorm(packed_normal), gap, 16.0 / 255.0));
}

// Separate coplanar points across a wall and distinguish tight contacts from open floor.
fn surface_cache_blocked(delta: vec3<f32>, blocker: u32, width: f32) -> bool {
    if blocker == 0u {
        return false;
    }
    let plane = unpack4x8unorm(blocker);
    let anchor_gap = plane.z * width;
    let query_gap = anchor_gap - dot(delta, decode_octahedral(plane.xy));
    let split_contact = min(anchor_gap, query_gap) < 0.15 * width && max(anchor_gap, query_gap) > 0.4 * width;
    return query_gap < 0.0 || split_contact;
}

fn surface_cache_hash(key: vec4<i32>) -> HashMapKey {
    let words = bitcast<vec4<u32>>(key);
    var location = hashmap_pcg(words.w);
    var checksum = hashmap_xxhash32(words.w);
    for (var axis = 0u; axis < 3u; axis++) {
        location = hashmap_pcg_combine(words[axis], location);
        checksum = hashmap_xxhash32_combine(words[axis], checksum);
    }
    return HashMapKey(location, hashmap_sanitize_checksum(checksum));
}

fn surface_cache_probe(hash_value: u32, probe: u32, cell_count: u32) -> u32 {
    return (hash_value + ((probe * (probe + 1u)) >> 1u)) % cell_count;
}

// Return the disjoint queue class or the inactive sentinel.
fn surface_cache_queue_class(index: u32, lease: u32, state: u32, params: SurfaceCacheParams) -> u32 {
    if !surface_cache_is_live(lease & SURFACE_CACHE_FRAME_MASK, params) { return 2u; }
    let count = surface_cache_count(state);
    let overdue = ((params.frame - (state >> 24u)) & 255u) > 2u * SURFACE_CACHE_UPDATE_SLICES;
    if count == 0u || (surface_cache_visit(state) == 0u && count < 16u) || overdue { return 0u; }
    return select(2u, 1u, index % SURFACE_CACHE_UPDATE_SLICES == params.frame % SURFACE_CACHE_UPDATE_SLICES);
}

// The cold prefix preempts, but never increases, the existing slice budget.
fn surface_cache_queue_offset(local_index: u32, cold_count: u32, mature_count: u32, cell_count: u32) -> u32 {
    if local_index < cold_count {
        return 2u + local_index;
    }
    let mature_index = local_index - cold_count;
    if mature_index < mature_count {
        return 2u + cell_count + mature_index;
    }
    return INVALID_IDX;
}

// Visit each sixteenth of the light CDF once per history window. Scramble
// independently of the hemisphere direction so one light does not favor one hemisphere sector.
fn surface_cache_light_bits(index: u32, visit: u32) -> u32 {
    let scramble = hash(index ^ ((visit >> 4u) * 0x9e3779b9u) ^ 0x2c1b3c6du);
    // A third digital dimension keeps light quartiles stratified against both direction axes.
    let z = ((visit & 1u) * 8u) ^ ((visit & 2u) * 2u) ^ select(0u, 14u, (visit & 4u) != 0u) ^ select(0u, 9u, (visit & 8u) != 0u);
    return (z << 28u) ^ scramble;
}

// Four Sobol direction numbers per dimension. Each aligned window covers
// all 4x4 strata; independent digital shifts refresh the subcell jitter.
fn surface_cache_direction_bits(seed: u32, visit: u32) -> vec2<u32> {
    let window_seed = seed ^ ((visit >> 4u) * 0x9e3779b9u);
    let y = ((visit & 1u) * 8u) ^ ((visit & 2u) * 6u) ^ select(0u, 10u, (visit & 4u) != 0u) ^ select(0u, 15u, (visit & 8u) != 0u);
    let first = reverseBits(visit) ^ hash(window_seed ^ 0x8da6b343u);
    let second = (y << 28u) ^ hash(window_seed ^ 0xd8163841u);
    return vec2<u32>(first, second);
}

// Stable binary-index Sobol net: the Pascal XOR transform generates the
// second dimension. Every 16 visits covers the 4x4 coarse strata.
fn surface_cache_progressive_direction_bits(seed: u32, visit: u32) -> vec2<u32> {
    var y = visit;
    y = y ^ ((y >> 1u) & 0x55555555u);
    y = y ^ ((y >> 2u) & 0x33333333u);
    y = y ^ ((y >> 4u) & 0x0f0f0f0fu);
    y = y ^ ((y >> 8u) & 0x00ff00ffu);
    y = y ^ ((y >> 16u) & 0x0000ffffu);
    return vec2<u32>(reverseBits(visit) ^ hash(seed ^ 0x8da6b343u), reverseBits(y) ^ hash(seed ^ 0xd8163841u));
}

// The four world-owned tangential parity classes occupy complementary 8x8
// sub-strata across 16 actual visits. Different planes and LODs stay independent.
fn surface_cache_interleaved_direction_bits(key: vec4<i32>, visit: u32) -> vec2<u32> {
    let axis = (u32(key.w) & 7u) >> 1u;
    let seed = hash(bitcast<u32>(key[axis]) ^ hash(u32(key.w) ^ 0x91e10da5u));
    let u = (axis + 1u) % 3u;
    let v = (axis + 2u) % 3u;
    let parity = vec2<u32>((bitcast<u32>(key[u]) & 1u) << 29u, (bitcast<u32>(key[v]) & 1u) << 29u);
    return surface_cache_progressive_direction_bits(seed, visit) ^ parity;
}
