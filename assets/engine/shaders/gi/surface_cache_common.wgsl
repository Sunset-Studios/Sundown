#include "gi/gi_common.wgsl"
#include "hashmap.wgsl"

const SURFACE_CACHE_PROBES: u32 = 4u;
const SURFACE_CACHE_LOCK: u32 = 0x80000000u;
const SURFACE_CACHE_FRAME_MASK: u32 = 0x7fffffffu;
const SURFACE_CACHE_UPDATE_SLICES: u32 = 4u;
const RTGI_INACTIVE: u32 = INVALID_IDX - 1u;
const RTGI_BACKFACE: u32 = INVALID_IDX - 2u;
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
};

struct RTGIBatch {
    start: u32,
    size: u32,
    cache_mode: u32,
    padding: u32,
};

// The read and write views have identical layouts (64 bytes). Read passes are
// separate from feedback so no ray can observe a partly initialized payload.
struct SurfaceCacheCell {
    lease: u32,
    checksum: u32,
    packed_normal: u32,
    position: vec3<f32>,
    key: vec4<i32>,
    irradiance: vec4<f32>, // RGB = irradiance / pi, w = temporal sample count
};

struct SurfaceCacheWritableCell {
    lease: atomic<u32>,
    checksum: atomic<u32>,
    packed_normal: u32,
    position: vec3<f32>,
    key: vec4<i32>,
    irradiance: vec4<f32>,
};

// Cache setup: origin / lease, then packed normal.
// Trace: entity + triangle vertices, then barycentrics / visible light / lease.
// Shade: packed hit normal + hit position, then radiance / lease + hit flag.
// A miss stores its direction in the first three words of b instead.
struct RTGIRayWork {
    a: vec4<u32>,
    b: vec4<u32>,
};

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

fn surface_cache_key(position: vec3<f32>, packed_normal: u32, cell_size: f32) -> vec4<i32> {
    let normal = surface_cache_normal(packed_normal);
    let grid_position = vec3<i32>(floor(position / cell_size + normal * 0.005));
    return vec4<i32>(grid_position, surface_cache_normal_bin(normal));
}

// Both planes must agree before a hit can borrow or renew a cache entry.
fn surface_cache_matches(delta: vec3<f32>, packed_normal: u32, cell_packed_normal: u32, cell_size: f32) -> bool {
    let normal = surface_cache_normal(packed_normal);
    let cell_normal = surface_cache_normal(cell_packed_normal);
    let gap = max(abs(dot(normal, delta)), abs(dot(cell_normal, delta)));
    let radius = 0.8 * cell_size;
    return dot(normal, cell_normal) >= 0.95 && gap <= cell_size * 0.02 && dot(delta, delta) <= radius * radius;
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
    return (hash_value + probe) % cell_count;
}

fn surface_cache_update_index(local_index: u32, params: SurfaceCacheParams) -> u32 {
    return (local_index * SURFACE_CACHE_UPDATE_SLICES) + (params.frame % SURFACE_CACHE_UPDATE_SLICES);
}
