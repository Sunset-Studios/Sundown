#include "gi/ptgi_guiding.wgsl"

// Permute both axes inside a padded 16x16 tile. The four reciprocal
// receivers remain in the same 8x8 workgroup even at an eight-pixel spacing.
fn ptgi_spatial_dispatch_pixel(gid: vec2<u32>, frame: u32) -> vec2<u32> {
    let shift = 2u + ((frame >> 1u) & 1u);
    let exchanged = ((gid >> vec2<u32>(2u)) ^ (gid >> vec2<u32>(shift))) & vec2<u32>(1u);
    return gid ^ ((exchanged << vec2<u32>(2u)) | (exchanged << vec2<u32>(shift)));
}

fn ptgi_spatial_pair_valid(a: vec4<u32>, b: vec4<u32>) -> bool {
    let na = surface_cache_normal(a.w);
    let nb = surface_cache_normal(b.w);
    let delta = bitcast<vec3<f32>>(a.xyz) - bitcast<vec3<f32>>(b.xyz);
    let span = length(delta);
    let gap = max(abs(dot(delta, na)), abs(dot(delta, nb)));
    return dot(na, nb) > 0.85 && gap <= max(0.01, span * 0.08) && span <= 3.0;
}

// For surface endpoints, convert the cosine proposal from solid angle to
// area measure at the secondary vertex. Sky endpoints remain in solid angle.
fn ptgi_spatial_geometry(receiver: vec4<u32>, endpoint: vec4<u32>, sky: bool) -> vec2<f32> {
    let normal = surface_cache_normal(receiver.w);
    if sky {
        let direction = safe_normalize(bitcast<vec3<f32>>(endpoint.xyz));
        return vec2<f32>(max(dot(normal, direction), 0.0) / PI, 0.0);
    }
    let delta = bitcast<vec3<f32>>(endpoint.xyz) - bitcast<vec3<f32>>(receiver.xyz);
    let d2 = dot(delta, delta);
    let distance = sqrt(d2);
    let direction = delta / max(distance, 1e-8);
    let hit_normal = surface_cache_normal(endpoint.w);
    let geometry = max(dot(normal, direction), 0.0) * max(dot(hit_normal, -direction), 0.0) / (PI * max(d2, 1e-12));
    return vec2<f32>(geometry, distance);
}

// Cache lookup is independent of the originating hit distance only outside
// its active cell footprint. Partition by a symmetric endpoint domain:
// nearby contacts stay on their original estimator, not a borrowed cache value.
fn ptgi_spatial_surface_reusable(a: vec4<u32>, b: vec4<u32>, endpoint: vec4<u32>, params: SurfaceCacheParams) -> bool {
    let position = bitcast<vec3<f32>>(endpoint.xyz);
    let level = min(u32(ceil(surface_cache_receiver_lod(position, params.world_mode))), SURFACE_CACHE_MAX_LOD);
    let width = max(surface_cache_width(params.cell_size, level), 0.04);
    let da = length(position - bitcast<vec3<f32>>(a.xyz));
    let db = length(position - bitcast<vec3<f32>>(b.xyz));
    return min(da, db) >= width && max(da, db) <= params.max_ray_length;
}

fn ptgi_spatial_balance_weight(own: f32, competing: f32) -> f32 {
    return own / max(own + competing, 1e-20);
}
