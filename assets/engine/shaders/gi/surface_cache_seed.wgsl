#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage, read_write> cells: array<SurfaceCacheCell>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var normal_texture: texture_2d<f32>;
@group(1) @binding(4) var motion_texture: texture_2d<f32>;
@group(1) @binding(5) var resolved: texture_2d<f32>;
#if PTGI_MODE
#else
@group(1) @binding(6) var<storage, read> receiver_samples: array<u32>;
#endif

// The projected anchor can fall between pixels. Check the actual visible
// receiver at each candidate; never cross a depth, normal, key or blocker gap.
fn surface_cache_seed_sample(cell: SurfaceCacheCell, pixel: vec2<i32>) -> vec4<f32> {
    if any(vec2<u32>(pixel) >= params.resolution) { return vec4<f32>(0.0); }
    let view = u32(frame_info.view_index);
    let lighting = textureLoad(resolved, pixel, 0);
    if lighting.w < 0.15 { return vec4<f32>(0.0); }
    let normal_data = textureLoad(normal_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 { return vec4<f32>(0.0); }
    let normal = safe_normalize(normal_data.xyz);
    if dot(surface_cache_normal(cell.packed_normal), normal) < 0.99 { return vec4<f32>(0.0); }
    let raster = visibility_reconstruct_corrected_position(coord_to_uv(pixel, params.resolution), depth, textureLoad(motion_texture, pixel, 0).z, view);
    let receiver = src_receiver(pixel, params.resolution, normal, depth, raster, depth_texture, motion_texture);
    let position = src_probe_position(pixel, params.resolution, raster, receiver);
    let packed = surface_cache_pack_normal(receiver.normal);
    let level = u32(cell.key.w) >> 3u;
    let width = surface_cache_width(params.cell_size, level);
    let delta = cell.position - position;
    let extent = min(0.25 * width, 0.2);
    if dot(delta, delta) > extent * extent || !surface_cache_matches(delta, packed, cell.packed_normal, width) || surface_cache_blocked(delta, cell.blocker, width) {
        return vec4<f32>(0.0);
    }
    if any(surface_cache_key(position, packed, width, level) != cell.key) { return vec4<f32>(0.0); }
#if PTGI_MODE
#else
    let local = receiver_samples[params.resolution.x * params.resolution.y + u32(pixel.y) * params.resolution.x + u32(pixel.x)];
    if any(abs(src_decode_signed_radiance(local)) > vec3<f32>(0.005)) { return vec4<f32>(0.0); }
#endif
    return vec4<f32>(safe_clamp_vec3_max(lighting.rgb, 64.0), 1.0);
}

// Seed visible compatible young anchors only once. A cell may become
// visible after its earliest off-screen observations; the actual visit
// count distinguishes an unseeded cell from a previously initialized one.
@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_world_mode = params.world_mode;
    let index = gid.x;
    if SRC_LIGHTING_VIEW != 0u || SRC_UNIT_RADIANCE || index >= params.cell_count { return; }
    let cell = cells[index];
    if !surface_cache_is_live(cell.lease, params) || !surface_cache_can_seed(cell.sample_state) { return; }
    let view = u32(frame_info.view_index);
    let clip = view_buffer[view].view_projection_matrix * vec4<f32>(cell.position, 1.0);
    if clip.w <= 0.0 { return; }
    let uv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) { return; }
    let screen = uv * vec2<f32>(params.resolution);
    let pixel = vec2<i32>(screen);
    var sample = surface_cache_seed_sample(cell, pixel);
    if sample.w == 0.0 {
        let base = vec2<i32>(floor(screen - 0.5));
        for (var tap = 0u; tap < 4u; tap++) {
            let other = base + vec2<i32>(i32(tap & 1u), i32(tap >> 1u));
            if all(other == pixel) { continue; }
            sample = surface_cache_seed_sample(cell, other);
            if sample.w > 0.0 { break; }
        }
    }
    if sample.w == 0.0 { return; }
    let estimate = surface_cache_seed_estimate(cell.irradiance, surface_cache_count(cell.sample_state), sample.rgb);
    cells[index].filtered = surface_cache_encode(estimate.rgb);
    cells[index].irradiance = estimate.rgb;
    cells[index].sample_state = surface_cache_state(u32(estimate.w), surface_cache_visit(cell.sample_state), params.frame);
}
