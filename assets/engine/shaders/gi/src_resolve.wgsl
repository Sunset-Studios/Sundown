#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var raw_texture: texture_2d<f32>;
@group(1) @binding(4) var prev_depth_texture: texture_2d<f32>;
@group(1) @binding(5) var prev_normal_texture: texture_2d<f32>;
@group(1) @binding(6) var<storage, read> previous: array<u32>;
@group(1) @binding(7) var<storage, read_write> next_history: array<u32>;
@group(1) @binding(8) var diffuse_output: texture_storage_2d<rgba16float, write>;

// Bilinear reprojection is independent for each age. Zero is absent, including
// after a reset; the shared exponent makes a measured black sample nonzero.
fn src_reproject(uv: vec2<f32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, plane: vec3<f32>, tolerance: f32, radius: f32) -> array<vec4<f32>, 3> {
    var samples: array<vec4<f32>, 3>;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) { return samples; }
    let texel = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(texel));
    let f = fract(texel);
    for (var i = 0; i < 4; i++) {
        let offset = vec2<i32>(i & 1, i >> 1);
        let weights = select(vec2<f32>(1.0) - f, f, offset != vec2<i32>(0));
        let w = weights.x * weights.y;
        let coord = base + offset;
        if w <= 0.0 || any(vec2<u32>(coord) >= size) { continue; }
        let depth = textureLoad(prev_depth_texture, coord, 0).r;
        let prev_normal = textureLoad(prev_normal_texture, coord, 0);
        if depth >= 1.0 || prev_normal.w <= 0.0 || dot(prev_normal.xyz, normal) < 0.94 { continue; }
        let delta = reconstruct_prev_world_position(coord_to_uv(coord, size), depth, u32(frame_info.view_index)) - position;
        if abs(dot(delta, plane)) > tolerance || dot(delta, delta) > radius * radius { continue; }
        let start = (u32(coord.y) * size.x + u32(coord.x)) * 3u;
        for (var age = 0u; age < 3u; age++) {
            let packed = previous[start + age];
            if packed != 0u {
                samples[age] = samples[age] + vec4<f32>(surface_cache_decode(packed), 1.0) * w;
            }
        }
    }
    return samples;
}

// Even a partial bilinear footprint can be valid at silhouettes after geometry rejection.
const SRC_MIN_HISTORY_WEIGHT = 0.125;

// Only individual cascade estimates enter the queue, never its temporal average.
fn src_window(current: vec4<f32>, samples: array<vec4<f32>, 3>, start: u32) -> vec4<f32> {
    var sum = vec4<f32>(current.rgb, f32(current.w > 0.0));
    var bright = current.rgb;
    var peak = length(bright);
    var second = 0.0;
    next_history[start] = select(0u, surface_cache_encode(current.rgb), current.w > 0.0);
    for (var age = 0u; age < 3u; age++) {
        let sample = samples[age];
        let valid = sample.w >= SRC_MIN_HISTORY_WEIGHT;
        let rgb = sample.rgb / max(sample.w, 1e-5);
        if age < 2u {
            next_history[start + age + 1u] = select(0u, surface_cache_encode(rgb), valid);
        }
        if valid {
            sum = sum + vec4<f32>(rgb, 1.0);
            let magnitude = length(rgb);
            second = max(second, min(magnitude, peak));
            if magnitude > peak {
                peak = magnitude;
                bright = rgb;
            }
        }
    }
    if sum.w >= 3.0 && peak > second * 2.0 + 0.05 {
        let limit = second * 2.0 + 0.05;
        sum = vec4<f32>(max(sum.rgb - bright, vec3<f32>(0.0)) + bright * (limit / peak), sum.w);
    }
    return vec4<f32>(sum.rgb / max(sum.w, 1.0), sum.w);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    let pixel = vec2<i32>(gid.xy);
    if any(gid.xy >= size) { return; }
    let current = textureLoad(raw_texture, pixel, 0);
    let normal_data = textureLoad(normal_texture, pixel, 0);
    let normal = safe_normalize(normal_data.xyz);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let start = (gid.y * size.x + gid.x) * 3u;
    if SRC_UNIT_RADIANCE || depth >= 1.0 || normal_data.w <= 0.0 || dot(normal, normal) < 0.5 {
        next_history[start] = 0u;
        next_history[start + 1u] = 0u;
        next_history[start + 2u] = 0u;
        textureStore(diffuse_output, pixel, current);
        return;
    }
    let motion = textureLoad(motion_texture, pixel, 0);
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, motion.z, u32(frame_info.view_index));
    let plane = src_receiver(pixel, size, normal, depth, position, depth_texture, motion_texture).normal;
    let relative = position - view_buffer[u32(frame_info.view_index)].view_position.xyz;
    let tolerance = max(0.01, 0.002 * length(relative));
    var radius = 4.0 * tolerance;
    if abs(view_buffer[u32(frame_info.view_index)].projection_matrix[3][3]) < 0.5 {
        let footprint = src_pixel_footprint(relative, plane);
        radius = max(radius, 1.5 * footprint.x / footprint.y);
    }
    let uv = coord_to_uv(pixel, size) + motion.xy * vec2<f32>(-0.5, 0.5);
    let samples = src_reproject(uv, size, position, normal, plane, tolerance, radius);
    textureStore(diffuse_output, pixel, src_window(current, samples, start));
}
