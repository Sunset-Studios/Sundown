#include "common.wgsl"
#include "visibility/visibility_position_correction.wgsl"

struct PtgiHistoryParams {
    history_valid: u32,
    history_limit: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(1) @binding(0) var<uniform> params: PtgiHistoryParams;
@group(1) @binding(1) var current_texture: texture_2d<f32>;
@group(1) @binding(2) var previous_texture: texture_2d<f32>;
@group(1) @binding(3) var previous_moments: texture_2d<f32>;
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
@group(1) @binding(5) var previous_depth: texture_2d<f32>;
@group(1) @binding(6) var normal_texture: texture_2d<f32>;
@group(1) @binding(7) var previous_normal: texture_2d<f32>;
@group(1) @binding(8) var motion_texture: texture_2d<f32>;
@group(1) @binding(9) var output_history: texture_storage_2d<rgba16float, write>;
@group(1) @binding(10) var output_moments: texture_storage_2d<rgba16float, write>;

struct PtgiHistory {
    estimate: vec4<f32>,
    moments: vec2<f32>,
    weight: f32,
};

fn ptgi_log_luminance(color: vec3<f32>) -> f32 {
    return log2(1.0 + max(dot(color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
}

// Geometry-validated bilinear reprojection. History never follows a different
// surface across an occlusion boundary, and empty taps retain zero support.
fn ptgi_reproject(uv: vec2<f32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>) -> PtgiHistory {
    var result = PtgiHistory(vec4<f32>(0.0), vec2<f32>(0.0), 0.0);
    if params.history_valid == 0u || any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return result;
    }
    let view = u32(frame_info.view_index);
    let distance = length(position - view_buffer[view].view_position.xyz);
    let tolerance = max(0.015, distance * 0.0015);
    let radius = max(0.05, 4.0 * tolerance);
    let texel = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(texel));
    let f = fract(texel);
    for (var i = 0u; i < 4u; i++) {
        let offset = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let p = base + offset;
        if any(vec2<u32>(p) >= size) { continue; }
        let wxy = select(vec2<f32>(1.0) - f, f, offset != vec2<i32>(0));
        let w = wxy.x * wxy.y;
        let d = textureLoad(previous_depth, p, 0).r;
        let n = textureLoad(previous_normal, p, 0);
        let h = textureLoad(previous_texture, p, 0);
        if w <= 0.0 || d >= 1.0 || n.w <= 0.0 || h.w < 1.0 || dot(n.xyz, normal) < 0.95 { continue; }
        let delta = reconstruct_prev_world_position(coord_to_uv(p, size), d, view) - position;
        if abs(dot(delta, normal)) > tolerance || dot(delta, delta) > radius * radius { continue; }
        result.estimate   += h * w;
        result.moments   += textureLoad(previous_moments, p, 0).xy * w;
        result.weight   += w;
    }
    if result.weight >= 0.125 {
        result.estimate   /= result.weight;
        result.moments   /= result.weight;
    } else {
        result = PtgiHistory(vec4<f32>(0.0), vec2<f32>(0.0), 0.0);
    }
    return result;
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if any(id.xy >= size) { return; }
    let pixel = vec2<i32>(id.xy);
    let current = textureLoad(current_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if current.w <= 0.0 || depth >= 1.0 || normal_data.w <= 0.0 {
        textureStore(output_history, pixel, vec4<f32>(0.0));
        textureStore(output_moments, pixel, vec4<f32>(0.0));
        return;
    }
    let normal = safe_normalize(normal_data.xyz);
    let motion = textureLoad(motion_texture, pixel, 0);
    let uv = coord_to_uv(pixel, size);
    let position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let history = ptgi_reproject(uv + motion.xy * vec2<f32>(-0.5, 0.5), size, position, normal);
    let color = max(current.rgb, vec3<f32>(0.0));
    let luma = ptgi_log_luminance(color);
    let max_history = f32(max(params.history_limit, 1u));
    let count = min(history.estimate.w + 1.0, max_history);
    let response = 1.0 / count;
    let mean = mix(history.estimate.rgb, color, response);
    let moments = mix(history.moments, vec2<f32>(luma, luma * luma), response);
    textureStore(output_history, pixel, vec4<f32>(mean, count));
    textureStore(output_moments, pixel, vec4<f32>(moments, 0.0, 0.0));
}
