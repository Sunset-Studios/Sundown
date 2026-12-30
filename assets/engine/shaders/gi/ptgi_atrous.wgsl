#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"

#if PTGI_WIDE_FIRST
const PTGI_FILTER_RADIUS = 2;
const PTGI_FILTER_TAPS = 25u;
#else
const PTGI_FILTER_RADIUS = 1;
const PTGI_FILTER_TAPS = 9u;
#endif

struct PtgiFilterParams {
    step_width: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(1) @binding(0) var<uniform> params: PtgiFilterParams;
@group(1) @binding(1) var input_texture: texture_2d<f32>;
@group(1) @binding(2) var moments_texture: texture_2d<f32>;
@group(1) @binding(3) var depth_texture: texture_2d<f32>;
@group(1) @binding(4) var normal_texture: texture_2d<f32>;
@group(1) @binding(5) var motion_texture: texture_2d<f32>;
@group(1) @binding(6) var output_texture: texture_storage_2d<rgba16float, write>;

fn ptgi_log_luminance(color: vec3<f32>) -> f32 {
    return log2(1.0 + max(dot(color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
}

// Variance-aware wavelet reconstruction in the receiving surface's tangent
// plane. Spatial filtering is never fed back into the per-pixel history.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if any(id.xy >= size) { return; }
    let pixel = vec2<i32>(id.xy);
    let center = textureLoad(input_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if center.w < 1.0 || depth >= 1.0 || normal_data.w <= 0.0 {
        textureStore(output_texture, pixel, center);
        return;
    }
    let view = u32(frame_info.view_index);
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, textureLoad(motion_texture, pixel, 0).z, view);
    let normal = decode_octahedral(textureLoad(moments_texture, pixel, 0).zw);
    let center_luma = ptgi_log_luminance(center.rgb);
    let moments = textureLoad(moments_texture, pixel, 0).xy;
    let variance = max(moments.y, 0.0);
    let center_variance = variance / max(center.w, 1.0);
    let tolerance = max(0.008, length(position - view_buffer[view].view_position.xyz) * 0.0008);
    var colors: array<vec3<f32>, PTGI_FILTER_TAPS>;
    var weights: array<f32, PTGI_FILTER_TAPS>;
    var lumas: array<f32, PTGI_FILTER_TAPS>;
    var variances: array<f32, PTGI_FILTER_TAPS>;
    colors[0] = center.rgb;
    weights[0] = max(0.25, center.w / 8.0);
    lumas[0] = center_luma;
    variances[0] = center_variance;
    var count = 1u;
    var pooled = vec3<f32>(center_luma, center_luma * center_luma, center_variance) * weights[0];
    var mass = weights[0];
    let radius = PTGI_FILTER_RADIUS;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            if x == 0 && y == 0 { continue; }
            let p = pixel + vec2<i32>(x, y) * i32(params.step_width);
            if any(vec2<u32>(p) >= size) { continue; }
            let d = textureLoad(depth_texture, p, 0).r;
            let n = textureLoad(normal_texture, p, 0);
            let sample = textureLoad(input_texture, p, 0);
            let m = textureLoad(moments_texture, p, 0);
            let geometric = decode_octahedral(m.zw);
            let agreement = dot(normal, geometric);
            if d >= 1.0 || n.w <= 0.0 || sample.w < 1.0 || agreement < 0.9 { continue; }
            let q = visibility_reconstruct_corrected_position(coord_to_uv(p, size), d, textureLoad(motion_texture, p, 0).z, view);
            let delta = q - position;
            let plane_gap = max(abs(dot(delta, normal)), abs(dot(delta, geometric)));
            if plane_gap > tolerance + 0.05 * length(delta) { continue; }
            let sample_variance = max(m.y, 0.0) / max(sample.w, 1.0);
            let luma = ptgi_log_luminance(sample.rgb);
            let plane_weight = exp(-plane_gap / max(tolerance, 1e-5));
            let kernel = exp(-f32(x * x + y * y) * select(0.4, 0.22, radius == 2));
            let w = kernel * plane_weight * pow(max(agreement, 0.0), 24.0) * max(0.25, sample.w / 8.0);
            colors[count] = sample.rgb;
            weights[count] = w;
            lumas[count] = luma;
            variances[count] = sample_variance;
            count++;
            pooled         += vec3<f32>(luma, luma * luma, sample_variance) * w;
            mass         += w;
        }
    }
    pooled         /= mass;
    // A single short-history pixel is a noisy guide. Borrow statistics only
    // from geometry-compatible samples, not their temporally filtered colors.
    let observed_variance = max(pooled.y - pooled.x * pooled.x, 0.0);
    let noise = max(pooled.z, center_variance);
    let startup = select(0.0, 0.2, center.w < 3.0);
    let uncertain = clamp(noise / max(observed_variance + noise, 1e-6), 0.0, 1.0);
    let guide = mix(center_luma, pooled.x, select(0.0, 0.9 * uncertain, params.step_width == 1u));
    let sigma = select(max(0.09, 3.3 * sqrt(max(noise, 0.25 * observed_variance))) + startup, max(0.025, 0.8 * sqrt(noise)), params.step_width >= 16u);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        let width = sigma + select(1.5, 0.4, params.step_width >= 16u) * sqrt(variances[i]);
        let contrast = abs(lumas[i] - guide) / width;
        let w = weights[i] * exp(-contrast);
        sum         += colors[i] * w;
        total         += w;
    }
    let filtered = sum / max(total, 1e-8);
    let response = select(1.0, clamp(0.25 + 0.75 * uncertain, 0.25, 1.0), params.step_width >= 16u);
    textureStore(output_texture, pixel, vec4<f32>(mix(center.rgb, filtered, response), center.w));
}
