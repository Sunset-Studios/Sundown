#include "common.wgsl"
#include "visibility/visibility_position_correction.wgsl"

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
    let normal = safe_normalize(normal_data.xyz);
    let center_luma = ptgi_log_luminance(center.rgb);
    let moments = textureLoad(moments_texture, pixel, 0).xy;
    let variance = max(moments.y - moments.x * moments.x, 0.0);
    let sigma = max(0.075, 2.0 * sqrt(variance / max(center.w, 1.0)));
    let tolerance = max(0.008, length(position - view_buffer[view].view_position.xyz) * 0.0008);
    var sum = center.rgb;
    var total = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 { continue; }
            let p = pixel + vec2<i32>(x, y) * i32(params.step_width);
            if any(vec2<u32>(p) >= size) { continue; }
            let d = textureLoad(depth_texture, p, 0).r;
            let n = textureLoad(normal_texture, p, 0);
            let sample = textureLoad(input_texture, p, 0);
            let agreement = dot(normal, n.xyz);
            if d >= 1.0 || n.w <= 0.0 || sample.w < 1.0 || agreement < 0.9 { continue; }
            let q = visibility_reconstruct_corrected_position(coord_to_uv(p, size), d, textureLoad(motion_texture, p, 0).z, view);
            let delta = q - position;
            let plane_gap = max(abs(dot(delta, normal)), abs(dot(delta, n.xyz)));
            if plane_gap > tolerance + 0.05 * length(delta) { continue; }
            let m = textureLoad(moments_texture, p, 0).xy;
            let other_variance = max(m.y - m.x * m.x, 0.0);
            let other_sigma = 2.0 * sqrt(other_variance / max(sample.w, 1.0));
            let startup = select(0.0, 0.8, min(center.w, sample.w) < 3.0);
            let luma_weight = exp(-abs(ptgi_log_luminance(sample.rgb) - center_luma) / (sigma + other_sigma + startup));
            let plane_weight = exp(-plane_gap / max(tolerance, 1e-5));
            let kernel = select(0.25, 0.5, x == 0 || y == 0);
            let w = kernel * luma_weight * plane_weight * pow(max(agreement, 0.0), 24.0);
            sum   += sample.rgb * w;
            total   += w;
        }
    }
    textureStore(output_texture, pixel, vec4<f32>(sum / total, center.w));
}
