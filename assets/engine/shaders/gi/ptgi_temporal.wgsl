#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"

struct PtgiHistoryParams {
    history_valid: u32,
    history_limit: u32,
    sample_layout: u32,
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
@group(1) @binding(11) var previous_block: texture_2d<u32>;
@group(1) @binding(12) var output_block: texture_storage_2d<rgba32uint, write>;
@group(1) @binding(13) var previous_tail: texture_2d<u32>;
@group(1) @binding(14) var output_tail: texture_storage_2d<rgba32uint, write>;

// Seven packed chronological frame estimates plus the current frame form
// the exact eight-frame window. A zero validity bit denotes missing history.
fn ptgi_pack_sample(record: vec4<f32>) -> u32 {
    if record.w < 0.5 { return 0u; }
    let rgb = max(record.rgb, vec3<f32>(0.0));
    let peak = max(max(rgb.r, rgb.g), max(rgb.b, 1e-8));
    let exponent = clamp((bitcast<u32>(peak) >> 23u) + 1u, 96u, 159u);
    let scale = bitcast<f32>(exponent << 23u);
    return pack4x8unorm(vec4<f32>(rgb / scale, 0.0)) | ((exponent - 96u) << 24u) | (1u << 30u);
}

fn ptgi_unpack_sample(word: u32) -> vec4<f32> {
    let exponent = 96u + ((word >> 24u) & 63u);
    let scale = bitcast<f32>(exponent << 23u);
    return vec4<f32>(unpack4x8unorm(word).xyz * scale, f32((word >> 30u) & 1u));
}

fn ptgi_log_luminance(color: vec3<f32>) -> f32 {
    return log2(1.0 + max(dot(color, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0));
}

// The previous G-buffer depth describes raster geometry, not the corrected
// ray intersection. Carry the correction in the otherwise unused eighth word.
fn ptgi_previous_position(uv: vec2<f32>, depth: f32, correction: f32, view_index: u32) -> vec3<f32> {
    let view = view_buffer[view_index];
    let projection = view.prev_projection_matrix;
    let previous_view = view.prev_view_matrix;
    if abs(projection[3].w) >= 0.5 {
        let forward = (vec4<f32>(0.0, 0.0, -1.0, 0.0) * previous_view).xyz;
        return reconstruct_prev_world_position(uv, depth, view_index) + forward * correction;
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let local_ray = vec3<f32>((ndc + projection[2].xy) / vec2<f32>(projection[0].x, projection[1].y), -1.0);
    let ray = (vec4<f32>(local_ray, 0.0) * previous_view).xyz;
    let origin = (vec4<f32>(-previous_view[3].xyz, 0.0) * previous_view).xyz;
    return origin + ray * (projection[3].z / (depth + projection[2].z) + correction);
}

fn ptgi_reproject(uv: vec2<f32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>) -> array<vec4<f32>, 7> {
    var result: array<vec4<f32>, 7>;
    if params.history_valid == 0u || any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return result;
    }
    let view = u32(frame_info.view_index);
    let distance = length(position - view_buffer[view].view_position.xyz);
    let tolerance = max(0.015, distance * 0.0015);
    let camera = view_buffer[view];
    let look = select(safe_normalize(camera.view_position.xyz - position), -camera.view_direction.xyz, abs(camera.projection_matrix[3].w) >= 0.5);
    let footprint = max(abs(dot(normal, look)), 0.2);
    let radius = max(0.05, 4.0 * tolerance) / footprint;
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
        let geometric = decode_octahedral(textureLoad(previous_moments, p, 0).zw);
        if w <= 0.0 || d >= 1.0 || n.w <= 0.0 || dot(geometric, normal) < 0.95 { continue; }
        let tail = textureLoad(previous_tail, p, 0);
        let delta = ptgi_previous_position(coord_to_uv(p, size), d, bitcast<f32>(tail.w), view) - position;
        if abs(dot(delta, normal)) > tolerance || dot(delta, delta) > radius * radius { continue; }
        let words = textureLoad(previous_block, p, 0);
        for (var j = 0u; j < 7u; j++) {
            let record = ptgi_unpack_sample(select(words[j & 3u], tail[j & 3u], j >= 4u));
            if record.w == 0.0 { continue; }
            result[j]           += record * w;
        }
    }
    for (var j = 0u; j < 7u; j++) {
        if result[j].w >= 0.125 {
            result[j] = vec4<f32>(result[j].rgb / result[j].w, 1.0);
        } else {
            result[j] = vec4<f32>(0.0);
        }
    }
    return result;
}

// Reconstruct only THIS frame's independent primary samples. Spatial reuse
// precedes the finite temporal window, so no filtered-history recursion occurs.
fn ptgi_fresh_reconstruction(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, center: vec3<f32>) -> vec3<f32> {
    let view = u32(frame_info.view_index);
    let distance = length(position - view_buffer[view].view_position.xyz);
    let tolerance = max(0.005, distance * 0.0005);
    let radius = max(0.04, distance * 0.006);
    var sum = center;
    var total = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 { continue; }
            let p = pixel + vec2<i32>(x, y);
            if any(vec2<u32>(p) >= size) { continue; }
            let d = textureLoad(depth_texture, p, 0).r;
            let n = textureLoad(normal_texture, p, 0);
            let ray = textureLoad(current_texture, p, 0);
            if d >= 1.0 || n.w <= 0.0 || ray.w <= 0.0 || dot(normal, n.xyz) < 0.75 { continue; }
            let q = visibility_reconstruct_corrected_position(coord_to_uv(p, size), d, textureLoad(motion_texture, p, 0).z, view);
            let delta = q - position;
            let gap = abs(dot(delta, normal));
            if gap > tolerance || dot(delta, delta) > radius * radius { continue; }
            let kernel = select(0.5, 0.8, x == 0 || y == 0);
            let w = kernel * exp(-gap / tolerance);
            let rgb = max(ray.rgb, vec3<f32>(0.0));
            sum             += rgb * w;
            total             += w;
        }
    }
    return max(sum / total, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if any(id.xy >= size) { return; }
    let pixel = vec2<i32>(id.xy);
    let current = textureLoad(current_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    let reject_missing = current.w <= 0.0 && params.sample_layout == 0u;
    if reject_missing || depth >= 1.0 || normal_data.w <= 0.0 {
        textureStore(output_history, pixel, vec4<f32>(0.0));
        textureStore(output_moments, pixel, vec4<f32>(0.0));
        textureStore(output_block, pixel, vec4<u32>(0u));
        textureStore(output_tail, pixel, vec4<u32>(0u));
        return;
    }
    let motion = textureLoad(motion_texture, pixel, 0);
    let uv = coord_to_uv(pixel, size);
    let position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let normal = src_receiver(pixel, size, safe_normalize(normal_data.xyz), depth, position, depth_texture, motion_texture).normal;
    let samples = ptgi_reproject(uv + motion.xy * vec2<f32>(-0.5, 0.5), size, position, normal);
    let fresh = current.w > 0.0;
    var color = vec3<f32>(0.0);
    if fresh {
        color = max(current.rgb, vec3<f32>(0.0));
        color = ptgi_fresh_reconstruction(pixel, size, position, normal, color);
    }
    let luma = ptgi_log_luminance(color);
    var sum = vec4<f32>(color, f32(fresh));
    var mean_luma = luma;
    var deviation = 0.0;
    var words = vec4<u32>(ptgi_pack_sample(vec4<f32>(color, f32(fresh))), 0u, 0u, 0u);
    var tail = vec4<u32>(0u);
    let limit = min(max(params.history_limit, 1u) - 1u, 7u);
    for (var j = 0u; j < limit; j++) {
        let sample = samples[j];
        let sample_luma = ptgi_log_luminance(sample.rgb);
        sum           += vec4<f32>(sample.rgb * sample.w, sample.w);
        let delta = sample_luma - mean_luma;
        mean_luma       += delta * sample.w / max(sum.w, 1e-6);
        deviation       += delta * (sample_luma - mean_luma) * sample.w;
        if j < 3u {
            words[j + 1u] = ptgi_pack_sample(sample);
        } else if j < 6u {
            tail[j - 3u] = ptgi_pack_sample(sample);
        }
    }
    textureStore(output_history, pixel, vec4<f32>(sum.rgb / max(sum.w, 1.0), sum.w));
    // Store variance directly, rather than two half-float moments whose
    // subtraction loses small deviations on bright receivers.
    textureStore(output_moments, pixel, vec4<f32>(mean_luma, max(deviation / max(sum.w, 1e-6), 0.0), encode_octahedral_normalized(normal)));
    textureStore(output_block, pixel, words);
    tail.w = bitcast<u32>(motion.z);
    textureStore(output_tail, pixel, tail);
}
