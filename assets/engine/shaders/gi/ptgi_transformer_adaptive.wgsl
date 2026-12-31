#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"
#include "ml/attention_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var sparse_texture: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var normal_texture: texture_2d<f32>;
@group(1) @binding(4) var motion_texture: texture_2d<f32>;
@group(1) @binding(5) var albedo_texture: texture_2d<f32>;
@group(1) @binding(6) var<storage, read> model: array<f32>;
@group(1) @binding(7) var reconstructed: texture_storage_2d<rgba16float, write>;
@group(1) @binding(8) var<storage, read_write> training: array<f32>;

struct ReceiverToken {
    position: vec3<f32>,
    normal: vec3<f32>,
    feature: vec4<f32>,
    color: vec4<f32>,
};

struct AttentionResult {
    color: vec3<f32>,
    valid: f32,
    narrow: vec3<f32>,
    wide: vec3<f32>,
    narrow_moment: array<vec3<f32>, 7>,
    wide_moment: array<vec3<f32>, 7>,
    mix_factor: f32,
};

var<workgroup> tokens: array<ReceiverToken, 64>;

fn load_receiver(pixel: vec2<i32>, sample_color: bool) -> ReceiverToken {
    var token: ReceiverToken;
    if any(vec2<u32>(pixel) >= params.resolution) { return token; }
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal.w <= 0.0 || dot(normal.xyz, normal.xyz) < 1e-8 { return token; }
    let view = u32(frame_info.view_index);
    token.position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, params.resolution), depth, textureLoad(motion_texture, pixel, 0).z, view);
    token.normal = safe_normalize(normal.xyz);
    token.feature = vec4<f32>(token.normal, dot(textureLoad(albedo_texture, pixel, 0).rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
    token.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if sample_color { token.color = textureLoad(sparse_texture, pixel / 2, 0); }
    return token;
}

fn anchor_pixel(tile: vec2<i32>) -> vec2<i32> {
    let phase = ptgi_sample_phase(vec2<u32>(tile), params);
    return min(tile * 2 + vec2<i32>(i32(phase & 1u), i32(phase >> 1u)), vec2<i32>(params.resolution) - 1);
}

// Two cross-attention heads with learned full query projections and relative-position biases.
// Geometry is a nonlearned support constraint; values are actual samples.
fn reconstruct(query: ReceiverToken, pixel: vec2<i32>, tile_origin: vec2<i32>, train: bool) -> AttentionResult {
    var result: AttentionResult;
    if query.color.w <= 0.0 { return result; }
    let view = u32(frame_info.view_index);
    let distance = length(query.position - view_buffer[view].view_position.xyz);
    let tolerance = max(0.006, distance * 0.0008);
    let center = pixel / 2 - tile_origin;
    var sums = array<vec3<f32>, 2>(vec3<f32>(0.0), vec3<f32>(0.0));
    var masses = vec2<f32>(0.0);
    var moments: array<array<vec3<f32>, 7>, 2>;
    var feature_sums: array<array<f32, 7>, 2>;
    var queries: array<vec4<f32>, 2>;
    for (var head = 0u; head < 2u; head++) {
        let b = head * 19u;
        let projection = mat4x4<f32>(
            vec4<f32>(model[b], model[b + 1u], model[b + 2u], model[b + 3u]),
            vec4<f32>(model[b + 4u], model[b + 5u], model[b + 6u], model[b + 7u]),
            vec4<f32>(model[b + 8u], model[b + 9u], model[b + 10u], model[b + 11u]),
            vec4<f32>(model[b + 12u], model[b + 13u], model[b + 14u], model[b + 15u]));
        queries[head] = projection * query.feature;
    }
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let local_coord = center + vec2<i32>(dx, dy);
            if any(vec2<u32>(local_coord) >= vec2<u32>(8u)) {continue;}
            let sample_pixel = anchor_pixel(tile_origin + local_coord);
            if train && all(sample_pixel == pixel) {continue;}
            let key = tokens[u32(local_coord.y * 8 + local_coord.x)];
            if key.color.w <= 0.0 { continue; }
            let agreement = dot(query.normal, key.normal);
            let delta = key.position - query.position;
            let gap = max(abs(dot(delta, query.normal)), abs(dot(delta, key.normal)));
            if agreement < 0.85 || gap > tolerance + 0.035 * length(delta) {continue;}
            let sample_delta = vec2<f32>(sample_pixel - pixel);
            let dist2 = dot(sample_delta, sample_delta);
            let key_feature = key.feature - query.feature;
            let relative = vec3<f32>(dist2 / 16.0, gap / tolerance, abs(key.feature.w - query.feature.w));
            let geom = -gap / tolerance - 12.0 * (1.0 - agreement);
            let color = max(key.color.rgb, vec3<f32>(0.0));
            for (var head = 0u; head < 2u; head++) {
                let base = head * 19u;
                let bias = vec3<f32>(model[base + 16u], model[base + 17u], model[base + 18u]);
                let score = ml_attention_score(dot(queries[head], key_feature), 4u, geom + dot(relative, bias));
                let weight = ml_attention_exp(clamp(score, -48.0, 12.0), 0.0);
                sums[head] = sums[head] + (color * weight);
                masses[head] = masses[head] + (weight);
                if train {
                    for (var f = 0u; f < 7u; f++) {
                        var feature: f32;
                        if f < 4u { feature = key_feature[f] * 0.5; } else { feature = relative[f - 4u]; }
                        feature_sums[head][f] = feature_sums[head][f] + (feature * weight);
                        moments[head][f] = moments[head][f] + (color * (feature * weight));
                    }
                }
            }
        }
    }
    if masses.x <= 1e-12 { return result; }
    result.valid = 1.0;
    result.narrow = sums[0] / masses.x;
    result.wide = sums[1] / max(masses.y, 1e-12);
    result.mix_factor = 1.0 / (1.0 + exp(-model[38]));
    result.color = mix(result.narrow, result.wide, result.mix_factor);
    if train {
        for (var f = 0u; f < 7u; f++) {
            result.narrow_moment[f] = (moments[0][f] - result.narrow * feature_sums[0][f]) / masses.x;
            result.wide_moment[f] = (moments[1][f] - result.wide * feature_sums[1][f]) / max(masses.y, 1e-12);
        }
    }
    return result;
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile_origin = vec2<i32>(group.xy * 4u) - 2;
    let tile = tile_origin + vec2<i32>(i32(lane & 7u), i32(lane >> 3u));
    let tile_size = vec2<i32>((params.resolution + 1u) / 2u);
    var token: ReceiverToken;
    if all(tile >= vec2<i32>(0)) && all(tile < tile_size) { token = load_receiver(anchor_pixel(tile), true); }
    tokens[lane] = token;
    workgroupBarrier();
    let pixel = vec2<i32>(id.xy);
    if any(id.xy >= params.resolution) {return;}
    let query = load_receiver(pixel, false);
    let result = reconstruct(query, pixel, tile_origin, false);
    textureStore(reconstructed, pixel, vec4<f32>(result.color, result.valid));
#if PTGI_TRANSFORMER_TRAIN
    let teacher = anchor_pixel(vec2<i32>(group.xy * 4u) + vec2<i32>(i32((params.frame >> 2u) & 3u), i32((params.frame >> 4u) & 3u)));
    if lane == 0u {
        let held_out = load_receiver(teacher, true);
        let estimate = reconstruct(held_out, teacher, tile_origin, true);
        let slot = (group.y * ((params.resolution.x + 7u) / 8u) + group.x) * 40u;
        var grad: array<f32, 39>;
        var valid = 0.0;
        if estimate.valid > 0.0 && held_out.color.w > 0.0 {
            let target_color = max(held_out.color.rgb, vec3<f32>(0.0));
            let scale = vec3<f32>(1.0) + estimate.color;
            let residual = clamp((estimate.color - target_color) / scale, vec3<f32>(-4.0), vec3<f32>(4.0)) / scale;
            for (var f = 0u; f < 4u; f++) {
                let gn = dot(residual, estimate.narrow_moment[f]) * (1.0 - estimate.mix_factor);
                let gw = dot(residual, estimate.wide_moment[f]) * estimate.mix_factor;
                for (var c = 0u; c < 4u; c++) {
                    grad[c * 4u + f] = gn * held_out.feature[c];
                    grad[19u + c * 4u + f] = gw * held_out.feature[c];
                }
            }
            for (var f = 0u; f < 3u; f++) {
                grad[16u + f] = dot(residual, estimate.narrow_moment[4u + f]) * (1.0 - estimate.mix_factor);
                grad[35u + f] = dot(residual, estimate.wide_moment[4u + f]) * estimate.mix_factor;
            }
            grad[38] = dot(residual, estimate.wide - estimate.narrow) * estimate.mix_factor * (1.0 - estimate.mix_factor);
            valid = 1.0;
        }
        for (var f = 0u; f < 39u; f++) { training[slot + f] = grad[f]; }
        training[slot + 39u] = valid;
    }
#endif
}
