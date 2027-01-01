#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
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
@group(1) @binding(9) var previous_color: texture_2d<f32>;
@group(1) @binding(10) var previous_state: texture_2d<f32>;
@group(1) @binding(11) var previous_depth: texture_2d<f32>;
@group(1) @binding(12) var previous_tail: texture_2d<u32>;
@group(1) @binding(13) var<uniform> update_params: vec4<u32>;
@group(1) @binding(14) var skip_texture: texture_storage_2d<rgba16float, write>;

#include "gi/ptgi_tokens.wgsl"

var<workgroup> tokens: array<ReceiverToken, 144>;
#include "gi/ptgi_reprojection.wgsl"

struct OnlineEstimate {
    skip: vec4<f32>,
    colors: mat3x3<f32>,
    features: vec4<f32>,
    confidence: f32,
    hidden: vec4<f32>,
    weights: vec3<f32>,
    bandwidth: f32,
    dense: bool,
    revealed: f32,
    boundary: f32,
    rgb: vec3<f32>,
    valid: f32,
    shadow: f32,
};

#include "gi/ptgi_contact.wgsl"
#include "gi/ptgi_receiver_history.wgsl"

fn model_row(i: u32) -> vec4<f32> {
    return vec4<f32>(model[i], model[i + 1u], model[i + 2u], model[i + 3u]);
}

// Online tokens reuse feature.xy for the shared anchor since normal is already stored separately.
// Opposite probes exclude the center, including when it is the held-out teacher.
fn online_probe(index: i32, normal: vec3<f32>) -> f32 {
    let key = tokens[index];
    let intensity = length(key.color.rgb);
    return select(-1.0, intensity / (0.5 + intensity), key.color.w > 0.0 && dot(key.normal, normal) > 0.85);
}

fn online_predict(narrow: vec4<f32>, wide: vec4<f32>, prior: OnlinePrior, pixel: vec2<i32>, dense: bool, hold_out: bool) -> OnlineEstimate {
    var result: OnlineEstimate;
    if wide.w < 1e-8 {
        result.skip = vec4<f32>(prior.rgb, select(0.0, 0.95, prior.count > 0.0));
        return result;
    }
    let broad = wide.rgb / wide.w;
    let fine = select(broad, narrow.rgb / max(narrow.w, 1e-8), narrow.w > 1e-8);
    let scale = 0.2 + length(broad) + length(prior.rgb);
    let residual = select(0.0, length(prior.rgb - broad) / scale, prior.count > 0.0);
    let contrast = length(fine - broad) / scale;
    let support = min(wide.w / select(12.0, 21.0, dense), 1.0);
    result.dense = dense;
    result.colors = mat3x3<f32>(fine, broad, prior.rgb);
    result.features = min(vec4<f32>(residual, contrast, sqrt(max(prior.variance, 0.0)), support), vec4<f32>(1.0));
    let motion_pixels = length(textureLoad(motion_texture, pixel, 0).xy * vec2<f32>(params.resolution) * 0.5);
    result.revealed = f32(dense && update_params.z != 0u && prior.count == 0.0 && motion_pixels > 5.0);
    if result.revealed > 0.0 {
        result.features.x = 1.0;
        result.features.z = min(1.0, 4.0 * contrast);
    }
    result.confidence = prior.count / 4.0;
    let encoder = mat4x4<f32>(model_row(0u), model_row(4u), model_row(8u), model_row(12u));
    result.hidden = tanh(encoder * result.features + model_row(16u) * result.confidence + model_row(20u));
    let scores = vec3<f32>(dot(model_row(24u), result.hidden), dot(model_row(28u), result.hidden), dot(model_row(32u), result.hidden)) + vec3<f32>(model[36], model[37], model[38]);
    let narrow_odds = ml_attention_exp(scores.x, 0.0) / 3.0;
    let temporal_odds = 2.5 * prior.count * mix(1.0, 1.75, result.confidence) * ml_attention_exp(scores.y, 0.0);
    let fraction = narrow_odds / (1.0 + narrow_odds);
    let persistence = temporal_odds / (1.0 + temporal_odds);
    result.weights = vec3<f32>(fraction, 1.0 - fraction, persistence);
    result.bandwidth = scores.z;
    if dense {
        result.boundary = max(1.0 - support, smoothstep(0.02, 0.16, prior.shadow));
        let bias = (1.0 - 3.0 * result.boundary) * (1.0 - result.revealed);
        let spatial_logit = scores.z + bias;
        result.bandwidth = 1.0 / (1.0 + exp(-spatial_logit));
    }
    result.valid = 1.0;
    result.shadow = prior.shadow;
    if !hold_out {
        let stability = 1.0 - smoothstep(0.018, 0.04, result.features.z);
        let refresh = stability * (1.0 - smoothstep(0.05, 0.18, residual)) * (1.0 - smoothstep(0.05, 1.0, motion_pixels)) * result.confidence;
        result.skip = vec4<f32>(prior.rgb, min(persistence, 1.0 - refresh * 0.16));
        result.rgb = mix(broad, fine, fraction);
    }
    return result;
}

// Share reprojection and the gather with training. The teacher lane adds its
// unit-weight center only after evaluating the held-out prediction.
fn online_estimate(query: ReceiverToken, pixel: vec2<i32>, origin: vec2<i32>, teacher: bool, slot: u32) -> OnlineEstimate {
    if query.color.w <= 0.0 {
        if teacher {online_gradient(OnlineEstimate(), vec4<f32>(0.0), slot);}
        return OnlineEstimate();
    }
    let distance = length(view_buffer[u32(frame_info.view_index)].view_position.xyz - query.position);
    let tolerance = max(0.006, distance * 0.0008);
    let prior = online_prior(query, pixel, distance);
    let dense = params.primary_sampling == 0u;
    let center = select(pixel / 2, pixel, dense) - origin;
    let pitch = select(8, 12, dense);
    var axis = vec2<f32>(0.0);
    if dense {
        let index = center.y * pitch + center.x;
        let slope = vec2<f32>(
            online_probe(index + 2, query.normal) - online_probe(index - 2, query.normal),
            online_probe(index + 2 * pitch, query.normal) - online_probe(index - 2 * pitch, query.normal)
        );
        axis = slope * inverseSqrt(0.09 + dot(slope, slope));
    }
    var narrow = vec4<f32>(0.0);
    var wide = vec4<f32>(0.0);
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let local = center + vec2<i32>(x,y);
            let key = tokens[u32(local.y * pitch + local.x)];
            if key.color.w <= 0.0 {continue;}
            let anchor = vec2<i32>(key.feature.xy);
            if teacher && all(anchor == pixel) {continue;}
            let delta = key.position - query.position;
            let agreement = dot(key.normal, query.normal);
            let gap = max(abs(dot(query.normal, delta)), abs(dot(key.normal, delta)));
            if agreement < 0.85 || gap > tolerance + 0.035 * length(delta) {continue;}
            let offset = vec2<f32>(anchor - pixel);
            let radius = dot(offset, offset);
            let geometry = -gap / tolerance - 12.0 * (1.0 - agreement) - abs(key.feature.w - query.feature.w);
            let color = vec4<f32>(max(key.color.rgb, vec3<f32>(0.0)), 1.0);
            let across = dot(offset, axis);
            let metric = radius * (0.23 - 0.12 * dot(axis, axis)) + 1.05 * across * across;
            narrow = narrow + color * exp(geometry - metric);
            wide = wide + color * exp(geometry - radius * 0.042);
        }
    }
    if teacher {
        let held = tokens[center.y * pitch + center.x].color;
        let prediction = online_predict(narrow, wide, prior, pixel, dense, true);
        online_gradient(prediction, held, slot);
        if held.w > 0.0 {
            let observation = vec4<f32>(max(held.rgb, vec3<f32>(0.0)), 1.0);
            narrow = narrow + observation;
            wide = wide + observation;
        }
    }
    return online_predict(narrow, wide, prior, pixel, dense, false);
}

// For reveals moving beyond the five-pixel reprojection footprint, predict bounded relative squared error after removing supported detail.
// With history, predict the kernel radius and persistence.
// A held-out ray must corroborate a detail or lighting change before it earns extra weight.
fn online_targets(estimate: OnlineEstimate, observation: vec3<f32>) -> vec3<f32> {
    let fine = estimate.colors[0];
    let broad = estimate.colors[1];
    let prior = estimate.colors[2];
    let scale = 0.2 + length(broad) + length(prior);
    let noise = estimate.features.z;
    let detail = (fine - broad) / scale;
    let innovation = (broad - prior) / scale;
    let observed = (observation - broad) / scale;
    let uncertainty = 0.025 + 0.5 * noise;
    let noise_floor = uncertainty * uncertainty;
    let agreement = clamp(dot(detail, observed) / (noise_floor + dot(detail, detail)), 0.0, 1.0);
    var detail_limit = 0.6;
    if estimate.dense {detail_limit = 0.88;}
    let narrow = mix(0.055, detail_limit, agreement * (1.0 - noise));
    let evidence = clamp(dot(innovation, observed + innovation) / (noise_floor + dot(innovation, innovation)), 0.0, 1.0);
    let change = evidence * smoothstep(0.4, 0.9, length(innovation) - noise);
    let age = estimate.confidence * 4.0;
    let odds = 4.0 * age * mix(1.0, 1.75, estimate.confidence);
    let persistence = min(0.965, odds / (1.0 + odds));
    if estimate.dense {
        if estimate.revealed > 0.0 {
            let error = observed - detail * agreement;
            let power = dot(error, error);
            let risk = power / (0.01 + power);
            return vec3<f32>(narrow, 0.0, risk);
        }
        let detail_weight = agreement * smoothstep(0.005, 0.04, length(detail));
        let radius = mix(0.87, 0.08, max(estimate.boundary, detail_weight));
        return vec3<f32>(narrow, persistence * (1.0 - change), radius);
    }
    let surprise = length(observed);
    let risk = surprise / (0.08 + surprise) * (1.0 - 0.7 * agreement) * (1.0 - change);
    return vec3<f32>(narrow, persistence * (1.0 - change), risk);
}

fn online_gradient(estimate: OnlineEstimate, observation: vec4<f32>, slot: u32) {
    let valid = observation.w > 0.0 && estimate.weights.y > 0.0;
    let targets = online_targets(estimate, observation.rgb);
    let logits = vec3<f32>(estimate.weights.x, estimate.weights.z, estimate.bandwidth) - targets;
    var hidden_gradient = vec4<f32>(0.0);
    for (var head = 0u; head < 3u; head++) {
        let gradient = select(0.0, logits[head], valid);
        let index = 24u + head * 4u;
        hidden_gradient = hidden_gradient + model_row(index) * gradient;
        training[slot + 36u + head] = gradient;
        for (var i = 0u; i < 4u; i++) {
            training[slot + index + i] = gradient * estimate.hidden[i];
        }
    }
    let derivative = hidden_gradient * (1.0 - estimate.hidden * estimate.hidden);
    for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) {
            training[slot + j * 4u + i] = derivative[i] * estimate.features[j];
        }
        training[slot + 16u + i] = derivative[i] * estimate.confidence;
        training[slot + 20u + i] = derivative[i];
    }
    training[slot + 39u] = f32(valid);
}

// Fresh dense queries have zero shadow, leaving room for an exact half-integer
// uncertainty tag below 33. Other codes are integers through 2048. Zero means missing.
fn online_metadata(bandwidth: f32, shadow: f32) -> f32 {
    return 1.0 + round(saturate(bandwidth) * 31.0) + 32.0 * round(clamp(shadow * 128.0, 0.0, 63.0));
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dense = params.primary_sampling == 0u;
    let span = select(4u, 8u, dense);
    let pitch = span + 4u;
    let origin = vec2<i32>(group.xy * span) - 2;
    let extent = ptgi_sample_resolution(params);
    for (var i = lane; i < pitch * pitch; i = i + 64u) {
        let tile = origin + vec2<i32>(i32(i % pitch), i32(i / pitch));
        var token: ReceiverToken;
        if all(vec2<u32>(tile) < extent) {
            let anchor = anchor_pixel(tile);
            token = load_receiver(anchor, true);
            token.feature = vec4<f32>(vec2<f32>(anchor), token.feature.zw);
        }
        tokens[i] = token;
    }
    workgroupBarrier();
    if any(id.xy >= params.resolution) {return;}
    let pixel = vec2<i32>(id.xy);
    var query: ReceiverToken;
    if dense {
        let local = id.xy % 8u + 2u;
        query = tokens[local.y * pitch + local.x];
    } else {
        query = load_receiver(pixel, false);
    }
    let phase = select(params.frame >> 2u, params.frame, dense);
    let offset = vec2<u32>(phase % span, (phase / span) % span);
    let sample_tile = min(group.xy * span + offset, extent - 1u);
    let teacher = anchor_pixel(vec2<i32>(sample_tile));
    let slot = (group.y * ((params.resolution.x + 7u) / 8u) + group.x) * 40u;
    let result = online_estimate(query, pixel, origin, all(pixel == teacher), slot);
    textureStore(skip_texture, pixel, result.skip);
    let metadata = result.valid * (online_metadata(result.bandwidth, result.shadow) + 0.5 * result.revealed);
    textureStore(reconstructed, pixel, vec4<f32>(result.rgb, metadata));
}
