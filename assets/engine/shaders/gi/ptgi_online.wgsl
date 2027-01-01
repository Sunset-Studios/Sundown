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
#include "gi/ptgi_reprojection.wgsl"

struct OnlineEstimate {
    skip: vec4<f32>,
    colors: mat3x3<f32>,
    features: vec4<f32>,
    confidence: f32,
    hidden: vec4<f32>,
    weights: vec3<f32>,
    risk: f32,
    rgb: vec3<f32>,
    valid: f32,
    shadow: f32,
};

struct OnlinePrior {
    rgb: vec3<f32>,
    count: f32,
    variance: f32,
    shadow: f32,
};

// Thin edges can flip a depth-derived normal. Permit a closer shading-plane match
// only when the bilinear footprint has failed the geometric test.
fn online_prior(query: ReceiverToken, pixel: vec2<i32>, distance: f32) -> OnlinePrior {
    var prior: OnlinePrior;
    if update_params.z == 0u {return prior;}
    let size = params.resolution;
    let motion = textureLoad(motion_texture, pixel, 0);
    let uv = coord_to_uv(pixel, size) + motion.xy * vec2<f32>(-0.5, 0.5);
    let border = 1.0 / vec2<f32>(size);
    if any(uv < -border) || any(uv >= 1.0 + border) {return prior;}
    let surface = src_receiver(pixel, size, query.normal, textureLoad(depth_texture, pixel, 0).r, query.position, depth_texture, motion_texture);
    let texel = uv * vec2<f32>(size) - 0.5;
    let fraction = fract(texel);
    let tolerance = max(0.015, distance * 0.0015);
    let look = safe_normalize(query.position - view_buffer[u32(frame_info.view_index)].view_position.xyz);
    var mass = 0.0;
    for (var i = 0u; i < 29u; i++) {
        if i == 4u {
            if mass >= 0.125 {break;}
            prior = OnlinePrior();
            mass = 0.0;
        }
        let fallback = i >= 4u;
        let offset = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let index = max(i, 4u) - 4u;
        let neighbor = vec2<i32>(i32(index % 5u), i32(index / 5u)) - 2;
        let p = select(vec2<i32>(floor(texel)) + offset, vec2<i32>(round(texel)) + neighbor, fallback);
        if any(vec2<u32>(p) >= size) {continue;}
        let sample = textureLoad(previous_color, p, 0);
        let state = textureLoad(previous_state, p, 0);
        if sample.w < 1.0 {continue;}
        let previous_normal = decode_octahedral(state.zw);
        let geometric = dot(surface.normal, previous_normal) >= 0.95;
        if !geometric && (!fallback || dot(query.normal, previous_normal) < 0.65) {continue;}
        let depth = textureLoad(previous_depth, p, 0).r;
        let delta = ptgi_previous_position(coord_to_uv(p, size), depth, bitcast<f32>(textureLoad(previous_tail, p, 0).w), u32(frame_info.view_index)) - query.position;
        let plane = select(query.normal, surface.normal, geometric);
        let grazing = abs(dot(plane, look));
        let radius = select(3.0, 8.0, geometric) / select(max(0.6, grazing), 1.0, geometric && !fallback);
        if abs(dot(delta, plane)) > tolerance || length(delta) > radius * tolerance {continue;}
        let factors = select(1.0 - fraction, fraction, offset != vec2<i32>(0));
        let displacement = vec2<f32>(p) - texel;
        let weight = select(factors.x * factors.y, 1.0 / (1.0 + dot(displacement, displacement)), fallback);
        prior.rgb = prior.rgb + weight * sample.rgb;
        prior.count = prior.count + weight * min(floor(sample.w), select(8.0, 2.0, fallback));
        prior.variance = prior.variance + weight * state.y;
        prior.shadow = prior.shadow + weight * fract(sample.w);
        mass = mass + weight;
    }
    if mass < 0.05 {return OnlinePrior();}
    prior.rgb = prior.rgb / mass;
    prior.count = clamp(prior.count / mass, 1.0, 8.0);
    prior.variance = prior.variance / mass;
    prior.shadow = prior.shadow / mass;
    return prior;
}

fn model_row(i: u32) -> vec4<f32> {
    return vec4<f32>(model[i], model[i + 1u], model[i + 2u], model[i + 3u]);
}

// Online tokens reuse feature.xy for the shared anchor since normal is already stored separately.
// A single 5-4-3 kernel predictor attends to two spatial scales and recurrent radiance.
fn online_estimate(query: ReceiverToken, pixel: vec2<i32>, origin: vec2<i32>, hold_out: bool) -> OnlineEstimate {
    var result: OnlineEstimate;
    if query.color.w <= 0.0 {return result;}
    let distance = length(view_buffer[u32(frame_info.view_index)].view_position.xyz - query.position);
    let tolerance = max(0.006, distance * 0.0008);
    let prior = online_prior(query, pixel, distance);
    let center = pixel / 2 - origin;
    var narrow = vec4<f32>(0.0);
    var wide = vec4<f32>(0.0);
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let local = center + vec2<i32>(x,y);
            let key = tokens[u32(local.y * 8 + local.x)];
            if key.color.w <= 0.0 {continue;}
            let anchor = vec2<i32>(key.feature.xy);
            if hold_out && all(anchor == pixel) {continue;}
            let delta = key.position - query.position;
            let agreement = dot(key.normal, query.normal);
            let gap = max(abs(dot(query.normal, delta)), abs(dot(key.normal, delta)));
            if agreement < 0.85 || gap > tolerance + 0.035 * length(delta) {continue;}
            let offset = vec2<f32>(anchor - pixel);
            let radius = dot(offset, offset);
            let geometry = -gap / tolerance - 12.0 * (1.0 - agreement) - abs(key.feature.w - query.feature.w);
            let color = vec4<f32>(max(key.color.rgb, vec3<f32>(0.0)), 1.0);
            narrow = narrow + color * exp(geometry - radius * 0.23);
            wide = wide + color * exp(geometry - radius * 0.042);
        }
    }
    if wide.w < 1e-8 {
        result.skip = vec4<f32>(prior.rgb, select(0.0, 0.95, prior.count > 0.0));
        return result;
    }
    let broad = wide.rgb / wide.w;
    let fine = select(broad, narrow.rgb / max(narrow.w, 1e-8), narrow.w > 1e-8);
    let scale = 0.2 + length(broad) + length(prior.rgb);
    let residual = select(0.0, length(prior.rgb - broad) / scale, prior.count > 0.0);
    let contrast = length(fine - broad) / scale;
    let support = min(wide.w / 12.0, 1.0);
    result.colors = mat3x3<f32>(fine, broad, prior.rgb);
    result.features = min(vec4<f32>(residual, contrast, sqrt(max(prior.variance, 0.0)), support), vec4<f32>(1.0));
    result.confidence = prior.count / 8.0;
    let encoder = mat4x4<f32>(model_row(0u), model_row(4u), model_row(8u), model_row(12u));
    result.hidden = tanh(encoder * result.features + model_row(16u) * result.confidence + model_row(20u));
    let scores = vec3<f32>(dot(model_row(24u), result.hidden), dot(model_row(28u), result.hidden), dot(model_row(32u), result.hidden)) + vec3<f32>(model[36], model[37], model[38]);
    let narrow_odds = ml_attention_exp(scores.x, 0.0) / 3.0;
    let temporal_odds = 2.5 * prior.count * ml_attention_exp(scores.y, 0.0);
    let fraction = narrow_odds / (1.0 + narrow_odds);
    let persistence = temporal_odds / (1.0 + temporal_odds);
    result.weights = vec3<f32>(fraction, 1.0 - fraction, persistence);
    result.risk = scores.z;
    result.valid = 1.0;
    result.shadow = prior.shadow;
    if !hold_out {
        let motion_pixels = length(textureLoad(motion_texture, pixel, 0).xy * vec2<f32>(params.resolution));
        let stability = 1.0 - smoothstep(0.018, 0.04, result.features.z);
        let refresh = stability * (1.0 - smoothstep(0.05, 0.18, residual)) * (1.0 - smoothstep(0.1, 2.0, motion_pixels)) * result.confidence;
        result.skip = vec4<f32>(prior.rgb, min(persistence, 1.0 - refresh * 0.16));
        result.rgb = mix(broad, fine, fraction);
    }
    return result;
}

// Detached targets for conditional spatial and temporal cross entropy.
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
    let narrow = mix(0.055, 0.6, agreement * (1.0 - noise));
    let evidence = clamp(dot(innovation, observed + innovation) / (noise_floor + dot(innovation, innovation)), 0.0, 1.0);
    let change = evidence * smoothstep(0.4, 0.9, length(innovation) - noise);
    let age = estimate.confidence * 8.0;
    let persistence = min(0.965, 4.0 * age / (1.0 + 4.0 * age));
    let surprise = length(observed);
    let risk = surprise / (0.08 + surprise) * (1.0 - 0.7 * agreement) * (1.0 - change);
    return vec3<f32>(narrow, persistence * (1.0 - change), risk);
}

fn online_gradient(estimate: OnlineEstimate, observation: vec4<f32>, slot: u32) {
    let valid = observation.w > 0.0 && estimate.weights.y > 0.0;
    let targets = online_targets(estimate, observation.rgb);
    let logits = vec3<f32>(estimate.weights.x, estimate.weights.z, estimate.risk) - targets;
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

// Positive integers through 2048 are exact in binary16. Reserve zero for missing predictions.
fn online_metadata(risk: f32, shadow: f32) -> f32 {
    return 1.0 + round(saturate(risk) * 31.0) + 32.0 * round(clamp(shadow * 128.0, 0.0, 63.0));
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let origin = vec2<i32>(group.xy * 4u) - 2;
    let tile = origin + vec2<i32>(i32(lane & 7u), i32(lane >> 3u));
    var token: ReceiverToken;
    if all(vec2<u32>(tile) < (params.resolution + 1u) / 2u) {
        let anchor = anchor_pixel(tile);
        token = load_receiver(anchor, true);
        token.feature = vec4<f32>(vec2<f32>(anchor), token.feature.zw);
    }
    tokens[lane] = token;
    workgroupBarrier();
    if any(id.xy >= params.resolution) {return;}
    let pixel = vec2<i32>(id.xy);
    let query = load_receiver(pixel, false);
    let result = online_estimate(query, pixel, origin, false);
    textureStore(skip_texture, pixel, result.skip);
    let metadata = result.valid * online_metadata(result.risk, result.shadow);
    textureStore(reconstructed, pixel, vec4<f32>(result.rgb, metadata));
    if lane == 0u {
        let offset = vec2<i32>(i32((params.frame >> 2u) & 3u), i32((params.frame >> 4u) & 3u));
        let sample_tile = min(vec2<i32>(group.xy * 4u) + offset, vec2<i32>((params.resolution - 1u) / 2u));
        let teacher = anchor_pixel(sample_tile);
        let held = load_receiver(teacher, true);
        let estimate = online_estimate(held, teacher, origin, true);
        let slot = (group.y * ((params.resolution.x + 7u) / 8u) + group.x) * 40u;
        online_gradient(estimate, held.color, slot);
    }
}
