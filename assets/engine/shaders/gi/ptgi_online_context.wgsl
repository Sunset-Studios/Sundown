#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "gi/ptgi_contact.wgsl"
#include "visibility/visibility_position_correction.wgsl"

@group(1) @binding(0) var estimates: texture_2d<f32>;
@group(1) @binding(1) var moments: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var motion_texture: texture_2d<f32>;
@group(1) @binding(4) var prediction: texture_2d<f32>;
@group(1) @binding(5) var reprojected: texture_2d<f32>;
@group(1) @binding(6) var context_output: texture_storage_2d<rgba16float, write>;

@group(1) @binding(7) var<uniform> history_params: vec4<u32>;

struct ContextKey {
    light: vec4<f32>,
    normal: vec3<f32>,
    occlusion: f32,
    position: vec3<f32>,
    reliability: f32,
    correction: vec3<f32>,
};

// Match the stabilized visibility of both receivers before sharing illumination.
// The occlusion field uses the padding after the three-component normal.
fn context_visibility(a: f32, b: f32) -> f32 {
    let delta = a - b;
    return 1.0 / (1.0 + 110.0 * delta * delta);
}

// Reserve the repair pool for mature, low-variance histories with a valid reprojection.
fn context_reliability(age: f32, variance: f32) -> f32 {
    return smoothstep(2.0, 4.0, age) * (1.0 - smoothstep(0.012, 0.12, variance));
}

// Bias the existing gather toward matching histories without a second reduction.
// A receiver with no reliable donors keeps its geometry-filtered estimate.
fn context_repair(young: f32, reliability: f32, agreement: f32) -> f32 {
    return 1.0 + 1.25 * young * reliability * agreement;
}

// A global lattice keeps adjacent groups on the same receiver samples.
var<workgroup> keys: array<ContextKey, 121>;

// The axis length falls to zero on uniform surfaces. The learned width controls
// eccentricity, with extra support along the edge to limit noise.
fn context_axis(query: ContextKey, index: i32, pitch: i32, width: f32, maturity: f32) -> vec2<f32> {
    var probes = vec4<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let delta = select(1, pitch, i >= 2) * select(-1, 1, (i & 1) == 1);
        let key = keys[index + delta];
        let light = length(key.light.rgb);
        let same = key.light.w > 0.0 && dot(query.normal, key.normal) >= 0.92;
        probes[i] = select(-1.0, log2(1.0 + light) * 0.5, same);
    }
    let slope = probes.yw - probes.xz;
    let aspect = 1.0 - smoothstep(3.5, 11.0, width);
    return slope * (maturity * (1.0 + 1.0 * aspect) * inverseSqrt(0.06 + dot(slope, slope)));
}

fn context_key(pixel: vec2<i32>, size: vec2<u32>, view: u32) -> ContextKey {
    var key: ContextKey;
    if any(vec2<u32>(pixel) >= size) {return key;}
    key.light = textureLoad(estimates, pixel, 0);
    if key.light.w <= 0.0 {return key;}
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let correction = textureLoad(motion_texture, pixel, 0).z;
    key.position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, correction, view);
    let state = textureLoad(moments, pixel, 0);
    key.normal = decode_octahedral(state.zw);
    if history_params.w == 3u && state.x > 0.0 && state.x < 1.0 {
        let visibility = ptgi_contact_unpack(state.x);
        key.reliability = context_reliability(key.light.w, state.y);
        key.occlusion = max(visibility.z, visibility.x * visibility.y * smoothstep(1.0, 3.0, key.light.w));
    }
    return key;
}

// Restore bounded shadow detail only when the receiver and its neighborhood have enough samples.
fn context_light(measured: vec4<f32>, total: vec4<f32>, risk: f32) -> vec3<f32> {
    let broad = total.rgb / total.w;
    let deficit = saturate((length(broad) - length(measured.rgb)) / (0.2 + length(broad)));
    let supported = smoothstep(2.0, 4.0, measured.w) * smoothstep(1.0, 5.0, total.w);
    let detail = 1.0 - smoothstep(0.18, 0.76, risk);
    let correction = mix(0.08, 0.48, detail) * smoothstep(0.32, 0.8, deficit) * supported;
    return broad * (1.0 - correction);
}

// A half-integer tags predicted uncertainty for receivers without a valid reprojection.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(estimates);
    let pixel = vec2<i32>(id.xy);
    let variance_guided = history_params.w >= 2u;
    let dense = history_params.w == 1u;
    let spacing = select(5, 4, dense);
    let pitch = select(10u, 11u, dense);
    let origin = vec2<i32>(id.xy / 8u * 8u) / spacing - 4;
    let view = u32(frame_info.view_index);
    for (var i = lane; i < pitch * pitch; i = i + 64u) {
        let cell = origin + vec2<i32>(i32(i % pitch), i32(i / pitch));
        let p = cell * spacing + spacing / 2;
        var key = context_key(p, size, view);
        var pooled = vec4<f32>(key.light.rgb * key.light.w, key.light.w);
        let radius = max(0.008, length(key.position - view_buffer[view].view_position.xyz) * 0.0008);
        let tap = context_key(p - vec2<i32>(1), size, view);
        if tap.light.w > 0.0 && dot(tap.normal, key.normal) >= 0.95 && abs(dot(tap.position - key.position, key.normal)) <= radius {
            let weight = tap.light.w * context_visibility(key.occlusion, tap.occlusion);
            pooled = pooled + vec4<f32>(tap.light.rgb * weight, weight);
        }
        key.light = vec4<f32>(pooled.rgb / max(1.0, pooled.w), pooled.w * 0.5);
        if key.light.w > 0.0 {
            let prior = textureLoad(reprojected, p, 0);
            key.reliability = key.reliability * smoothstep(0.80, 0.94, prior.w);
            let correction = prior.rgb - key.light.rgb;
            let limit = 0.08 + 0.35 * length(key.light.rgb);
            let guard = min(1.0, limit / max(1e-5, length(correction)));
            let trust = select(1.0, mix(guard, 1.0, key.reliability), history_params.w == 3u);
            key.correction = correction * (trust * smoothstep(0.50, 0.82, prior.w));
        }
        keys[i] = key;
    }
    workgroupBarrier();
    if any(id.xy >= size) {return;}
    let query = context_key(pixel, size, view);
    if query.light.w <= 0.0 {
        textureStore(context_output, pixel, vec4<f32>(0.0));
        return;
    }
    let metadata = textureLoad(prediction, pixel, 0).w;
    let guided = metadata > 0.0 && metadata < 1.0;
    let revealed = metadata >= 1.0 && fract(metadata) > 0.0;
    let code = u32(max(metadata - 1.0, 0.0));
    let signals = ptgi_contact_unpack(metadata);
    let risk = select(f32(code & 31u) / 31.0, ptgi_contact_width(signals), guided);
    let young = 1.0 - smoothstep(1.0, 4.0, query.light.w);
    let learned_width = mix(3.2, 11.5, risk);
    let uncertainty = select(0.0, risk, revealed);
    let initial_width = select(13.0, mix(11.0, 18.0, uncertainty), revealed);
    var sparse_width = mix(12.0, 16.0, max(risk, young));
    if variance_guided {
        let speed = length(textureLoad(motion_texture, pixel, 0).xy * vec2<f32>(size) * 0.5);
        let moving = smoothstep(1.5, 5.0, speed);
        let mature = mix(5.0, mix(12.0, 16.0, moving), risk);
        let initial = select(mix(11.5, 18.0, moving), mix(16.0, 23.0, moving), guided);
        sparse_width = mix(mature, initial, young);
    }
    let width = select(sparse_width, mix(learned_width, initial_width, young), dense);
    let tolerance = max(0.009, length(query.position - view_buffer[view].view_position.xyz) * 0.0009);
    let extent = select(4, 3, dense && query.light.w >= 4.0);
    let base = (pixel + (spacing - 1) / 2) / spacing - extent;
    var axis = vec2<f32>(0.0);
    if dense || variance_guided {
        let middle = base + extent - origin;
        axis = context_axis(query, middle.y * i32(pitch) + middle.x, i32(pitch), width, 1.0 - young);
    }
    let along = 1.0 - 0.45 * saturate(dot(axis, axis));
    var total = vec4<f32>(query.light.rgb, 1.0) * max(0.125, query.light.w * 0.05);
    for (var y = 0; y < 2 * extent; y++) {
        for (var x = 0; x < 2 * extent; x++) {
            let cell = base + vec2<i32>(x, y);
            let local = cell - origin;
            let key = keys[local.y * i32(pitch) + local.x];
            if key.light.w <= 0.0 {continue;}
            let alignment = dot(key.normal, query.normal);
            let delta = key.position - query.position;
            let gap = max(abs(dot(query.normal, delta)), abs(dot(key.normal, delta)));
            if alignment < 0.92 || gap > tolerance + 0.04 * length(delta) {continue;}
            let offset = vec2<f32>(cell * spacing + spacing / 2 - pixel);
            let across = dot(offset, axis);
            let metric = dot(offset, offset) * along + across * across;
            let radial = saturate(1.0 - metric / (width * width * 3.5));
            let stability = mix(1.0, key.light.w, young) * (1.0 + uncertainty * smoothstep(1.0, 4.0, key.light.w));
            let agreement = context_visibility(query.occlusion, key.occlusion);
            let visibility = mix(agreement, 1.0, young);
            let repair = context_repair(young, key.reliability, agreement);
            let weight = stability * visibility * repair * radial * radial / (1.0 + gap / tolerance + 16.0 * (1.0 - alignment));
            let compatible = select(1.0, mix(0.75, 1.0, agreement), guided);
            let value = key.light.rgb + (young * compatible) * key.correction;
            total = total + vec4<f32>(value, 1.0) * (weight * key.light.w * 0.125);
        }
    }
    var light = context_light(query.light, total, risk);
    if variance_guided {
        let deviation = textureLoad(moments, pixel, 0).y;
        let support = smoothstep(2.0, 4.0, query.light.w) * (1.0 - smoothstep(0.005, 0.06, deviation));
        let deficit = (length(light) - length(query.light.rgb)) / (0.2 + length(light));
        light = light * (1.0 - select(0.5, 0.35, guided) * support * smoothstep(0.28, 0.78, deficit));
    }
    textureStore(context_output, pixel, vec4<f32>(light, query.light.w));
}
