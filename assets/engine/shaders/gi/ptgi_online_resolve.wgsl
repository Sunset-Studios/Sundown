#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "gi/ptgi_contact.wgsl"
#include "visibility/visibility_position_correction.wgsl"

@group(1) @binding(0) var spatial: texture_2d<f32>;
@group(1) @binding(1) var temporal: texture_2d<f32>;
@group(1) @binding(2) var history: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var resolved: texture_storage_2d<rgba16float, write>;

@group(1) @binding(4) var prediction: texture_2d<f32>;
@group(1) @binding(5) var moments: texture_2d<f32>;
@group(1) @binding(6) var depth_texture: texture_2d<f32>;
@group(1) @binding(7) var motion_texture: texture_2d<f32>;

struct OnlineTap {
    light: vec4<f32>,
    position: vec3<f32>,
    speed: f32,
    normal: vec3<f32>,
};

// An 8x8 group shares a three-pixel border to reconstruct each tap only once.
var<workgroup> tile: array<OnlineTap, 196>;

// Limit one-frame excursions while new receivers have little independent evidence.
fn online_blend(current: vec4<f32>, prior: vec4<f32>) -> vec3<f32> {
    let persistence = clamp(prior.w, 0.0, 0.965);
    if persistence == 0.0 || current.w <= 0.0 {return current.rgb;}
    let innovation = (current.rgb - prior.rgb) * (1.0 - persistence);
    let limit = 0.09 * (0.2 + length(prior.rgb));
    let robust = min(1.0, limit / max(length(innovation), 1e-5));
    return prior.rgb + innovation * mix(robust, 1.0, smoothstep(2.0, 4.0, current.w));
}

fn online_tap(pixel: vec2<i32>, size: vec2<u32>, view: u32) -> OnlineTap {
    var tap: OnlineTap;
    if any(vec2<u32>(pixel) >= size) {return tap;}
    let current = textureLoad(spatial, pixel, 0);
    if current.w <= 0.0 {return tap;}
    let motion = textureLoad(motion_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    tap.position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, motion.z, view);
    tap.speed = length(motion.xy * vec2<f32>(size) * 0.5);
    let prior = textureLoad(temporal, pixel, 0);
    tap.normal = decode_octahedral(textureLoad(moments, pixel, 0).zw);
    tap.light = vec4<f32>(online_blend(current, prior), current.w);
    return tap;
}

// Same-plane taps supply light. Facing surfaces supply only a local occlusion estimate.
fn online_spatial(index: i32, view: u32, risk: f32) -> vec4<f32> {
    let center = tile[index];
    let current = center.light;
    if current.w <= 0.0 {return vec4<f32>(0.0);}
    let position = center.position;
    let normal = center.normal;
    let tolerance = max(0.01, length(position - view_buffer[view].view_position.xyz) * 0.001);
    var horizon = 0.0;
    let intensity = length(current.rgb);
    var contact_plane = 0.0;
    let young = 1.0 - smoothstep(1.0, 4.0, current.w);
    var total = vec4<f32>(current.rgb, 1.0);
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            if x == 0 && y == 0 {continue;}
            let offset = vec2<i32>(x, y);
            let tap = select(offset, offset + sign(offset), abs(offset) == vec2<i32>(2));
            let neighbor = tile[index + tap.x + 14 * tap.y];
            let sample = neighbor.light;
            if sample.w <= 0.0 {continue;}
            let n = neighbor.normal;
            let delta = neighbor.position - position;
            let distance = max(length(delta), 1e-5);
            let elevation = dot(normal, delta);
            let radius = f32(tap.x * tap.x + tap.y * tap.y);
            if dot(n, normal) < 0.97 {
                let facing = saturate(-dot(n, delta) / distance);
                let proximity = 1.0 - smoothstep(3.0, 15.0, distance / tolerance);
                let corner = sqrt(saturate(elevation / distance) * facing);
                let separation = -dot(n, delta);
                let facing_planes = saturate(1.0 - abs(dot(normal, n)));
                let plane_support = smoothstep(0.0, tolerance, elevation) * smoothstep(0.0, 0.3 * tolerance, separation);
                let footprint = 1.0 - smoothstep(0.0, 7.0 * tolerance, separation);
                let blocked = saturate((intensity - length(sample.rgb)) / (0.215 + intensity));
                contact_plane = max(contact_plane, plane_support * facing_planes * footprint * proximity * blocked);
                horizon = max(horizon, corner * proximity * (1.0 - smoothstep(1.0, 14.0, radius)));
                continue;
            }
            if abs(elevation) > tolerance || distance > 16.0 * tolerance {continue;}
            let radial = 1.0 / (1.0 + mix(0.08, 0.01, young) * radius);
            let reliability = sample.w / current.w;
            total = total + radial * vec4<f32>(sample.rgb, 1.0) * min(16.0, reliability * mix(1.0, sqrt(reliability), young));
        }
    }
    let gain = mix(clamp(1.8 * risk, 0.65, 0.82), 1.0, young);
    let occlusion = mix(0.29, 0.14, smoothstep(1.5, 9.0, center.speed));
    let dim_boost = (0.05 + 0.015 * smoothstep(14.0, 42.0, center.speed)) / (1.0 + intensity * 3.0);
    let contact = 1.0 - (occlusion + dim_boost) * min(horizon, 0.45) - 0.39 * contact_plane;
    return vec4<f32>(mix(current.rgb, total.rgb / total.w, gain), contact);
}

// Store occlusion in the fractional part of the integer history age. Keep radiance independent.
fn online_shadow(current: f32, previous: f32, persistence: f32, age: f32) -> f32 {
    if age <= 0.0 {return 0.0;}
    let confidence = smoothstep(1.0, 3.0, age);
    let agreement = 1.0 - smoothstep(0.03, 0.15, abs(current - previous));
    let response = mix(0.035, 0.065 + 0.14 * agreement, confidence);
    let initial = current * (0.3 + 0.7 * confidence);
    return select(initial, mix(previous, current, response), persistence > 0.0);
}

// Require a consistent direction over a wide footprint before releasing temporal inertia.
fn online_change(pixel: vec2<i32>, size: vec2<u32>) -> f32 {
    var evidence = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if abs(x) + abs(y) == 1 {continue;}
            let p = pixel + vec2<i32>(x, y) * 12;
            if any(vec2<u32>(p) >= size) {continue;}
            let current = textureLoad(spatial, p, 0);
            let prior = textureLoad(temporal, p, 0);
            let a = length(current.rgb);
            let b = length(prior.rgb);
            let delta = (a - b) / (0.2 + a + b);
            evidence = evidence + select(0.0, sign(delta) * smoothstep(0.045, 0.15, abs(delta)), current.w >= 4.0 && prior.w > 0.0);
        }
    }
    return evidence / 5.0;
}

// Seed young histories with filtered light. Keep contact darkening out of recurrent color.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(spatial);
    let view = u32(frame_info.view_index);
    let origin = vec2<i32>(id.xy / 8u * 8u) - 3;
    for (var i = lane; i < 196u; i = i + 64u) {
        tile[i] = online_tap(origin + vec2<i32>(i32(i % 14u), i32(i / 14u)), size, view);
    }
    workgroupBarrier();
    if any(id.xy >= size) {return;}
    let pixel = vec2<i32>(id.xy);
    let index = i32(lane % 8u + (lane / 8u) * 14u) + 45;
    let result = tile[index].light;
    let metadata = textureLoad(prediction, pixel, 0).w;
    let guided = metadata > 0.0 && metadata < 1.0;
    let revealed = metadata >= 1.0 && fract(metadata) > 0.0;
    let code = u32(max(metadata - 1.0, 0.0));
    let signals = ptgi_contact_unpack(metadata);
    let risk = select(f32(code & 31u) / 31.0, ptgi_contact_width(signals), guided);
    let previous_shadow = select(f32(code >> 5u) / 128.0, signals.z, guided);
    let filtered = online_spatial(index, view, risk);
    let previous = textureLoad(temporal, pixel, 0);
    let uncertainty = select(0.0, risk, revealed);
    let attenuation = (1.0 - filtered.w) * (1.0 - 0.45 * uncertainty * smoothstep(3.0, 15.0, tile[index].speed));
    let confirmed = min(0.5, signals.x * signals.y) * smoothstep(1.5, 3.0, result.w) * (1.0 - 0.7 * smoothstep(4.0, 20.0, tile[index].speed));
    let support = smoothstep(0.015, 0.12, previous_shadow);
    let geometric = attenuation * (1.0 + 0.10 * support);
    let persistent = confirmed * (1.0 + 0.30 * support);
    let contact = min(0.49, geometric + persistent * (1.0 - geometric));
    let estimate = online_shadow(select(attenuation, contact, guided), previous_shadow, previous.w, result.w);
    let settled = smoothstep(2.0, 4.0, result.w);
    let shadow = select(estimate, mix(previous_shadow, estimate, 0.12 + 0.88 * settled), guided && previous.w > 0.0);
    let young = 1.0 - smoothstep(1.0, 3.0, result.w);
    let trust = min(previous.w, 0.5) * (1.0 - smoothstep(1.0, 4.0, result.w));
    let current = textureLoad(spatial, pixel, 0);
    let evidence = online_change(pixel, size);
    let direction = sign(length(current.rgb) - length(previous.rgb));
    let motion_penalty = 0.76 * smoothstep(0.0, 2.3, tile[index].speed);
    let agreement = smoothstep(0.42, 0.76, evidence * direction - motion_penalty);
    let change = select(0.0, agreement * smoothstep(2.0, 4.0, result.w), previous.w > 0.0);
    let candidate = mix(filtered.rgb, result.rgb, trust);
    let startup_limit = select(0.025, 0.0035, guided);
    let deviation = candidate - previous.rgb;
    let limit = 0.135 * (0.2 + length(previous.rgb));
    let fast = smoothstep(14.0, 42.0, tile[index].speed);
    let ratio = limit / max(length(deviation), 1e-5);
    let clipped = previous.rgb + deviation * min(1.0, mix(startup_limit, select(0.009, 0.004, guided), fast) * ratio);
    let moving = smoothstep(0.25, 2.5, tile[index].speed);
    let confidence = moving * smoothstep(2.0, 4.0, result.w) * smoothstep(0.4, 0.8, previous.w);
    let stable = previous.rgb + deviation * min(1.0, mix(select(0.030, 0.026, guided), select(0.0045, 0.003, guided), smoothstep(6.0, 15.0, tile[index].speed)) * ratio);
    let startup = select(0.0, 1.0 - smoothstep(3.0, 4.0, result.w), previous.w > 0.0);
    let smoothed = mix(stable, candidate, min(select(0.26, 0.23, guided) * smoothstep(0.1, 1.3, length(previous.rgb)), 0.12 * ratio));
    let steady = mix(mix(candidate, clipped, startup), mix(smoothed, stable, fast), confidence);
    let step = current.rgb - previous.rgb;
    let responsive = previous.rgb + step * min(0.8, limit / max(length(step), 1e-5));
    let exposed = 1.0 - smoothstep(0.0, 0.04, attenuation + previous_shadow);
    let disagreement = smoothstep(0.1, 0.9, length(deviation) / limit);
    let reveal = select(0.0, young * young * 0.85 * exposed * disagreement, guided && previous.w > 0.0);
    let repaired = mix(steady, filtered.rgb, reveal);
    let light = mix(repaired, responsive, change);
    let seed = mix(result, vec4<f32>(light, result.w), max(confidence, max(change, mix(0.87, 1.0, young))));
    let packed_tail = pack2x16float(vec2<f32>(seed.z, seed.w + shadow));
    let rounded = vec4<f32>(unpack2x16float(pack2x16float(seed.xy)), unpack2x16float(packed_tail));
    textureStore(history, pixel, rounded);
    textureStore(resolved, pixel, vec4<f32>(light * (1.0 - shadow), result.w));
}
