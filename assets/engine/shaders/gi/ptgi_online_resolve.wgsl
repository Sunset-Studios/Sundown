#include "common.wgsl"
#include "gi/gi_common.wgsl"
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

// An 8x8 group shares a four-pixel border to reconstruct each tap only once.
var<workgroup> tile: array<OnlineTap, 256>;

// Limit one-frame excursions while new receivers have little independent evidence.
fn online_blend(current: vec4<f32>, prior: vec4<f32>) -> vec3<f32> {
    let persistence = clamp(prior.w, 0.0, 0.965);
    if persistence == 0.0 || current.w <= 0.0 {return current.rgb;}
    let innovation = (current.rgb - prior.rgb) * (1.0 - persistence);
    let limit = 0.22 * (0.2 + length(prior.rgb));
    let robust = min(1.0, limit / max(length(innovation), 1e-5));
    return prior.rgb + innovation * mix(robust, 1.0, smoothstep(2.0, 6.0, current.w));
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
    tap.normal = decode_octahedral(textureLoad(moments, pixel, 0).zw);
    tap.light = vec4<f32>(online_blend(current, textureLoad(temporal, pixel, 0)), current.w);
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
    let young = 1.0 - smoothstep(1.0, 6.0, current.w);
    var total = vec4<f32>(current.rgb, 1.0);
    for (var y = -4; y <= 4; y = y + 2) {
        for (var x = -4; x <= 4; x = x + 2) {
            let offset = vec2<i32>(x, y);
            let near = abs(x) == 4 && abs(y) == 4;
            let tap = select(offset, offset / 4, near);
            if x == 0 && y == 0 {continue;}
            let neighbor = tile[index + tap.x + 16 * tap.y];
            let sample = neighbor.light;
            if sample.w <= 0.0 {continue;}
            let n = neighbor.normal;
            let delta = neighbor.position - position;
            let distance = max(length(delta), 1e-5);
            let elevation = dot(normal, delta);
            let radius = f32(tap.x * tap.x + tap.y * tap.y);
            if dot(n, normal) < 0.97 {
                let facing = saturate(-dot(n, delta) / distance);
                let proximity = 1.0 - smoothstep(2.0, 9.0, distance / tolerance);
                let corner = sqrt(saturate(elevation / distance) * facing);
                horizon = max(horizon, corner * proximity * (1.0 - smoothstep(2.0, 18.0, radius)));
                continue;
            }
            if abs(elevation) > tolerance || distance > 16.0 * tolerance {continue;}
            let radial = 1.0 / (1.0 + mix(0.08, 0.01, young) * radius);
            let reliability = sample.w / current.w;
            total = total + radial * vec4<f32>(sample.rgb, 1.0) * min(16.0, reliability * mix(1.0, sqrt(reliability), young));
        }
    }
    let gain = mix(min(0.82, 1.8 * risk), 1.0, young);
    let contact = 1.0 - mix(0.34, 0.035, smoothstep(0.0, 0.9, center.speed)) * horizon;
    return vec4<f32>(mix(current.rgb, total.rgb / total.w, gain), contact);
}

// Seed young histories with filtered light. Keep contact darkening out of recurrent color.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(spatial);
    let view = u32(frame_info.view_index);
    let origin = vec2<i32>(id.xy / 8u * 8u) - 4;
    for (var i = lane; i < 256u; i = i + 64u) {
        tile[i] = online_tap(origin + vec2<i32>(i32(i % 16u), i32(i / 16u)), size, view);
    }
    workgroupBarrier();
    if any(id.xy >= size) {return;}
    let pixel = vec2<i32>(id.xy);
    let index = i32(lane % 8u + (lane / 8u) * 16u) + 68;
    let result = tile[index].light;
    let risk = max(textureLoad(prediction, pixel, 0).w - 1.0, 0.0);
    let filtered = online_spatial(index, view, risk);
    let seed = mix(result, vec4<f32>(filtered.rgb, result.w), 0.9 * (1.0 - smoothstep(1.0, 5.0, result.w)));
    let rounded = vec4<f32>(unpack2x16float(pack2x16float(seed.xy)), unpack2x16float(pack2x16float(seed.zw)));
    textureStore(history, pixel, rounded);
    textureStore(resolved, pixel, vec4<f32>(filtered.rgb * filtered.w, result.w));
}
