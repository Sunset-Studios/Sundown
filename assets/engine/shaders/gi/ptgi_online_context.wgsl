#include "common.wgsl"
#include "gi/gi_common.wgsl"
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
    position: vec3<f32>,
    correction: vec3<f32>,
};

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
    key.normal = decode_octahedral(textureLoad(moments, pixel, 0).zw);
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

// At full rate the third head predicts width directly. Widen fresh receivers until the history matures.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(estimates);
    let pixel = vec2<i32>(id.xy);
    let dense = history_params.w != 0u;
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
            pooled = pooled + vec4<f32>(tap.light.rgb * tap.light.w, tap.light.w);
        }
        key.light = vec4<f32>(pooled.rgb / max(1.0, pooled.w), pooled.w * 0.5);
        if key.light.w > 0.0 {
            let prior = textureLoad(reprojected, p, 0);
            key.correction = (prior.rgb - key.light.rgb) * smoothstep(0.50, 0.82, prior.w);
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
    let code = u32(max(textureLoad(prediction, pixel, 0).w - 1.0, 0.0));
    let risk = f32(code & 31u) / 31.0;
    let young = 1.0 - smoothstep(1.0, 4.0, query.light.w);
    let learned_width = mix(3.2, 11.5, risk);
    let width = select(mix(12.0, 16.0, max(risk, young)), mix(learned_width, 13.0, young), dense);
    let tolerance = max(0.009, length(query.position - view_buffer[view].view_position.xyz) * 0.0009);
    let extent = select(4, 3, dense && query.light.w >= 4.0);
    let base = (pixel + (spacing - 1) / 2) / spacing - extent;
    var axis = vec2<f32>(0.0);
    if dense {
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
            let stability = mix(1.0, key.light.w, young);
            let weight = stability * radial * radial / (1.0 + gap / tolerance + 16.0 * (1.0 - alignment));
            let value = key.light.rgb + young * key.correction;
            total = total + vec4<f32>(value, 1.0) * (weight * key.light.w * 0.125);
        }
    }
    textureStore(context_output, pixel, vec4<f32>(context_light(query.light, total, risk), query.light.w));
}
