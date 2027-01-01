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

struct ContextKey {
    light: vec4<f32>,
    normal: vec3<f32>,
    position: vec3<f32>,
    correction: vec3<f32>,
};

// A global lattice keeps adjacent groups on the same receiver samples.
var<workgroup> keys: array<ContextKey, 100>;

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

// Use the online noise prediction and valid sample count to set the attention footprint.
@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(estimates);
    let pixel = vec2<i32>(id.xy);
    let origin = vec2<i32>(id.xy / 8u * 8u) / 5 - 4;
    let view = u32(frame_info.view_index);
    for (var i = lane; i < 100u; i = i + 64u) {
        let cell = origin + vec2<i32>(i32(i % 10u), i32(i / 10u));
        let p = cell * 5 + 2;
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
            key.correction = (prior.rgb - key.light.rgb) * smoothstep(0.65, 0.92, prior.w);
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
    let young = 1.0 - smoothstep(1.0, 7.0, query.light.w);
    let width = mix(7.0, 15.0, max(risk, young));
    let tolerance = max(0.009, length(query.position - view_buffer[view].view_position.xyz) * 0.0009);
    let base = (pixel + 2) / 5 - 4;
    var total = vec4<f32>(query.light.rgb, 1.0) * max(0.125, query.light.w * 0.125);
    for (var y = 0; y < 8; y++) {
        for (var x = 0; x < 8; x++) {
            let cell = base + vec2<i32>(x, y);
            let local = cell - origin;
            let key = keys[local.y * 10 + local.x];
            if key.light.w <= 0.0 {continue;}
            let alignment = dot(key.normal, query.normal);
            let delta = key.position - query.position;
            let gap = max(abs(dot(query.normal, delta)), abs(dot(key.normal, delta)));
            if alignment < 0.92 || gap > tolerance + 0.04 * length(delta) {continue;}
            let offset = vec2<f32>(cell * 5 + 2 - pixel);
            let radial = saturate(1.0 - dot(offset, offset) / (width * width * 3.5));
            let weight = radial * radial / (1.0 + gap / tolerance + 16.0 * (1.0 - alignment));
            let value = key.light.rgb + young * key.correction;
            total = total + vec4<f32>(value, 1.0) * (weight * key.light.w * 0.125);
        }
    }
    textureStore(context_output, pixel, vec4<f32>(total.rgb / total.w, query.light.w));
}
