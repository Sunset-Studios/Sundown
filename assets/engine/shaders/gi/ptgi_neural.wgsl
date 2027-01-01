#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"
#include "gi/ptgi_reprojection.wgsl"

@group(1) @binding(0) var<uniform> params: vec4<u32>;
@group(1) @binding(1) var filtered: texture_2d<f32>;
@group(1) @binding(2) var history: texture_2d<f32>;
@group(1) @binding(3) var moments: texture_2d<f32>;
@group(1) @binding(4) var previous_moments: texture_2d<f32>;
@group(1) @binding(5) var depth_texture: texture_2d<f32>;
@group(1) @binding(6) var previous_depth: texture_2d<f32>;
@group(1) @binding(7) var motion_texture: texture_2d<f32>;
@group(1) @binding(8) var previous_tail: texture_2d<u32>;
@group(1) @binding(9) var next_history: texture_storage_2d<rgba16float, write>;
@group(1) @binding(10) var resolved: texture_storage_2d<rgba16float, write>;

// Dense rows from tools/experiments/ptgi_train_gate.js, transposed for WGSL.
fn ptgi_history_response(features: vec4<f32>) -> f32 {
    let projection = mat4x4<f32>(
        vec4<f32>(1.3549330, -2.8037381, 4.7210264, 0.9371545),
        vec4<f32>(-0.6897175, 0.5327131, -1.1620818, -1.6106817),
        vec4<f32>(-0.1231655, 0.0419589, 0.3788075, -0.1338956),
        vec4<f32>(-2.6480484, 0.5411466, 0.6388892, -0.2570803));
    let hidden = tanh(projection * features + vec4<f32>(-0.4013399, 0.3181537, -0.2106008, -0.4698373));
    let score = dot(hidden, vec4<f32>(1.1217113, -1.4166647, 1.9277593, 1.9137613)) - 0.5542709;
    return 1.0 / (1.0 + exp(-score));
}

// Young histories borrow support only from nearby coplanar receivers.
fn ptgi_startup(pixel: vec2<i32>, size: vec2<u32>, center: vec4<f32>, position: vec3<f32>, normal: vec3<f32>, tolerance: f32, view: u32) -> vec3<f32> {
    var total = vec4<f32>(center.rgb, 1.0);
    for (var y = -2; y <= 2; y   += 2) {
        for (var x = -2; x <= 2; x   += 2) {
            let p = pixel + vec2<i32>(x, y);
            if any(vec2<u32>(p) >= size) || (x == 0 && y == 0) { continue; }
            let sample = textureLoad(filtered, p, 0);
            let n = decode_octahedral(textureLoad(moments, p, 0).zw);
            if sample.w <= 0.0 || dot(n, normal) < 0.97 { continue; }
            let depth = textureLoad(depth_texture, p, 0).r;
            let correction = textureLoad(motion_texture, p, 0).z;
            let delta = visibility_reconstruct_corrected_position(coord_to_uv(p, size), depth, correction, view) - position;
            if abs(dot(normal, delta)) > tolerance || length(delta) > 10.0 * tolerance { continue; }
            let weight = min(sample.w / center.w, 2.0);
            total   += vec4<f32>(sample.rgb, 1.0) * weight;
        }
    }
    return mix(total.rgb / total.w, center.rgb, (center.w - 1.0) / 3.0);
}

fn ptgi_resolve(pixel: vec2<i32>, size: vec2<u32>, center: vec4<f32>) -> vec3<f32> {
    var current = center;
    if params.x == 0u || current.w <= 0.0 {return current.rgb;}
    let motion = textureLoad(motion_texture,pixel,0);
    let uv = coord_to_uv(pixel,size);
    let previous_uv = uv + motion.xy * vec2<f32>(-0.5,0.5);

    let view = u32(frame_info.view_index);
    let position = visibility_reconstruct_corrected_position(uv,textureLoad(depth_texture,pixel,0).r,motion.z,view);
    let stats = textureLoad(moments,pixel,0);
    let normal = decode_octahedral(stats.zw);
    let tolerance = max(0.015,length(position - view_buffer[view].view_position.xyz) * 0.0015);
    if current.w < 4.0 {
        current = vec4<f32>(ptgi_startup(pixel, size, center, position, normal, tolerance, view), center.w);
    }
    if any(previous_uv < vec2<f32>(0.0)) || any(previous_uv >= vec2<f32>(1.0)) { return current.rgb; }
    let texel = previous_uv * vec2<f32>(size) - 0.5;
    let fraction = fract(texel);
    let scale = 0.12 + length(current.rgb) * 0.57735;
    var coverage = 0.0;
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let offset = vec2<i32>(i32(i & 1u),i32(i >> 1u));
        let p = vec2<i32>(floor(texel)) + offset;
        if any(vec2<u32>(p) >= size) {continue;}
        let prior = textureLoad(history,p,0);
        let depth = textureLoad(previous_depth,p,0).r;
        if prior.w <= 0.0 || depth >= 1.0 || dot(normal,decode_octahedral(textureLoad(previous_moments,p,0).zw)) < 0.95 {continue;}
        let correction = bitcast<f32>(textureLoad(previous_tail,p,0).w);
        let delta = ptgi_previous_position(coord_to_uv(p,size),depth,correction,view) - position;
        if abs(dot(delta,normal)) > tolerance || length(delta) > 8.0 * tolerance {continue;}
        let weights = select(1.0 - fraction,fraction,offset != vec2<i32>(0));
        let distance = (current.rgb - prior.rgb) / scale;
        let weight = weights.x * weights.y;
        coverage   += weight;
        sum   += vec4<f32>(prior.rgb, 1.0) * weight / (1.0 + 12.0 * dot(distance, distance));
    }
    if coverage < 0.125 { return current.rgb; }
    let prior = sum.rgb / sum.w;

    let residual = length(current.rgb - prior) * 0.57735 / scale;
    var detail = vec3<f32>(0.0);
    var edge = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let direction = select(-1,1,i >= 2u);
        let p = pixel + select(vec2<i32>(direction,0),vec2<i32>(0,direction),(i & 1u) == 1u);
        if any(vec2<u32>(p) >= size) {continue;}
        let difference = (current.rgb - textureLoad(filtered, p, 0).rgb) / scale;
        detail   += difference * 0.25;
        edge = max(edge, length(difference) * 0.57735);
    }
    let noise = sqrt(max(stats.y,0.0)) * 0.693147 * exp2(stats.x) / scale;
    let startup = 1.0 - min(current.w / 8.0,1.0);
    let alignment = dot(detail, current.rgb - prior) / (3.0 * scale * (residual + 0.005));
    let features = clamp(vec4<f32>(residual, noise, edge, alignment), vec4<f32>(-1.0), vec4<f32>(1.0));
    let gain = ptgi_history_response(features);
    let stable = gain * mix(0.35, 1.0, smoothstep(0.1, 0.8, gain));
    let confidence = 1.0 - 0.8 * startup;
    let response = max(stable * confidence, max(0.055, 0.18 * startup));
    return mix(prior,current.rgb,response);
}

@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(filtered);
    if any(id.xy >= size) {return;}
    let pixel = vec2<i32>(id.xy);
    let current = textureLoad(filtered,pixel,0);
    let result = vec4<f32>(ptgi_resolve(pixel,size,current),current.w);
    let rounded = vec4<f32>(unpack2x16float(pack2x16float(result.xy)), unpack2x16float(pack2x16float(result.zw)));
    textureStore(next_history,pixel,rounded);
    textureStore(resolved,pixel,result);
}
