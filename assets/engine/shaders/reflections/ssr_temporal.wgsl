#include "common.wgsl"

@group(1) @binding(0) var resolve_texture: texture_2d<f32>;
@group(1) @binding(1) var history_texture_prev: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var smra_texture: texture_2d<f32>;
@group(1) @binding(4) var normal_texture: texture_2d<f32>;
@group(1) @binding(5) var prev_normal_texture: texture_2d<f32>;
@group(1) @binding(6) var depth_texture: texture_2d<f32>;
@group(1) @binding(7) var prev_depth_texture: texture_2d<f32>;
@group(1) @binding(8) var out_temporal: texture_storage_2d<rgba16float, write>;

// Bilinear taps combine adjacent weights of a separable 5x5 kernel.
// Alpha tracks receiver strength even on stochastic misses. Use it to filter
// across ray outcomes without smoothing across changes in reflectivity.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = vec2<u32>(u32(frame_info.resolution.x), u32(frame_info.resolution.y));
    if gid.x >= resolution.x || gid.y >= resolution.y {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(resolution.x), f32(resolution.y));

    let current = textureLoad(resolve_texture, coord, 0);
    if current.a == 0.0 {
        textureStore(out_temporal, coord, vec4<f32>(0.0));
        return;
    }

    let roughness = textureLoad(smra_texture, coord, 0).g;
    let blur = smoothstep(0.01, 0.25, roughness);
    let normal = textureLoad(normal_texture, coord, 0).xyz;
    let depth = textureLoad(depth_texture, coord, 0).r;
    let stride_uv = vec2<f32>(1.2 + 0.15 * blur) / vec2<f32>(resolution);
    var sum = current.rgb;
    var second = current.rgb * current.rgb;
    var total = 1.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 {
                continue;
            }
            let offset = vec2<f32>(f32(x), f32(y)) * stride_uv;
            let value = textureSampleLevel(resolve_texture, clamped_sampler, uv + offset, 0.0);
            let kernel = select(0.85, 0.72, x != 0 && y != 0);
            let weight = kernel * (1.0 - smoothstep(0.05, 0.3, abs(value.a - current.a)));
            sum       += value.rgb * weight;
            second       += value.rgb * value.rgb * weight;
            total       += weight;
        }
    }
    let mean = sum / total;
    let sigma = sqrt(max(second / total - mean * mean, vec3<f32>(0.0)));
    let spatial = mix(current.rgb, mean, mix(0.7, 1.0, blur));

    let motion = textureLoad(motion_texture, coord, 0).xy;
    let prev_uv = uv + vec2<f32>(-0.5, 0.5) * motion;
    let prev_coord = uv_to_coord(prev_uv, resolution);
    let prev_normal = textureLoad(prev_normal_texture, prev_coord, 0).xyz;
    let prev_depth = textureLoad(prev_depth_texture, prev_coord, 0).r;
    let history = textureSampleLevel(history_texture_prev, clamped_sampler, prev_uv, 0.0);
    let inside = all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));
    let compatible = dot(normal, prev_normal) > 0.85 && abs(depth - prev_depth) < 0.003;
    let valid = inside && compatible && history.a > 0.0 && abs(history.a - current.a) < 0.2;
    let speed = length((uv - prev_uv) * vec2<f32>(resolution));
    let moving = smoothstep(0.5, 8.0, speed);
    let extent = (1.5 + blur * (1.0 - moving)) * sigma + 0.015;
    let clipped = clamp(history.rgb, mean - extent, mean + extent);
    let response = mix(0.045, 0.4 - 0.2 * blur, moving);
    let result = mix(clipped, spatial, select(1.0, response, valid));
    textureStore(out_temporal, coord, vec4<f32>(result, current.a));
}
