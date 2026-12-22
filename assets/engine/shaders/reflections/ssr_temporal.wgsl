#include "common.wgsl"
#include "reflections/ssr_common.wgsl"

@group(1) @binding(0) var resolve_texture: texture_2d<f32>;
@group(1) @binding(1) var history_texture_prev: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var smra_texture: texture_2d<f32>;
@group(1) @binding(4) var normal_texture: texture_2d<f32>;
@group(1) @binding(5) var prev_normal_texture: texture_2d<f32>;
@group(1) @binding(6) var depth_texture: texture_2d<f32>;
@group(1) @binding(7) var prev_depth_texture: texture_2d<f32>;
@group(1) @binding(8) var out_temporal: texture_storage_2d<rgba16float, write>;

// Bound the influence of HDR outliers on both moments without clipping uniform highlights.
fn ssr_radiance_weight(color: vec3<f32>, threshold: f32) -> f32 {
    return threshold / max(threshold, luminance(color));
}

// Project both endpoints so the mirrored hit can be formed in homogeneous coordinates.
fn ssr_previous_clip(point: vec3<f32>, view_index: u32) -> vec4<f32> {
    let previous = view_buffer[view_index].prev_view_matrix * vec4<f32>(point, 1.0);
    return view_buffer[view_index].prev_projection_matrix * previous;
}

fn ssr_clip_uv(clip: vec4<f32>) -> vec2<f32> {
    return 0.5 + vec2<f32>(0.5, -0.5) * clip.xy / max(clip.w, 1e-5);
}

// Reject incompatible faces before filtering so a crease cannot mix their radiance.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = vec2<u32>(u32(frame_info.resolution.x), u32(frame_info.resolution.y));
    if gid.x >= resolution.x || gid.y >= resolution.y {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(resolution.x), f32(resolution.y));

    let current = textureLoad(resolve_texture, coord, 0);
    let smra = textureLoad(smra_texture, coord, 0);
    let roughness = clamp(smra.g, 0.0, 1.0);
    let normal = textureLoad(normal_texture, coord, 0).xyz;
    let strength = ssr_strength(smra, normal);
    if strength == 0.0 {
        textureStore(out_temporal, coord, vec4<f32>(0.0));
        return;
    }

    let blur = smoothstep(0.01, 0.25, roughness);
    let depth = textureLoad(depth_texture, coord, 0).r;
    let motion = textureLoad(motion_texture, coord, 0).xy;
    let size = vec2<f32>(resolution);
    let surface_uv = uv + vec2<f32>(-0.5, 0.5) * motion;
    let view_index = u32(frame_info.view_index);
    let position = reconstruct_world_position(uv, depth, view_index);
    let receiver_clip = ssr_previous_clip(position, view_index);
    let camera_clip = ssr_previous_clip(view_buffer[view_index].view_position.xyz, view_index);
    let static_uv = ssr_clip_uv(receiver_clip);
    let object_speed = length((surface_uv - static_uv) * size);
    let dynamic = smoothstep(0.15, 1.25, object_speed);
    let parallax = ssr_unpack_parallax(current.a) * (1.0 - smoothstep(0.25, 0.65, roughness));
    let image_clip = receiver_clip - camera_clip * parallax;
    let projection = view_buffer[view_index].projection_matrix;
    let prev_projection = view_buffer[view_index].prev_projection_matrix;
    let jitter_delta = (prev_projection[2].xy - projection[2].xy) * vec2<f32>(0.5, -0.5) * projection[2].w;
    let still = length((surface_uv - uv - jitter_delta) * size) < 0.05 && dynamic == 0.0;
    let projected = mix(ssr_clip_uv(image_clip), surface_uv, dynamic);
    let prev_uv = select(projected, uv, still);
    let prev_coord = uv_to_coord(prev_uv, resolution);
    let prev_normal = textureLoad(prev_normal_texture, prev_coord, 0).xyz;
    let prev_depth = textureLoad(prev_depth_texture, prev_coord, 0).r;
    let history = textureLoad(history_texture_prev, prev_coord, 0);
    let inside = all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));
    let expected_depth = receiver_clip.z / max(receiver_clip.w, 1e-5);
    let depth_error = abs(expected_depth - prev_depth) / ssr_depth_tolerance(expected_depth, prev_projection);
    let tolerance = ssr_depth_tolerance(depth, projection);
    let alignment = dot(normal, prev_normal);
    let normal_change = 1.0 - smoothstep(mix(0.985, 0.88, blur), 0.999, alignment);
    let reactive = max(dynamic, normal_change);
    let compatible = image_clip.w > 0.0 && prev_depth < 1.0 && alignment > mix(0.96, 0.85, blur) && depth_error < 1.0;
    let strength_error = abs(ssr_unpack_strength(history.a) - strength);
    let valid = inside && compatible && history.a > 0.0 && strength_error < 0.2;
    let threshold = max(4.0, select(0.0, 3.0 * luminance(history.rgb) * (1.0 - reactive), valid));
    let radius = select(1, 2, roughness >= 0.25);
    let center_weight = select(0.0, ssr_radiance_weight(current.rgb, threshold), current.a > 0.0);
    var sum = current.rgb * center_weight;
    var second = sum * current.rgb;
    var total = center_weight;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if x == 0 && y == 0 {
                continue;
            }
            let tap = coord + vec2<i32>(x, y) * radius;
            if any(vec2<u32>(tap) >= resolution) {
                continue;
            }
            let value = textureLoad(resolve_texture, tap, 0);
            if value.a <= 0.0 {
                continue;
            }
            let tap_normal = textureLoad(normal_texture, tap, 0).xyz;
            let tap_depth = textureLoad(depth_texture, tap, 0).r;
            let agreement = smoothstep(0.85, 0.98, dot(normal, tap_normal));
            let proximity = 1.0 - smoothstep(0.25 * tolerance, tolerance, abs(depth - tap_depth));
            let kernel = select(0.75, 0.5625, x != 0 && y != 0);
            let similarity = 1.0 - smoothstep(0.05, 0.3, abs(ssr_unpack_strength(value.a) - strength));
            let weight = kernel * agreement * proximity * similarity * ssr_radiance_weight(value.rgb, threshold);
            sum = sum + value.rgb * weight;
            second = second + value.rgb * value.rgb * weight;
            total = total + weight;
        }
    }

    if total <= 0.0 {
        textureStore(out_temporal, coord, select(vec4<f32>(0.0), history, valid && reactive < 0.5 && length((uv - surface_uv) * size) < 1.0));
        return;
    }
    let mean = sum / total;
    let sigma = sqrt(max(second / total - mean * mean, vec3<f32>(0.0)));
    let spatial = mix(mean, current.rgb, 0.65 * (1.0 - blur) * center_weight);
    let speed = select(max(length((uv - prev_uv) * size), length((prev_uv - surface_uv) * size)), 0.0, still);
    let moving = max(reactive, smoothstep(0.5, mix(3.0, 8.0, blur), speed));
    let stable = blur * (1.0 - moving);
    let extent = (1.5 + 2.0 * stable - 0.75 * reactive) * sigma + 0.015 + 0.04 * stable * abs(mean);
    let clipped = clamp(history.rgb, mean - extent, mean + extent);
    let stationary = mix(0.04, 0.0125, blur);
    let camera_response = mix(stationary, 0.95 - 0.75 * blur, moving);
    let response = mix(camera_response, 0.85 - 0.25 * blur, reactive);
    let confidence = (1.0 - moving) * (1.0 - smoothstep(0.25, 1.0, depth_error)) * (1.0 - smoothstep(0.05, 0.2, strength_error));
    let retained = mix(clipped, history.rgb, confidence);
    // History reuses the six parallax bits for count minus one, leaving the strength tag intact.
    let previous_count = f32(u32(max(history.a - 1.0, 0.0)) & 63u) + 1.0;
    let count = select(1.0, min(previous_count + 1.0, round(mix(64.0, 2.0, moving))), valid);
    let result = mix(retained, spatial, max(1.0 / count, response));
    let support = round(saturate(strength) * 31.0) * 64.0 + count;
    textureStore(out_temporal, coord, vec4<f32>(result, support));
}
