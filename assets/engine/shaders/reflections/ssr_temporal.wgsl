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

fn ssr_previous_clip(point: vec3<f32>, view_index: u32) -> vec4<f32> {
    let previous = view_buffer[view_index].prev_view_matrix * vec4<f32>(point, 1.0);
    return view_buffer[view_index].prev_projection_matrix * previous;
}

fn ssr_clip_uv(clip: vec4<f32>) -> vec2<f32> {
    return 0.5 + vec2<f32>(0.5, -0.5) * clip.xy / max(clip.w, 1e-5);
}

// Use the gentler side of each axis so a silhouette or crease alone cannot widen the filter.
fn ssr_normal_slope(coord: vec2<i32>, axis: vec2<i32>, edge: vec2<i32>, normal: vec3<f32>) -> vec3<f32> {
    let forward = textureLoad(normal_texture, min(coord + axis, edge), 0).xyz - normal;
    let backward = normal - textureLoad(normal_texture, max(coord - axis, vec2<i32>(0)), 0).xyz;
    return select(backward, forward, dot(forward, forward) < dot(backward, backward));
}

// Mirror the reflected hit across the tangent plane. Its virtual ray continues
// along the eye ray. Homogeneous scaling by 1 - ratio also handles sky at infinity.
fn ssr_virtual_clip(receiver: vec4<f32>, eye: vec4<f32>, hit_ratio: f32, curvature: f32, roughness: f32) -> vec4<f32> {
    let image_ratio = hit_ratio / (1.0 + 2.0 * curvature * hit_ratio);
    return receiver - eye * image_ratio * (1.0 - smoothstep(0.25, 0.65, roughness));
}

// A tangent plane transformed by inverse transpose has affine device depth.
// Evaluate it at each tap, not at the point where the eye ray hit the mirror.
fn ssr_depth_gradient(plane: vec4<f32>, inverse_vp: mat4x4<f32>, size: vec2<f32>) -> vec2<f32> {
    let clip_plane = plane * inverse_vp;
    if abs(clip_plane.z) < 1e-6 {
        return vec2<f32>(0.0);
    }
    return vec2<f32>(-2.0, 2.0) * clip_plane.xy / (clip_plane.z * size);
}

// Validate each bilinear contributor independently. Packed history metadata
// cannot be interpolated, and a disoccluded texel must not bleed across an edge.
fn ssr_history(
    uv: vec2<f32>, size: vec2<f32>, normal: vec3<f32>, min_alignment: f32,
    receiver_pixel: vec2<f32>, depth: f32, gradient: vec2<f32>, tolerance: f32, strength: f32
) -> vec4<f32> {
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return vec4<f32>(0.0);
    }
    let pixel = uv * size - 0.5;
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let tap = vec2<i32>(floor(pixel)) + corner;
        let kernel = 1.0 - abs(fract(pixel) - vec2<f32>(corner));
        if kernel.x * kernel.y < 1e-5 || any(tap < vec2<i32>(0)) || any(vec2<f32>(tap) >= size) {
            continue;
        }
        let history = textureLoad(history_texture_prev, tap, 0);
        let prev_depth = textureLoad(prev_depth_texture, tap, 0).r;
        let prev_normal = textureLoad(prev_normal_texture, tap, 0).xyz;
        let alignment = dot(normal, prev_normal);
        let expected = depth + dot(gradient, vec2<f32>(tap) - receiver_pixel);
        let depth_error = abs(expected - prev_depth) / tolerance;
        if history.a <= 0.0 || prev_depth >= 1.0 || abs(ssr_unpack_strength(history.a) - strength) >= 0.2 {
            continue;
        }
        let weight = kernel.x * kernel.y * smoothstep(min_alignment, mix(min_alignment, 1.0, 0.7), alignment) * (1.0 - smoothstep(0.25, 1.0, depth_error));
        let count = f32(u32(history.a - 1.0) & 63u) + 1.0;
        sum = sum + vec4<f32>(history.rgb, count) * weight;
        total = total + weight;
    }
    return vec4<f32>(sum.rgb / max(total, 1e-5), select(0.0, sum.a, total >= 0.25));
}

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

    let edge = vec2<i32>(resolution) - 1;
    let dx = ssr_normal_slope(coord, vec2<i32>(1, 0), edge, normal);
    let dy = ssr_normal_slope(coord, vec2<i32>(0, 1), edge, normal);
    let slope = max(dot(dx, dx), dot(dy, dy));
    let footprint = smoothstep(0.04 * 0.04, 0.15 * 0.15, slope) * (1.0 - smoothstep(0.16, 0.36, slope));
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

    let projection = view_buffer[view_index].projection_matrix;
    let prev_projection = view_buffer[view_index].prev_projection_matrix;
    let jitter_delta = (prev_projection[2].xy - projection[2].xy) * vec2<f32>(0.5, -0.5) * projection[2].w;
    let surface_speed = length((surface_uv - uv - jitter_delta) * size);
    let focal_pixels = 0.5 * size.y * abs(prev_projection[1].y);
    let hit_ratio = ssr_unpack_hit_ratio(current.a);
    let cone_pixels = roughness * roughness * focal_pixels * hit_ratio;
    let blur = smoothstep(0.0, 2.0, cone_pixels);
    let view = view_buffer[view_index].view_matrix;
    let bend = (view * vec4<f32>(dx, 0.0)).x - (view * vec4<f32>(dy, 0.0)).y;
    let curvature = 0.5 * focal_pixels * max(bend, 0.0);
    let image_clip = ssr_virtual_clip(receiver_clip, camera_clip, hit_ratio, curvature, roughness);
    let axial_speed = focal_pixels * abs(camera_clip.w * prev_projection[2].w) / max(receiver_clip.w, 1e-5);
    let curved_motion = footprint * max(smoothstep(0.05, 0.75, surface_speed), smoothstep(0.0, 0.75, axial_speed));
    let projected = mix(ssr_clip_uv(image_clip), surface_uv, dynamic);
    let plane = vec4<f32>(normal, -dot(normal, position));
    let prev_gradient = ssr_depth_gradient(plane, view_buffer[view_index].prev_inverse_view_projection_matrix, size);
    let gradient = ssr_depth_gradient(plane, view_buffer[view_index].inverse_view_projection_matrix, size);

    let expected_depth = receiver_clip.z / max(receiver_clip.w, 1e-5);
    let tolerance = ssr_depth_tolerance(depth, projection);
    let support_blur = max(blur, footprint);
    let history = ssr_history(
        projected, size, normal, mix(0.96, 0.85, support_blur),
        mix(static_uv, surface_uv, dynamic) * size - 0.5, expected_depth, prev_gradient,
        ssr_depth_tolerance(expected_depth, prev_projection), strength
    );
    let valid = receiver_clip.w > 0.0 && image_clip.w > 0.0 && history.a >= 0.5;
    let reactive = max(dynamic, 0.5 * curved_motion);
    let threshold = max(4.0, select(0.0, 3.0 * luminance(history.rgb) * (1.0 - reactive), valid));

    let radius = clamp(0.5 * cone_pixels, 1.0, 5.0);
    let outer = smoothstep(2.0, 6.0, cone_pixels);
    let contact = 1.0 - smoothstep(0.0, 0.015, hit_ratio);
    let center_weight = select(0.0, ssr_radiance_weight(current.rgb, threshold), current.a > 0.0);
    var sum = current.rgb * center_weight;
    var second = sum * current.rgb;
    var total = center_weight;
    for (var i = 0u; i < select(8u, 16u, outer > 0.0); i++) {
        let slot = i & 7u;
        let index = slot + select(0u, 1u, slot >= 4u);
        let direction = vec2<f32>(f32(index % 3u), f32(index / 3u)) - 1.0;
        let rotated = vec2<f32>(2.0 * direction.x - direction.y, direction.x + 2.0 * direction.y);
        let offset = round(select(direction, rotated, i >= 8u) * radius);
        let tap = coord + vec2<i32>(offset);
        if any(tap < vec2<i32>(0)) || any(tap >= vec2<i32>(resolution)) {
            continue;
        }
        let value = textureLoad(resolve_texture, tap, 0);
        if value.a <= 0.0 {
            continue;
        }
        let tap_normal = textureLoad(normal_texture, tap, 0).xyz;
        let tap_depth = textureLoad(depth_texture, tap, 0).r;
        let agreement = smoothstep(mix(0.92, 0.8, support_blur), 0.98, dot(normal, tap_normal));
        let proximity = 1.0 - smoothstep(0.25 * tolerance, tolerance, abs(depth + dot(gradient, offset) - tap_depth));
        let kernel = select(0.75, 0.5625, direction.x * direction.y != 0.0) * select(1.0, 0.6 * outer, i >= 8u);
        let tap_roughness = textureLoad(smra_texture, tap, 0).g;
        let material = 1.0 - smoothstep(0.025, 0.12, abs(roughness - tap_roughness));
        let similarity = 1.0 - smoothstep(0.05, 0.3, abs(ssr_unpack_strength(value.a) - strength));
        let tap_ratio = ssr_unpack_hit_ratio(value.a);
        let distance_error = abs(tap_ratio - hit_ratio) / max(max(tap_ratio, hit_ratio), 0.01);
        let rejection = max(contact, 1.0 - footprint) * smoothstep(0.25, 0.9, distance_error);
        let distance_weight = select(1.0, 1.0 - rejection, current.a > 0.0);
        let weight = distance_weight * kernel * material * agreement * proximity * similarity * ssr_radiance_weight(value.rgb, threshold);
        sum = sum + value.rgb * weight;
        second = second + value.rgb * value.rgb * weight;
        total = total + weight;
    }

    let strength_tag = round(saturate(strength) * 31.0) * 64.0;
    if total <= 0.0 {
        let keep = valid && dynamic < 0.5 && surface_speed < 0.5 && history.a >= 2.0;
        let decayed = vec4<f32>(history.rgb, strength_tag + floor(history.a * 0.5));
        textureStore(out_temporal, coord, select(vec4<f32>(0.0), decayed, keep));
        return;
    }

    let mean = sum / total;
    let sigma = sqrt(max(second / total - mean * mean, vec3<f32>(0.0)));
    let reconstruction = mix(1.0, 0.22, footprint * (1.0 - contact));
    let spatial = mix(mean, current.rgb, reconstruction * (1.0 - blur) * center_weight);
    let speed = max(length((projected - uv - jitter_delta) * size), length((projected - surface_uv) * size));
    let moving = max(reactive, smoothstep(0.05, mix(2.0, 6.0, blur), speed));
    let extent = mix(1.5 + 2.0 * support_blur, mix(0.9, 1.8, footprint), moving) * sigma + 0.015 + 0.04 * support_blur * (1.0 - moving) * abs(mean);
    let clip_center = mix(spatial, mean, support_blur);
    let clipped = clamp(history.rgb, clip_center - extent, clip_center + extent);
    let response = mix(0.125, mix(0.6, 0.25, support_blur), moving);
    let limit = mix(8.0, 2.0, reactive);
    let count = select(1.0, round(min(history.a + 1.0, limit)), valid);
    let result = mix(clipped, spatial, max(1.0 / count, response));
    let support = strength_tag + count;
    textureStore(out_temporal, coord, vec4<f32>(result, support));
}
