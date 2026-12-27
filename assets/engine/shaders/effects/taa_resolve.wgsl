#include "common.wgsl"

struct TAAParams {
    current_jitter_ndc: vec2<f32>,
    previous_jitter_ndc: vec2<f32>,
    feedback_history_valid: vec2<f32>,
};

@group(1) @binding(0) var current_color_tex: texture_2d<f32>;
@group(1) @binding(1) var history_color_tex: texture_2d<f32>;
@group(1) @binding(2) var motion_tex: texture_2d<f32>;
@group(1) @binding(3) var depth_tex: texture_2d<f32>;
@group(1) @binding(4) var prev_depth_tex: texture_2d<f32>;
@group(1) @binding(5) var normal_tex: texture_2d<f32>;
@group(1) @binding(6) var output_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var<uniform> params: TAAParams;
@group(1) @binding(8) var prev_normal_tex: texture_2d<f32>;

const FLT_EPSILON = 1e-6;
const AABB_EXPAND_FACTOR = 0.12;
const AABB_EXPAND_MIN = 0.01;
const POSITION_REJECT_MIN = 0.025;
const POSITION_REJECT_DISTANCE_SCALE = 0.002;
const EDGE_THRESHOLD_MIN = 0.025;
const EDGE_THRESHOLD = 0.08;

struct SpatialResolve {
    color: vec3<f32>,
    lower: vec3<f32>,
    upper: vec3<f32>,
    limit: f32,
};

fn clip_aabb(aabb_min: vec3<f32>, aabb_max: vec3<f32>, q: vec4<f32>) -> vec4<f32> {
    let center = 0.5 * (aabb_max + aabb_min);
    let extents = 0.5 * (aabb_max - aabb_min) + vec3<f32>(FLT_EPSILON);
    let offset = q.xyz - center;
    let unit = abs(offset / extents);
    let max_unit = max(unit.x, max(unit.y, unit.z));
    let clipped = center + offset / max(1.0, max_unit);
    return select(q, vec4<f32>(clipped, q.a), max_unit > 1.0);
}

fn ndc_jitter_to_uv(jitter_ndc: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(0.5 * jitter_ndc.x, -0.5 * jitter_ndc.y);
}

fn sample_current(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(current_color_tex, clamped_sampler, uv, 0.0);
}

fn sample_current_rgb(uv: vec2<f32>) -> vec3<f32> {
    return sample_current(uv).rgb;
}

// Motion includes both projection offsets. Only the G-buffer remains jittered.
fn taa_previous_sample_uv(current_sample_uv: vec2<f32>, motion: vec2<f32>) -> vec2<f32> {
    return current_sample_uv + motion * vec2<f32>(-0.5, 0.5);
}

fn taa_history_uv(uv: vec2<f32>, motion: vec2<f32>, jitter_delta_ndc: vec2<f32>) -> vec2<f32> {
    return uv - ndc_jitter_to_uv(motion - jitter_delta_ndc);
}

// Select a real foreground velocity instead of interpolating motion across a silhouette.
fn taa_foreground(coord: vec2<i32>, jitter: vec2<f32>, resolution: vec2<u32>) -> vec2<i32> {
    var nearest = coord;
    var depth = textureLoad(depth_tex, coord, 0).r;
    let step_dir = vec2<i32>(sign(jitter));
    for (var i = 1; i < 4; i++) {
        let tap = coord + step_dir * vec2<i32>(i & 1, i >> 1);
        if any(vec2<u32>(tap) >= resolution) {
            continue;
        }
        let candidate = textureLoad(depth_tex, tap, 0).r;
        if candidate < depth {
            nearest = tap;
            depth = candidate;
        }
    }
    return nearest;
}

fn taa_static_view(view: u32) -> bool {
    let v = view_buffer[view];
    let projection = projection_without_jitter(v.projection_matrix, v.projection_jitter.xy);
    let previous = projection_without_jitter(v.prev_projection_matrix, v.projection_jitter.zw);
    return all(v.view_matrix[0] == v.prev_view_matrix[0]) && all(v.view_matrix[1] == v.prev_view_matrix[1]) && all(v.view_matrix[2] == v.prev_view_matrix[2]) && all(v.view_matrix[3] == v.prev_view_matrix[3]) && all(projection[0] == previous[0]) && all(projection[1] == previous[1]) && all(projection[2] == previous[2]) && all(projection[3] == previous[3]);
}

// A thin highlight has support along at least one axis. A lone HDR spike
// can bleed into adjacent bilinear taps but not both ends of an axis.
fn highlight_limit(cardinal: vec4<f32>, diagonal: vec4<f32>) -> f32 {
    let across = max(min(cardinal.xy, cardinal.zw), min(diagonal.xy, diagonal.zw));
    return 1.75 * max(across.x, across.y) + 0.08;
}

fn limit_highlight(rgb: vec3<f32>, limit: f32) -> vec3<f32> {
    return rgb * min(1.0, limit / max(luminance(rgb), FLT_EPSILON));
}

// Opposite sides of the footprint must agree on a depth break. A corner
// or diagonal has no reliable axis and stays on the local Sobel path.
fn silhouette_axis(uv: vec2<f32>, resolution: vec2<u32>) -> vec2<f32> {
    let coord = uv_to_coord(uv, resolution);
    let lo = max(coord - 1, vec2<i32>(0));
    let hi = min(coord + 1, vec2<i32>(resolution) - 1);
    let nw = textureLoad(depth_tex, lo, 0).r;
    let ne = textureLoad(depth_tex, vec2<i32>(hi.x, lo.y), 0).r;
    let sw = textureLoad(depth_tex, vec2<i32>(lo.x, hi.y), 0).r;
    let se = textureLoad(depth_tex, hi, 0).r;
    let threshold = max(2.4e-7, 0.1 * (1.0 - min(min(nw, ne), min(sw, se))));
    let vertical = max(min(nw, sw) - max(ne, se), min(ne, se) - max(nw, sw));
    let horizontal = max(min(nw, ne) - max(sw, se), min(sw, se) - max(nw, ne));
    return vec2<f32>(vec2<bool>(horizontal > threshold, vertical > threshold));
}

fn spatial_resolve(rgb_m: vec3<f32>, uv: vec2<f32>, resolution: vec2<u32>) -> SpatialResolve {
    let inv_resolution = 1.0 / vec2<f32>(f32(resolution.x), f32(resolution.y));

    let rgb_nw = sample_current_rgb(uv + vec2<f32>(-1.0, -1.0) * inv_resolution);
    let rgb_ne = sample_current_rgb(uv + vec2<f32>(1.0, -1.0) * inv_resolution);
    let rgb_sw = sample_current_rgb(uv + vec2<f32>(-1.0, 1.0) * inv_resolution);
    let rgb_se = sample_current_rgb(uv + vec2<f32>(1.0, 1.0) * inv_resolution);

    let rgb_n = sample_current_rgb(uv - vec2<f32>(0.0, inv_resolution.y));
    let rgb_s = sample_current_rgb(uv + vec2<f32>(0.0, inv_resolution.y));
    let rgb_w = sample_current_rgb(uv - vec2<f32>(inv_resolution.x, 0.0));
    let rgb_e = sample_current_rgb(uv + vec2<f32>(inv_resolution.x, 0.0));

    let cardinal = vec4<f32>(luminance(rgb_n), luminance(rgb_w), luminance(rgb_s), luminance(rgb_e));
    let diagonal = vec4<f32>(luminance(rgb_nw), luminance(rgb_ne), luminance(rgb_se), luminance(rgb_sw));
    let limit = highlight_limit(cardinal, diagonal);
    let center = limit_highlight(rgb_m, limit);
    let lower = min(center, min(min(min(rgb_n, rgb_s), min(rgb_w, rgb_e)), min(min(rgb_nw, rgb_ne), min(rgb_sw, rgb_se))));
    let upper = max(center, max(max(max(rgb_n, rgb_s), max(rgb_w, rgb_e)), max(max(rgb_nw, rgb_ne), max(rgb_sw, rgb_se))));
    let luma_m = sqrt(max(luminance(center), 0.0));
    let axial = sqrt(clamp(cardinal, vec4<f32>(0.0), vec4<f32>(limit)));
    let corners = sqrt(clamp(diagonal, vec4<f32>(0.0), vec4<f32>(limit)));
    let low = min(axial, corners);
    let high = max(axial, corners);
    let luma_min = min(luma_m, min(min(low.x, low.y), min(low.z, low.w)));
    let luma_max = max(luma_m, max(max(high.x, high.y), max(high.z, high.w)));
    let luma_range = luma_max - luma_min;
    if luma_range < max(EDGE_THRESHOLD_MIN, luma_max * EDGE_THRESHOLD) {
        return SpatialResolve(center, lower, upper, limit);
    }

    let axis = silhouette_axis(uv, resolution);
    if any(axis > vec2<f32>(0.0)) {
        let offset = 2.0 * axis * inv_resolution;
        let outer = sample_current_rgb(uv - offset) + sample_current_rgb(uv + offset);
        let inner = select(rgb_w + rgb_e, rgb_n + rgb_s, axis.y > 0.0);
        let aligned = (6.0 * center + 4.0 * inner + outer) / 16.0;
        return SpatialResolve(limit_highlight(clamp(aligned, lower, upper), limit), lower, upper, limit);
    }

    let gradient = vec2<f32>(
        2.0 * (axial.w - axial.y) + (corners.y - corners.x) + (corners.z - corners.w),
        2.0 * (axial.z - axial.x) + (corners.w - corners.x) + (corners.z - corners.y)
    );
    let strength = max(abs(gradient.x), abs(gradient.y));
    let slope = min(abs(gradient.x), abs(gradient.y)) / max(strength, FLT_EPSILON);
    let along_axis = select(rgb_w + rgb_e, rgb_n + rgb_s, abs(gradient.x) > abs(gradient.y));
    let along_diagonal = select(rgb_ne + rgb_sw, rgb_nw + rgb_se, gradient.x * gradient.y < 0.0);
    let tangent = 0.5 * mix(along_axis, along_diagonal, slope);
    let coherence = smoothstep(0.5, 2.0, strength / luma_range);
    let directional = mix(center, limit_highlight(tangent, limit), 0.55 * coherence);

    let axial_mean = 0.25 * (rgb_n + rgb_s + rgb_w + rgb_e);
    let contrast = abs(dot(axial, vec4<f32>(0.25)) - luma_m) / luma_range;
    let subpixel = smoothstep(0.2, 0.8, contrast);
    let filtered = mix(directional, limit_highlight(axial_mean, limit), 0.5 * subpixel);
    return SpatialResolve(filtered, lower, upper, limit);
}

// Stationary silhouettes can change both depth and brightness across jitter phases.
fn taa_feedback(base_feedback: f32, stable: bool, speed: f32, current: vec3<f32>, history: vec3<f32>, extent: vec3<f32>) -> f32 {
    if stable {
        return base_feedback;
    }

    let lum_current = luminance(current);
    let lum_history = luminance(history);
    let contrast = luminance(extent);
    let change = abs(lum_current - lum_history) / max(max(lum_current, lum_history) + contrast, 0.00001);
    let reactive = smoothstep(0.3, 0.8, change);
    let motion_weight = 0.35 * smoothstep(0.0, 12.0, speed);
    return max(base_feedback, max(motion_weight, reactive));
}

fn taa_surface_matches(foreground: vec2<i32>, depth: f32, motion: vec2<f32>, resolution: vec2<u32>, view_index: u32) -> bool {
    let foreground_uv = coord_to_uv(foreground, resolution);
    let prev_uv = taa_previous_sample_uv(foreground_uv, motion);
    if any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0)) { return false; }
    let prev_coord = uv_to_coord(prev_uv, resolution);
    let prev_depth = textureLoad(prev_depth_tex, prev_coord, 0).r;
    let current_world_position = reconstruct_world_position(foreground_uv, depth, view_index);
    let previous_world_position = reconstruct_prev_world_position(coord_to_uv(prev_coord, resolution), prev_depth, view_index);
    let view_distance = distance(view_buffer[view_index].view_position.xyz, current_world_position);
    let position_threshold = max(POSITION_REJECT_MIN, view_distance * POSITION_REJECT_DISTANCE_SCALE);
    let position_valid = depth < 1.0 && prev_depth < 1.0 && distance(current_world_position, previous_world_position) <= position_threshold;

    let normal = textureLoad(normal_tex, foreground, 0).xyz;
    let prev_normal = textureLoad(prev_normal_tex, prev_coord, 0).xyz;
    return position_valid && dot(normal, prev_normal) >= 0.94;
}

@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = textureDimensions(current_color_tex);
    if gid.x >= resolution.x || gid.y >= resolution.y {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let uv = coord_to_uv(coord, resolution);
    let current_jitter_uv = ndc_jitter_to_uv(params.current_jitter_ndc);
    let current_sample_uv = uv + current_jitter_uv;
    let current_raw = sample_current(current_sample_uv);
    let view_index = u32(frame_info.view_index);
    let foreground = taa_foreground(coord, current_jitter_uv, resolution);
    let motion = textureLoad(motion_tex, foreground, 0).xy;
    let depth = textureLoad(depth_tex, foreground, 0).r;
    let history_uv = taa_history_uv(uv, motion, params.current_jitter_ndc - params.previous_jitter_ndc);
    let speed = length((history_uv - uv) * vec2<f32>(resolution));
    let spatial = spatial_resolve(current_raw.rgb, current_sample_uv, resolution);
    var current = spatial.color;
    let valid = params.feedback_history_valid.y > 0.5;
    let base_feedback = params.feedback_history_valid.x;
    let stable = valid && (speed < 0.05 || depth >= 1.0) && taa_static_view(view_index);
    let in_bounds = all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0));
    if !stable && (!valid || !in_bounds || !taa_surface_matches(foreground, depth, motion, resolution, view_index)) {
        textureStore(output_tex, coord, vec4<f32>(current, current_raw.a));
        return;
    }

    var history: vec4<f32>;
    if stable {
        history = textureLoad(history_color_tex, coord, 0);
        current = limit_highlight(current_raw.rgb, spatial.limit);
    } else {
        history = textureSampleLevel(history_color_tex, clamped_sampler, history_uv, 0.0);
    }
    if any(bitcast<vec3<u32>>(abs(history.rgb)) >= vec3<u32>(0x7f800000u)) {
        textureStore(output_tex, coord, vec4<f32>(current, current_raw.a));
        return;
    }
    let extent = spatial.upper - spatial.lower;
    let margin = max(extent * AABB_EXPAND_FACTOR, vec3<f32>(AABB_EXPAND_MIN));
    let clipped = clip_aabb(spatial.lower - margin, spatial.upper + margin, history);
    let feedback = taa_feedback(base_feedback, stable, speed, current, clipped.rgb, extent);
    let resolved = mix(clipped.rgb, current, feedback);
    textureStore(output_tex, coord, vec4<f32>(resolved, current_raw.a));
}
