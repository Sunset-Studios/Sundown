#include "visibility/visibility_position_correction.wgsl"

// Device depth is affine across a triangle. Allow a few rounding steps in the second difference.
const SRC_DEPTH_CURVATURE_LIMIT = 2.4e-7;

// Use a one-sided second difference at the viewport edge. Duplicating the center
// in a clamped stencil mistakes the first derivative of a sloped plane for curvature.
fn src_receiver_depth_curvature(
    pixel: vec2<i32>,
    size: vec2<i32>,
    depth: f32,
    lower: vec2<f32>,
    upper: vec2<f32>,
    depth_tex: texture_2d<f32>,
) -> vec2<f32> {
    var curvature = abs((lower - depth) + (upper - depth));
    if pixel.x == 0 || pixel.x == size.x - 1 {
        curvature.x = 0.0;
        if size.x >= 3 {
            let step = select(-1, 1, pixel.x == 0);
            let near = select(lower.x, upper.x, step > 0);
            let far = textureLoad(depth_tex, pixel + vec2<i32>(2 * step, 0), 0).r;
            curvature.x = abs((depth - near) + (far - near));
        }
    }
    if pixel.y == 0 || pixel.y == size.y - 1 {
        curvature.y = 0.0;
        if size.y >= 3 {
            let step = select(-1, 1, pixel.y == 0);
            let near = select(lower.y, upper.y, step > 0);
            let far = textureLoad(depth_tex, pixel + vec2<i32>(0, 2 * step), 0).r;
            curvature.y = abs((depth - near) + (far - near));
        }
    }
    return curvature;
}

// Near a depth break the closest neighbors may still span two faces.
// Preserve the receiver normal there so one noisy derivative cannot change its layer.
fn src_receiver(
    pixel: vec2<i32>,
    size: vec2<u32>,
    shading_normal: vec3<f32>,
    depth: f32,
    position: vec3<f32>,
    depth_tex: texture_2d<f32>,
    motion_tex: texture_2d<f32>,
) -> SrcReceiver {
    let view_idx = u32(frame_info.view_index);
    let px_l = max(pixel.x - 1, 0);
    let px_r = min(pixel.x + 1, i32(size.x) - 1);
    let py_u = max(pixel.y - 1, 0);
    let py_d = min(pixel.y + 1, i32(size.y) - 1);
    let dl = textureLoad(depth_tex, vec2<i32>(px_l, pixel.y), 0).r;
    let dr = textureLoad(depth_tex, vec2<i32>(px_r, pixel.y), 0).r;
    let du = textureLoad(depth_tex, vec2<i32>(pixel.x, py_u), 0).r;
    let dd = textureLoad(depth_tex, vec2<i32>(pixel.x, py_d), 0).r;
    let use_l = px_r == pixel.x || (px_l != pixel.x && abs(dl - depth) < abs(dr - depth));
    let use_u = py_d == pixel.y || (py_u != pixel.y && abs(du - depth) < abs(dd - depth));
    let dh = select(dr, dl, use_l);
    let dv = select(dd, du, use_u);
    if dh >= 1.0 || dv >= 1.0 {
        return SrcReceiver(shading_normal, false);
    }
    let horizontal = vec2<i32>(select(px_r, px_l, use_l), pixel.y);
    let vertical = vec2<i32>(pixel.x, select(py_d, py_u, use_u));
    let p_h = visibility_reconstruct_corrected_position(
        coord_to_uv(horizontal, size), dh, textureLoad(motion_tex, horizontal, 0).z, view_idx
    );
    let p_v = visibility_reconstruct_corrected_position(
        coord_to_uv(vertical, size), dv, textureLoad(motion_tex, vertical, 0).z, view_idx
    );
    let gn = cross(p_h - position, p_v - position);
    let len2 = dot(gn, gn);
    if len2 <= 1e-12 {
        return SrcReceiver(shading_normal, false);
    }
    let n = gn * inverseSqrt(len2);
    let view = view_buffer[view_idx];
    let to_camera = select(view.view_position.xyz - position, -view.view_direction.xyz, abs(view.projection_matrix[3][3]) >= 0.5);
    let visible_normal = select(n, -n, dot(n, to_camera) < 0.0);
    let curvature = src_receiver_depth_curvature(pixel, vec2<i32>(size), depth, vec2<f32>(dl, du), vec2<f32>(dr, dd), depth_tex);
    let discontinuity = max(curvature.x, curvature.y) > SRC_DEPTH_CURVATURE_LIMIT;
    let agreement = dot(visible_normal, shading_normal);
    let reliable = !discontinuity && agreement > 0.25;
    return SrcReceiver(select(shading_normal, visible_normal, reliable), reliable);
}

// Projects the unjittered pixel-center ray onto the receiver plane so TAA jitter does not shift ray hashes.
fn src_unjittered_position(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, ds0: f32) -> vec3<f32> {
    let view = view_buffer[u32(frame_info.view_index)];
    let jitter = view.projection_jitter.xy;
    if all(jitter == vec2<f32>(0.0)) { return position; }
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        let offset = jitter / vec2<f32>(view.projection_matrix[0].x, view.projection_matrix[1].y);
        let shift = (vec4<f32>(offset, 0.0, 0.0) * view.view_matrix).xyz;
        let forward = safe_normalize(view.view_direction.xyz);
        let denom = dot(forward, normal);
        if abs(denom) < 1e-4 { return position; }
        let delta = shift - forward * (dot(shift, normal) / denom);
        if length(delta) > ds0 { return position; }
        return position + delta;
    }
    let ray_dir = visibility_camera_ray(coord_to_uv(pixel, size), view.projection_matrix[2].xy + jitter, u32(frame_info.view_index));
    let denom = dot(ray_dir, normal);
    if abs(denom) < 1e-4 {
        return position;
    }
    let t = dot(position - view.view_position.xyz, normal) / denom;
    let projected = view.view_position.xyz + ray_dir * t;
    if t <= 0.0 || length(projected - position) > ds0 {
        return position;
    }
    return projected;
}

// Allocation, deposit, lookup and primary tracing share one physical sample.
// An unreliable plane must retain the raster position rather than project
// along a shading normal which may point across a depth discontinuity.
fn src_probe_position(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, receiver: SrcReceiver) -> vec3<f32> {
    if !receiver.planar { return position; }
    let normal = receiver.normal;
    let jitter = view_buffer[u32(frame_info.view_index)].projection_jitter.xy;
    if all(jitter == vec2<f32>(0.0)) { return position; }
    let lod = src_select_lod(position, normal, size.y, false);
    return src_unjittered_position(pixel, size, position, normal, src_spacing(0u, lod.base));
}

// Probe identity follows the actual axis-aligned surface, not its normal map.
// Only use a reconstructed normal where the local depth plane is reliable.
fn src_address_normal(shading: vec3<f32>, geometric: vec3<f32>, planar: bool) -> vec3<f32> {
    if src_plane_axis(shading) < 3u || !planar { return shading; }
    let n = abs(geometric);
    let axis = select(select(2u, 0u, n.x >= n.z), 1u, n.y >= max(n.x, n.z));
    let off_axis = n.yzx + n.zxy;
    if n[axis] < 0.99999 || off_axis[axis] > 0.003 { return shading; }
    var result = vec3<f32>(0.0);
    result[axis] = sign(geometric[axis]);
    return result;
}
