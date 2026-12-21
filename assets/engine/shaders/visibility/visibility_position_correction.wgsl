// Build a camera-relative ray without subtracting large world coordinates after inverse projection.
fn visibility_camera_ray(uv: vec2<f32>, projection_offset: vec2<f32>, view_index: u32) -> vec3<f32> {
    let view = view_buffer[view_index];
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let scale = vec2<f32>(view.projection_matrix[0].x, view.projection_matrix[1].y);
    let camera_ray = vec3<f32>((ndc + projection_offset) / scale, -1.0);
    return (vec4<f32>(camera_ray, 0.0) * view.view_matrix).xyz;
}

// Perspective rays have camera-space z = -1, so the ray parameter is linear view depth.
fn visibility_ray_depth(depth: f32, view_index: u32) -> f32 {
    let projection = view_buffer[view_index].projection_matrix;
    return projection[3].z / (depth + projection[2].z);
}

// Encode the difference to the pixel ray's intersection with the actual triangle plane.
fn visibility_encode_position_correction(
    triangle_position: vec3<f32>,
    face: vec3<f32>,
    screen_uv: vec2<f32>,
    depth: f32,
    view_index: u32
) -> f32 {
    let view = view_buffer[view_index];
    var ray: vec3<f32>;
    var base: vec3<f32>;
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        ray = safe_normalize(view.view_direction.xyz);
        base = reconstruct_world_position(screen_uv, depth, view_index);
    } else {
        ray = visibility_camera_ray(screen_uv, view.projection_matrix[2].xy, view_index);
        base = view.view_position.xyz + ray * visibility_ray_depth(depth, view_index);
    }
    let denominator = dot(face, ray);
    if abs(denominator) <= 1e-6 * length(face) {
        return 0.0;
    }
    return clamp(dot(triangle_position - base, face) / denominator, -65504.0, 65504.0);
}

fn visibility_reconstruct_corrected_position(
    screen_uv: vec2<f32>,
    depth: f32,
    correction: f32,
    view_index: u32
) -> vec3<f32> {
    let view = view_buffer[view_index];
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        return reconstruct_world_position(screen_uv, depth, view_index) + safe_normalize(view.view_direction.xyz) * correction;
    }
    let ray = visibility_camera_ray(screen_uv, view.projection_matrix[2].xy, view_index);
    return view.view_position.xyz + ray * (visibility_ray_depth(depth, view_index) + correction);
}
