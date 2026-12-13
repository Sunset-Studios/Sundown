// Build a camera-relative ray without subtracting large world coordinates after inverse projection.
fn visibility_camera_ray(uv: vec2<f32>, projection_offset: vec2<f32>, view_index: u32) -> vec3<f32> {
    let view = view_buffer[view_index];
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let scale = vec2<f32>(view.projection_matrix[0].x, view.projection_matrix[1].y);
    let camera_ray = vec3<f32>((ndc + projection_offset) / scale, -1.0);
    return (vec4<f32>(camera_ray, 0.0) * view.view_matrix).xyz;
}

fn visibility_position_correction_direction(uv: vec2<f32>, view_index: u32) -> vec3<f32> {
    let view = view_buffer[view_index];
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        return safe_normalize(view.view_direction.xyz);
    }
    return safe_normalize(visibility_camera_ray(uv, view.projection_matrix[2].xy, view_index));
}

fn visibility_encode_position_correction(
    triangle_position: vec3<f32>,
    screen_uv: vec2<f32>,
    depth: f32,
    view_index: u32
) -> f32 {
    let reconstructed = reconstruct_world_position(screen_uv, depth, view_index);
    let direction = visibility_position_correction_direction(screen_uv, view_index);
    return clamp(dot(triangle_position - reconstructed, direction), -65504.0, 65504.0);
}

fn visibility_reconstruct_corrected_position(
    screen_uv: vec2<f32>,
    depth: f32,
    correction: f32,
    view_index: u32
) -> vec3<f32> {
    let reconstructed = reconstruct_world_position(screen_uv, depth, view_index);
    let direction = visibility_position_correction_direction(screen_uv, view_index);
    let view = view_buffer[view_index];
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        return reconstructed + direction * correction;
    }
    let camera = view.view_position.xyz;
    return camera + direction * (dot(reconstructed - camera, direction) + correction);
}
