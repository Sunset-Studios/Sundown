// The depth buffer alone can put a reconstructed point on the wrong side of
// the surface, especially on distant floors. The visibility pass already has
// the triangle position; keep its signed view-ray residual in motion.z.
fn visibility_position_correction_direction(
    position: vec3<f32>,
    view_index: u32
) -> vec3<f32> {
    let view = view_buffer[view_index];
    if abs(view.projection_matrix[3][3]) < 0.5 {
        return safe_normalize(position - view.view_position.xyz);
    }
    return safe_normalize(view.view_direction.xyz);
}

fn visibility_encode_position_correction(
    triangle_position: vec3<f32>,
    screen_uv: vec2<f32>,
    depth: f32,
    view_index: u32
) -> f32 {
    let reconstructed = reconstruct_world_position(screen_uv, depth, view_index);
    let direction = visibility_position_correction_direction(reconstructed, view_index);
    return clamp(dot(triangle_position - reconstructed, direction), -65504.0, 65504.0);
}

fn visibility_reconstruct_corrected_position(
    screen_uv: vec2<f32>,
    depth: f32,
    correction: f32,
    view_index: u32
) -> vec3<f32> {
    let reconstructed = reconstruct_world_position(screen_uv, depth, view_index);
    return reconstructed + visibility_position_correction_direction(reconstructed, view_index) * correction;
}
