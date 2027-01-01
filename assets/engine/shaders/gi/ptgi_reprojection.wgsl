// The previous G-buffer depth describes raster geometry, not the corrected
// ray intersection. Carry the correction in the otherwise unused eighth word.
fn ptgi_previous_position(uv: vec2<f32>, depth: f32, correction: f32, view_index: u32) -> vec3<f32> {
    let view = view_buffer[view_index];
    let projection = view.prev_projection_matrix;
    let previous_view = view.prev_view_matrix;
    if abs(projection[3].w) >= 0.5 {
        let forward = (vec4<f32>(0.0, 0.0, -1.0, 0.0) * previous_view).xyz;
        return reconstruct_prev_world_position(uv, depth, view_index) + forward * correction;
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let local_ray = vec3<f32>((ndc + projection[2].xy) / vec2<f32>(projection[0].x, projection[1].y), -1.0);
    let ray = (vec4<f32>(local_ray, 0.0) * previous_view).xyz;
    let origin = (vec4<f32>(-previous_view[3].xyz, 0.0) * previous_view).xyz;
    return origin + ray * (projection[3].z / (depth + projection[2].z) + correction);
}
