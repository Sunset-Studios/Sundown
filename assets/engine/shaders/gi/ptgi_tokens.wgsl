struct ReceiverToken {
    position: vec3<f32>,
    normal: vec3<f32>,
    feature: vec4<f32>,
    color: vec4<f32>,
};

fn load_receiver(pixel: vec2<i32>, sample_color: bool) -> ReceiverToken {
    var token: ReceiverToken;
    if any(vec2<u32>(pixel) >= params.resolution) { return token; }
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal.w <= 0.0 || dot(normal.xyz, normal.xyz) < 1e-8 { return token; }
    let view = u32(frame_info.view_index);
    token.position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, params.resolution), depth, textureLoad(motion_texture, pixel, 0).z, view);
    token.normal = safe_normalize(normal.xyz);
    token.feature = vec4<f32>(token.normal, dot(textureLoad(albedo_texture, pixel, 0).rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
    token.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if sample_color { token.color = textureLoad(sparse_texture, select(pixel / 2, pixel, params.primary_sampling == 0u), 0); }
    return token;
}

fn anchor_pixel(tile: vec2<i32>) -> vec2<i32> {
    if params.primary_sampling == 0u {return tile;}
    let phase = ptgi_sample_phase(vec2<u32>(tile), params);
    return min(tile * 2 + vec2<i32>(i32(phase & 1u), i32(phase >> 1u)), vec2<i32>(params.resolution) - 1);
}
