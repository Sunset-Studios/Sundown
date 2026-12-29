const FAR_RATE = 4u;
struct FarReceiver {
    position: vec3<f32>,
    normal: vec3<f32>,
    geometric: vec3<f32>,
    correction: f32,
    lod_error: f32,
    valid: bool,
    planar: bool,
};
fn far_receiver(pixel: vec2<i32>, size: vec2<u32>) -> FarReceiver {
    let depth = textureLoad(depth_texture,pixel,0).r;
    let n = textureLoad(normal_texture,pixel,0);
    if depth >= 1.0 || n.w <= 0.0 || dot(n.xyz,n.xyz) <= 1e-8 {return FarReceiver(vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),0.0,0.0,false,false);}
    let correction = textureLoad(motion_texture,pixel,0).z;
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,correction,u32(frame_info.view_index));
    let normal = safe_normalize(n.xyz);
    let receiver = src_receiver(pixel,size,normal,depth,position,depth_texture,motion_texture);
    return FarReceiver(position,normal,receiver.normal,correction,max(-textureLoad(albedo_texture,pixel,0).a,0.0),true,receiver.planar);
}
fn far_sample_pixel(index: vec2<i32>, size: vec2<u32>) -> vec2<i32> {
    return min(index * i32(FAR_RATE) + i32(FAR_RATE / 2u),vec2<i32>(size) - 1);
}
