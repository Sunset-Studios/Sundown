@group(1) @binding(0) var input_texture: texture_2d<f32>;
@group(1) @binding(1) var output_texture: texture_storage_2d<r32float, write>;

// Include overlapping odd-sized source cells and a one-pixel guard at the
// first level for the continuous depth plane reconstructed from adjacent taps.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if any(gid.xy >= size) { return; }
    let src_size = textureDimensions(input_texture);
    let src_min = vec2<i32>(gid.xy * src_size / size);
    let src_max = vec2<i32>(((gid.xy + 1u) * src_size + size - 1u) / size);
#if SSR_DEPTH_BASE
    let lo = max(src_min - 1, vec2<i32>(0));
    let hi = min(src_max + 1, vec2<i32>(src_size));
#else
    let lo = src_min;
    let hi = src_max;
#endif
    var closest = 1.0;
    for (var y = lo.y; y < hi.y; y++) {
        for (var x = lo.x; x < hi.x; x++) {
            closest = min(closest, textureLoad(input_texture, vec2<i32>(x, y), 0).r);
        }
    }
    textureStore(output_texture, vec2<i32>(gid.xy), vec4<f32>(closest));
}
