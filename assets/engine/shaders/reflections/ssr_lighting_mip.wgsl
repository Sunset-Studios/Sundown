#include "common.wgsl"

@group(1) @binding(0) var input_texture: texture_2d<f32>;
@group(1) @binding(1) var output_texture: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let size = textureDimensions(output_texture);
    if any(global_id.xy >= size) { return; }

    let input_texel_size = 1.0 / vec2<f32>(textureDimensions(input_texture));
    let output_texel_size = 1.0 / vec2<f32>(size);
    let uv = (vec2<f32>(global_id.xy) + 0.5) * output_texel_size;

    let c00 = textureSampleLevel(input_texture, non_filtering_sampler, uv + vec2<f32>(-0.5 * input_texel_size.x, -0.5 * input_texel_size.y), 0.0).rgb;
    let c10 = textureSampleLevel(input_texture, non_filtering_sampler, uv + vec2<f32>( 0.5 * input_texel_size.x, -0.5 * input_texel_size.y), 0.0).rgb;
    let c01 = textureSampleLevel(input_texture, non_filtering_sampler, uv + vec2<f32>(-0.5 * input_texel_size.x,  0.5 * input_texel_size.y), 0.0).rgb;
    let c11 = textureSampleLevel(input_texture, non_filtering_sampler, uv + vec2<f32>( 0.5 * input_texel_size.x,  0.5 * input_texel_size.y), 0.0).rgb;

    let color = 0.25 * (c00 + c10 + c01 + c11);
    textureStore(output_texture, global_id.xy, vec4<f32>(color, 1.0));
}
