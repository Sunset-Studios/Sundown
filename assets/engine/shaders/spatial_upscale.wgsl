#include "common.wgsl"

@group(1) @binding(0) var input_texture: texture_2d<f32>;

// Five taps estimate edge direction; two more sample along the edge without a second pass.
@fragment
fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(input_texture));
    let dx = vec2<f32>(texel.x, 0.0);
    let dy = vec2<f32>(0.0, texel.y);
    let center = textureSampleLevel(input_texture, clamped_sampler, uv, 0.0);
    let left = textureSampleLevel(input_texture, clamped_sampler, uv - dx, 0.0).rgb;
    let right = textureSampleLevel(input_texture, clamped_sampler, uv + dx, 0.0).rgb;
    let top = textureSampleLevel(input_texture, clamped_sampler, uv - dy, 0.0).rgb;
    let bottom = textureSampleLevel(input_texture, clamped_sampler, uv + dy, 0.0).rgb;

    let low = min(center.rgb, min(min(left, right), min(top, bottom)));
    let high = max(center.rgb, max(max(left, right), max(top, bottom)));
    let gradient = vec2<f32>(luminance(right - left), luminance(bottom - top));
    let energy = dot(gradient, gradient);
    let tangent = vec2<f32>(-gradient.y, gradient.x) * inverseSqrt(energy + 0.0001);
    let offset = tangent * texel * 0.65;
    let along_a = textureSampleLevel(input_texture, clamped_sampler, uv - offset, 0.0).rgb;
    let along_b = textureSampleLevel(input_texture, clamped_sampler, uv + offset, 0.0).rgb;

    let contrast = luminance(high - low);
    let coherence = saturate(energy / (contrast * contrast + 0.0001));
    let edge = coherence * smoothstep(0.012, 0.06, contrast);
    let mean = (left + right + top + bottom) * 0.25;
    let detail = center.rgb - mean;
    let noise = (1.0 - coherence) * (1.0 - smoothstep(0.015, 0.055, contrast));
    let sharpen = mix(0.28, 0.66, edge);
    let gain = mix(sharpen, -0.45, noise);
    let reconstructed = mix(center.rgb, (along_a + along_b) * 0.5, 0.3 * edge);
    return vec4<f32>(clamp(reconstructed + gain * detail, low, high), center.a);
}
