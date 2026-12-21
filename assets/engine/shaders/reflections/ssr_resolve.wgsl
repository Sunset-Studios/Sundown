#include "common.wgsl"

@group(1) @binding(0) var raycast_hit_texture: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var gbuffer_smra: texture_2d<f32>;
@group(1) @binding(4) var lighting_history_texture: texture_2d<f32>;
@group(1) @binding(5) var motion_emissive_texture: texture_2d<f32>;
@group(1) @binding(6) var out_resolve: texture_storage_2d<rgba16float, write>;

// Both paths sample GGX at trace time. Reconstruct one footprint across the
// signed hit encoding rather than switching estimators at the center pixel.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = textureDimensions(out_resolve);
    if any(gid.xy >= resolution) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let smra = textureLoad(gbuffer_smra, coord, 0);
    let roughness = clamp(smra.g, 0.0, 1.0);
    let strength = (1.0 - roughness) * max(smra.r, smra.b);
    let normal = textureLoad(gbuffer_normal, coord, 0).xyz;
    if roughness >= 0.7 || strength <= 0.001 || dot(normal, normal) < 1e-5 {
        textureStore(out_resolve, coord, vec4<f32>(0.0));
        return;
    }

    let trace_size = textureDimensions(raycast_hit_texture);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(resolution);
    let grid = uv * vec2<f32>(trace_size) - 0.5;
    let depth = textureLoad(depth_texture, coord, 0).r;
    let max_mip = f32(textureNumLevels(lighting_history_texture) - 1u);
    var resolved = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let tap = clamp(vec2<i32>(floor(grid)) + corner, vec2<i32>(0), vec2<i32>(trace_size) - 1);
        let tap_uv = (vec2<f32>(tap) + 0.5) / vec2<f32>(trace_size);
        let receiver = uv_to_coord(tap_uv, resolution);
        let tap_normal = textureLoad(gbuffer_normal, receiver, 0).xyz;
        let tap_depth = textureLoad(depth_texture, receiver, 0).r;
        let agreement = smoothstep(0.7, 0.96, dot(normal, tap_normal));
        let proximity = 1.0 - smoothstep(0.001, 0.005, abs(depth - tap_depth));
        let kernel = 1.0 - abs(fract(grid) - vec2<f32>(corner));
        let weight = kernel.x * kernel.y * agreement * proximity;
        total   += weight;
        let hit = textureLoad(raycast_hit_texture, tap, 0);
        if hit.a == 0.0 || weight == 0.0 {
            continue;
        }

        var color = hit.rgb;
        if hit.a > 0.0 {
            let hit_coord = uv_to_coord(hit.xy, resolution);
            if textureLoad(depth_texture, hit_coord, 0).r >= 1.0 {
                continue;
            }
            let motion = textureLoad(motion_emissive_texture, hit_coord, 0).xy;
            let history_uv = hit.xy + vec2<f32>(-0.5, 0.5) * motion;
            if any(history_uv < vec2<f32>(0.0)) || any(history_uv > vec2<f32>(1.0)) {
                continue;
            }
            let footprint = length((hit.xy - uv) * vec2<f32>(resolution));
            let mip = min(log2(max(1.0, roughness * roughness * footprint)), max_mip);
            color = textureSampleLevel(lighting_history_texture, clamped_sampler, history_uv, mip).rgb;
        }
        let confidence = min(strength, abs(hit.a));
        resolved   += color * (confidence * weight / (1.0 + luminance(color)));
    }
    textureStore(out_resolve, coord, vec4<f32>(resolved / max(total, 1e-4), strength));
}
