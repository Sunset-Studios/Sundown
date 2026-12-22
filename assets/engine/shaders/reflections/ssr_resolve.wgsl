#include "common.wgsl"
#include "reflections/ssr_common.wgsl"

@group(1) @binding(0) var raycast_hit_texture: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var gbuffer_smra: texture_2d<f32>;
@group(1) @binding(4) var lighting_history_texture: texture_2d<f32>;
@group(1) @binding(5) var motion_emissive_texture: texture_2d<f32>;
@group(1) @binding(6) var gbuffer_albedo: texture_2d<f32>;
@group(1) @binding(7) var out_resolve: texture_storage_2d<rgba16float, write>;

// Analytic split-sum GGX fit for the receiver, independent of which path supplied radiance.
fn ssr_brdf(smra: vec4<f32>, albedo: vec3<f32>, n_dot_v: f32) -> vec3<f32> {
    let f0 = mix(vec3<f32>(0.16 * smra.r * smra.r), albedo, smra.b);
    let fit = smra.g * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let grazing = min(fit.x * fit.x, exp2(-9.28 * n_dot_v)) * fit.x + fit.y;
    let scale_bias = vec2<f32>(-1.04, 1.04) * grazing + fit.zw;
    let directional = 1.0 - smoothstep(0.5, 0.7, smra.g);
    return saturate(f0 * scale_bias.x + scale_bias.y) * directional;
}

// Both paths sample GGX at trace time. Reconstruct one footprint across the
// signed hit encoding. Estimate eye distance / convex radius from the same
// normal taps. The mirror equation adds twice that curvature to inverse
// normalized image distance; flat receivers retain the original projection.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = textureDimensions(out_resolve);
    if any(gid.xy >= resolution) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let smra = textureLoad(gbuffer_smra, coord, 0);
    let roughness = clamp(smra.g, 0.0, 1.0);
    let normal = textureLoad(gbuffer_normal, coord, 0).xyz;
    let strength = ssr_strength(smra, normal);
    if strength == 0.0 {
        textureStore(out_resolve, coord, vec4<f32>(0.0));
        return;
    }

    let trace_size = textureDimensions(raycast_hit_texture);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(resolution);
    let spread = smoothstep(0.0, 0.3, roughness);
    let grid = uv * vec2<f32>(trace_size) - mix(ssr_receiver_offset(), vec2<f32>(0.5), spread);
    let depth = textureLoad(depth_texture, coord, 0).r;
    let view_index = u32(frame_info.view_index);
    let position = reconstruct_world_position(uv, depth, view_index);
    let to_eye = view_buffer[view_index].view_position.xyz - position;
    let eye_distance = max(length(to_eye), 1e-5);
    let view_dir = to_eye / eye_distance;
    let projection = view_buffer[view_index].projection_matrix;
    let tolerance = ssr_depth_tolerance(depth, projection);
    let pixel_angle = vec2<f32>(2.0, -2.0) / (vec2<f32>(resolution) * vec2<f32>(projection[0].x, projection[1].y));
    var normal_slope = 0.0;
    var baseline = 0.0;
    var parallax = 0.0;

    let max_mip = f32(textureNumLevels(lighting_history_texture) - 1u);
    var resolved = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        let tap = clamp(vec2<i32>(floor(grid)) + corner, vec2<i32>(0), vec2<i32>(trace_size) - 1);
        let hit = textureLoad(raycast_hit_texture, tap, 0);
        if hit.a == 0.0 {
            continue;
        }
        let receiver = ssr_receiver(vec2<u32>(tap), trace_size, resolution);
        let tap_normal = textureLoad(gbuffer_normal, receiver, 0).xyz;
        let tap_depth = textureLoad(depth_texture, receiver, 0).r;
        let agreement = smoothstep(0.7, 0.96, dot(normal, tap_normal));
        let proximity = 1.0 - smoothstep(0.25 * tolerance, tolerance, abs(depth - tap_depth));
        let delta = vec2<f32>(receiver - coord) * pixel_angle;
        let bend = (view_buffer[view_index].view_matrix * vec4<f32>(tap_normal - normal, 0.0)).xy;
        normal_slope     += agreement * proximity * dot(bend, delta);
        baseline     += agreement * proximity * dot(delta, delta);
        let bilinear = 1.0 - abs(fract(grid) - vec2<f32>(corner));
        let kernel = mix(bilinear, vec2<f32>(0.5), spread);
        let weight = kernel.x * kernel.y * agreement * proximity;
        if weight == 0.0 {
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
        let travel = abs(hit.a);
        parallax = parallax + weight * travel / (eye_distance + travel);
        total = total + weight;
        resolved = resolved + color * weight;
    }
    if total < 1e-4 {
        textureStore(out_resolve, coord, vec4<f32>(0.0));
        return;
    }
    let albedo = textureLoad(gbuffer_albedo, coord, 0).rgb;
    let brdf = ssr_brdf(smra, albedo, saturate(dot(normal, view_dir)));
    let curvature = max(normal_slope, 0.0) / max(baseline, 1e-10);
    let image_fraction = parallax / (total + 2.0 * curvature * parallax);
    textureStore(out_resolve, coord, vec4<f32>(resolved / total * brdf, ssr_pack_support(strength, image_fraction)));
}
