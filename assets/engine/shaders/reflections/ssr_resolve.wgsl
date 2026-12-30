#include "common.wgsl"
#include "lighting_common.wgsl"
#include "reflections/ssr_common.wgsl"

@group(1) @binding(0) var raycast_hit_texture: texture_2d<f32>;
@group(1) @binding(1) var gbuffer_normal: texture_2d<f32>;
@group(1) @binding(2) var depth_texture: texture_2d<f32>;
@group(1) @binding(3) var gbuffer_smra: texture_2d<f32>;
@group(1) @binding(4) var lighting_history_texture: texture_2d<f32>;
@group(1) @binding(5) var motion_emissive_texture: texture_2d<f32>;
@group(1) @binding(6) var gbuffer_albedo: texture_2d<f32>;
@group(1) @binding(7) var out_resolve: texture_storage_2d<rgba16float, write>;
#if PTGI_REFLECTION_SOURCE
@group(1) @binding(8) var direct_specular_texture: texture_2d<f32>;
#endif

// Average bounded travel fractions so sky rays cannot dominate nearby hits.
@compute @workgroup_size(8, 8, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = textureDimensions(out_resolve);
    if any(gid.xy >= resolution) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let smra = textureLoad(gbuffer_smra, coord, 0);
    let roughness = clamp(smra.g, 0.0, 1.0);
    let normal_data = textureLoad(gbuffer_normal, coord, 0);
    let normal = normal_data.xyz;
    let strength = ssr_strength(smra, normal);
    if strength == 0.0 {
        textureStore(out_resolve, coord, vec4<f32>(0.0));
        return;
    }

    let mirror = roughness <= SSR_MIRROR_ROUGHNESS;
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(resolution);
    let spread = smoothstep(0.0, 0.3, roughness);
    let phase = 0.25 + 0.5 * vec2<f32>(ssr_glossy_phase());
    let grid = (vec2<f32>(gid.xy) + 0.5) * 0.5 - mix(phase, vec2<f32>(0.5), spread);
    let depth = textureLoad(depth_texture, coord, 0).r;
    let view_index = u32(frame_info.view_index);
    let position = reconstruct_world_position(uv, depth, view_index);
    let to_eye = view_buffer[view_index].view_position.xyz - position;
    let eye_distance = max(length(to_eye), 1e-5);
    let view_dir = to_eye / eye_distance;
    let projection = view_buffer[view_index].projection_matrix;
    let tolerance = ssr_depth_tolerance(depth, projection);
    var hit_ratio = 0.0;
    let max_mip = f32(textureNumLevels(lighting_history_texture) - 1u);
    var resolved = vec3<f32>(0.0);
    var total = 0.0;
    var compatible_sum = vec3<f32>(0.0);
    var compatible_total = 0.0;
    var compatible_ratio = 0.0;
#if PTGI_REFLECTION_SOURCE
    var direct_sum = vec3<f32>(0.0);
    var compatible_direct = vec3<f32>(0.0);
#endif
    for (var i = 0u; i< select(4u, 1u, mirror); i++) {
        var receiver = coord;
        var weight = 1.0;
        let corner = vec2<i32>(i32(i & 1u), i32(i >> 1u));
        if !mirror {
            let cell = clamp(vec2<i32>(floor(grid)) + corner, vec2<i32>(0), vec2<i32>((resolution - 1u) / 2u));
            receiver = vec2<i32>(ssr_glossy_receiver(vec2<u32>(cell), resolution));
        }
        let hit = textureLoad(raycast_hit_texture, receiver, 0);
#if PTGI_REFLECTION_SOURCE
        var direct = vec3<f32>(0.0);
        if !mirror { direct = textureLoad(direct_specular_texture, receiver / 2, 0).rgb; }
        if hit.a == 0.0 && all(direct <= vec3<f32>(0.0)) { continue; }
        let travel = select(abs(hit.a), 65504.0, hit.a == 0.0);
#else
        if hit.a == 0.0 {
            continue;
        }
        let travel = abs(hit.a);
#endif
        let ratio = travel / (eye_distance + travel);
        if !mirror {
            let tap_normal = textureLoad(gbuffer_normal, receiver, 0).xyz;
            let tap_depth = textureLoad(depth_texture, receiver, 0).r;
            let agreement = smoothstep(mix(0.92, 0.7, spread), 0.96, dot(normal, tap_normal));
            let proximity = 1.0 - smoothstep(0.25 * tolerance, tolerance, abs(depth - tap_depth));
            let bilinear = 1.0 - abs(fract(grid) - vec2<f32>(corner));
            let kernel = mix(bilinear, vec2<f32>(0.5), spread * smoothstep(0.0, 0.1, ratio));
            weight = kernel.x * kernel.y * agreement * proximity;
            if weight == 0.0 {
                continue;
            }
        }

        var color = hit.rgb;
#if PTGI_REFLECTION_SOURCE
        if hit.a == 0.0 { color = vec3<f32>(0.0); }
#endif
        if hit.a > 0.0 {
            let hit_coord = uv_to_coord(hit.xy, resolution);
            let motion = textureLoad(motion_emissive_texture, hit_coord, 0).xy;
            let history_uv = hit.xy + vec2<f32>(-0.5, 0.5) * motion;
            let valid_history = textureLoad(depth_texture, hit_coord, 0).r < 1.0 && all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0));
            if !valid_history {
#if PTGI_REFLECTION_SOURCE
                if all(direct <= vec3<f32>(0.0)) { continue; }
                color = vec3<f32>(0.0);
#else
                continue;
#endif
            } else {
                let footprint = length((hit.xy - uv) * vec2<f32>(resolution));
                let mip = min(log2(max(1.0, roughness * roughness * footprint)), max_mip);
                color = textureSampleLevel(lighting_history_texture, clamped_sampler, history_uv, mip).rgb;
            }
        }
        hit_ratio = hit_ratio + weight * ratio;
        total = total + weight;
        resolved = resolved + color * weight;
#if PTGI_REFLECTION_SOURCE
        direct_sum += direct * weight;
#endif
        if roughness <= 0.2 && !mirror {
            let tap_smra = textureLoad(gbuffer_smra,receiver,0);
            let alpha_ratio = abs(log2(max(tap_smra.g * tap_smra.g,0.0004) / max(roughness * roughness,0.0004)));
            let material = (1.0 - smoothstep(0.35,1.2,alpha_ratio)) * (1.0 - smoothstep(0.03,0.2,abs(tap_smra.b - smra.b)));
            let w = weight * material;
            compatible_sum   += color * w;
            compatible_total   += w;
            compatible_ratio   += ratio * w;
#if PTGI_REFLECTION_SOURCE
            compatible_direct += direct * w;
#endif
        }
    }
    if total < 1e-4 {
        textureStore(out_resolve, coord, vec4<f32>(0.0));
        return;
    }
    if compatible_total > 0.0 {
        let use_compatible = smoothstep(0.1,0.35,compatible_total / total);
        resolved = mix(resolved,compatible_sum * (total / compatible_total),use_compatible);
        hit_ratio = mix(hit_ratio,compatible_ratio * (total / compatible_total),use_compatible);
#if PTGI_REFLECTION_SOURCE
        direct_sum = mix(direct_sum,compatible_direct * (total / compatible_total),use_compatible);
#endif
    }
    let albedo = textureLoad(gbuffer_albedo, coord, 0).rgb;
    let surface = prepare_surface(albedo, smra, dot(normal, view_dir), layer_bits(normal_data.w));
    let coat = surface.layers.coat * f_schlick_scalar(0.04, 1.0, surface.nv);
    let broad_weight = 1.0 - smoothstep(0.5, 0.7, roughness);
    let brdf = mix(surface.reflected, vec3<f32>(1.0), coat) * broad_weight;
#if PTGI_REFLECTION_SOURCE
    textureStore(out_resolve, coord, vec4<f32>((resolved * brdf + direct_sum * broad_weight) / total, ssr_pack_support(strength, hit_ratio / total)));
#else
    textureStore(out_resolve, coord, vec4<f32>(resolved / total * brdf, ssr_pack_support(strength, hit_ratio / total)));
#endif
}
