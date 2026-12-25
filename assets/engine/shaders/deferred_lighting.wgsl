#include "common.wgsl"
#include "lighting_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"
#include "shadow/shadows_sampling.wgsl"

// ------------------------------------------------------------------------------------
// Buffers
// ------------------------------------------------------------------------------------ 

@group(1) @binding(0) var skybox_texture: texture_2d<f32>;
@group(1) @binding(1) var albedo_texture: texture_2d<f32>;
@group(1) @binding(2) var smra_texture: texture_2d<f32>;
@group(1) @binding(3) var normal_texture: texture_2d<f32>;
@group(1) @binding(4) var motion_emissive_texture: texture_2d<f32>;
@group(1) @binding(5) var depth_texture: texture_2d<f32>;
@group(1) @binding(6) var<storage, read> dense_lights_buffer: DenseLightsBuffer;

#if GI_ENABLED
  @group(1) @binding(7) var gi_direct_texture: texture_2d<f32>;
  @group(1) @binding(8) var gi_indirect_diffuse_texture: texture_2d<f32>;
  @group(1) @binding(9) var gi_indirect_specular_texture: texture_2d<f32>;
  #if SHADOWS_ENABLED
    @group(1) @binding(10) var<storage, read> shadow_atlas_depth: array<u32>;
    @group(1) @binding(11) var page_table: texture_storage_2d_array<r32uint, read>;
    @group(1) @binding(12) var page_offset: texture_storage_2d_array<rgba32float, read>;
    @group(1) @binding(13) var<uniform> vsm_settings: ASVSMSettings;
    @group(1) @binding(14) var visibility_entity_texture: texture_2d<u32>;
    @group(1) @binding(15) var visibility_surface_texture: texture_2d<u32>;
    #if AO_ENABLED
      @group(1) @binding(16) var ao_texture: texture_2d<f32>;
      @group(1) @binding(17) var bent_normal_texture: texture_2d<f32>;
    #endif
  #else
    #if AO_ENABLED
      @group(1) @binding(10) var ao_texture: texture_2d<f32>;
      @group(1) @binding(11) var bent_normal_texture: texture_2d<f32>;
    #endif
  #endif
#else
  #if SHADOWS_ENABLED
    @group(1) @binding(7) var<storage, read> shadow_atlas_depth: array<u32>;
    @group(1) @binding(8) var page_table: texture_storage_2d_array<r32uint, read>;
    @group(1) @binding(9) var page_offset: texture_storage_2d_array<rgba32float, read>;
    @group(1) @binding(10) var<uniform> vsm_settings: ASVSMSettings;
    @group(1) @binding(11) var visibility_entity_texture: texture_2d<u32>;
    @group(1) @binding(12) var visibility_surface_texture: texture_2d<u32>;

    #if AO_ENABLED
      @group(1) @binding(13) var ao_texture: texture_2d<f32>;
      @group(1) @binding(14) var bent_normal_texture: texture_2d<f32>;
    #endif
  #else
    #if AO_ENABLED
      @group(1) @binding(7) var ao_texture: texture_2d<f32>;
      @group(1) @binding(8) var bent_normal_texture: texture_2d<f32>;
    #endif
  #endif
#endif

// ------------------------------------------------------------------------------------
// Data Structures
// ------------------------------------------------------------------------------------ 

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Negative alpha marks diffuse pixels for in-place replacement after diffusion.
// Other pixels already contain final lighting and require no resolve or copy.
#if SSS_ENABLED
struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) sharp: vec4<f32>,
};
#else
struct FragmentOutput {
    @location(0) color: vec4<f32>,
};
#endif

// ------------------------------------------------------------------------------------
// Helper Functions
// ------------------------------------------------------------------------------------

// ------------------------------------------------------------------------------------
// Vertex Shader
// ------------------------------------------------------------------------------------ 

@vertex
fn vs(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32
) -> VertexOutput {
    var output: VertexOutput;

    output.position = vertex_position4(vertex_buffer[vi]);
    output.uv = vertex_uv(vertex_buffer[vi]);

    return output;
}

// ------------------------------------------------------------------------------------
// Fragment Shader
// ------------------------------------------------------------------------------------ 

@fragment
fn fs(v_out: VertexOutput) -> FragmentOutput {
    let uv = vec2<f32>(v_out.uv);

    var tex_albedo = textureSample(albedo_texture, global_sampler, uv);
    var albedo = tex_albedo.rgb;

    let pixel = vec2<i32>(v_out.position.xy);
    let tex_motion = textureLoad(motion_emissive_texture, pixel, 0);
    var emissive = tex_motion.w;

    var tex_normal = textureLoad(normal_texture, pixel, 0);
    var normal = tex_normal.xyz;
    var normal_length = length(normal);
    let normalized_normal = normal / max(normal_length, 1e-6);
    let lit = tex_normal.w > 0.0 && normal_length > 0.0;

    let view_index = u32(frame_info.view_index);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let screen_uv = coord_to_uv(pixel, textureDimensions(depth_texture));
    let position = visibility_reconstruct_corrected_position(screen_uv, depth, tex_motion.z, view_index);
#if SHADOWS_ENABLED
    let receiver_plane = vsm_receiver_plane(position, pixel, view_index);
#endif
    var position4 = vec4<f32>(position, 1.0);
    var view_dir = normalize(view_buffer[view_index].view_position.xyz - position);

    let projection = view_buffer[view_index].projection_matrix;
    let depth_scale = max(1e-6, select(abs(depth + projection[2].z), abs(projection[2].z), abs(projection[3].w) >= 0.5));
    let variance = specular_variance(dpdxFine(normalized_normal), dpdxFine(depth), depth_scale) + specular_variance(dpdyFine(normalized_normal), dpdyFine(depth), depth_scale);

    var output: FragmentOutput;
    if !lit {
        let tex_sky = textureSampleLevel(skybox_texture, global_sampler, uv, 0.0);
        output.color = vec4<f32>(tex_sky.rgb * mix(vec3<f32>(1.0), albedo, tex_albedo.a) + emissive * albedo, 1.0);
        return output;
    }
    let tex_smra = textureLoad(smra_texture, pixel, 0);
    var roughness = tex_smra.g;
    let material_ao = tex_smra.a;
    var ao = material_ao;
    var bent_normal = normalized_normal;

#if AO_ENABLED
    ao *= textureSampleLevel(ao_texture, non_filtering_sampler, uv, 0.0).r;
    bent_normal = textureSampleLevel(bent_normal_texture, non_filtering_sampler, uv, 0.0).xyz;
#endif

    var color = emissive * albedo;
    let bits = layer_bits(tex_normal.w);
    let surface = prepare_surface(albedo, tex_smra, dot(normalized_normal, view_dir), bits);
#if SSS_ENABLED
    var scattered = vec3<f32>(0.0);
#endif
    let direct_surface = filter_direct_specular(surface, variance);
    let ambient = vec3<f32>(0.2);
    var diffuse_ao = ao;
    var gi_indirect_diffuse = ambient;
    var gi_indirect_specular = vec3<f32>(0.0);
#if GI_ENABLED
    gi_indirect_specular = textureSampleLevel(gi_indirect_specular_texture, global_sampler, uv, 0.0).rgb;
  #if GI_INCLUDES_AO
    // RTGI alpha counts supported samples. A measured black surface is not a missing estimate.
    let irradiance = textureLoad(gi_indirect_diffuse_texture, pixel, 0);
    gi_indirect_diffuse = select(ambient, irradiance.rgb, irradiance.a > 0.0);
    diffuse_ao = select(ao, material_ao, irradiance.a > 0.0);
  #else
    let irradiance = textureSampleLevel(gi_indirect_diffuse_texture, global_sampler, uv, 0.0);
    gi_indirect_diffuse = irradiance.rgb;
  #endif
#endif

    // Only use split GI as *indirect* when doing classic deferred direct lighting.
    let num_lights = dense_lights_buffer.header.light_count;
    for (var light_index = 0u; light_index < num_lights; light_index++) {
        var light = dense_lights_buffer.lights[light_index];
        let light_view_index = u32(light.view_index);
        let light_shadow_index = u32(light.shadow_index);
        let light_dir = get_light_dir(light, position);

        let attenuation = get_light_attenuation(light, position);
        if attenuation <= 0.0 || (surface.layers.transmission == 0.0 && dot(normalized_normal, light_dir) <= 0.0) {
            continue;
        }
        var shadow_factor = 0.0;
#if SHADOWS_ENABLED
        if (light.shadow_casting > 0.0 && light.shadow_index >= 0.0 && light.view_index >= 0.0) {
            let filter_res = vsm_sample_shadow(position4, receiver_plane, light_view_index, light_shadow_index, page_table, page_offset, vsm_settings);
            shadow_factor = 1.0 - select(1.0, filter_res.depth, filter_res.valid);
        }
#endif

        let radiance = light.color.rgb * (light.intensity * attenuation * (1.0 - shadow_factor));
#if SSS_ENABLED
        let response = evaluate_lobes(direct_surface, normalized_normal, view_dir, light_dir);
        scattered += response.diffuse * radiance;
        color += response.specular * radiance;
#else
        color += evaluate_surface(direct_surface, normalized_normal, view_dir, light_dir) * radiance;
#endif
    }

    let broad = smoothstep(0.5, 0.7, roughness);
    let diffuse = surface.diffuse * (1.0 - surface.reflected);
    let reflection = reflect(-view_dir, normalized_normal);
    let horizon = saturate(1.0 + dot(reflection, bent_normal));
    let specular_ao = compute_specular_occlusion(ao, surface.nv, roughness) * horizon * horizon;
    let coat = surface.layers.coat * f_schlick_scalar(0.04, 1.0, surface.nv);
    let indirect = (1.0 - coat) * gi_indirect_diffuse * diffuse_ao;
#if SSS_ENABLED
    scattered += diffuse * indirect;
    color += broad * surface.reflected * indirect;
    if ((bits & 7u) == 0u && (bits & 56u) != 0u && tex_smra.b < 1.0) {
        let view_depth = abs((view_buffer[view_index].view_matrix * position4).z);
        output.color = vec4<f32>(scattered, -min(view_depth, 65504.0));
        let inv_radius = f32(128u >> ((bits >> 3u) & 7u));
        output.sharp = vec4<f32>(color + gi_indirect_specular * specular_ao, inv_radius);
        return output;
    } else {
        color += scattered;
    }
#else
    color += (diffuse + broad * surface.reflected) * indirect;
#endif
    color += gi_indirect_specular * specular_ao;
    output.color = vec4<f32>(color, 1.0);
    return output;
}
