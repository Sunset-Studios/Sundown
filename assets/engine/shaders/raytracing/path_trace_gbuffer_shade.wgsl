// =============================================================================
// Path Tracer - G-Buffer Initial Shade Pass (Simple Monte Carlo)
// =============================================================================
// Dedicated pass for G-buffer first hit shading (bounce 0).
// - Runs once after init, before main bounce loop
// - Evaluates emissive and sets up direct lighting shadow rays
// - Spawns the first indirect bounce ray using BRDF sampling
// =============================================================================

#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "lighting_common.wgsl"
#include "postprocess_common.wgsl"
#include "sky_common.wgsl"

const MAX_NEE_LUMINANCE = 10.0;
const MAX_RADIANCE_LUMINANCE = 10.0;

// ─────────────────────────────────────────────────────────────────────────────
// Demodulation Helper - Safely divides radiance by albedo
// ─────────────────────────────────────────────────────────────────────────────
fn demodulate(radiance: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    // Prevent division by very small values while preserving color ratios
    let safe_albedo = max(albedo, vec3<f32>(0.001));
    return radiance / safe_albedo;
}

// ─────────────────────────────────────────────────────────────────────────────
// Structures
// ─────────────────────────────────────────────────────────────────────────────
struct PathTracerParams {
    max_bounces: u32,
    reset_accum_flag: u32,
    use_gbuffer: u32,
    trace_rate: u32,
    frame_phase: u32,
    samples_per_pixel: u32,
    sample_index: u32,
    sampling_tile_width: u32,
    max_accumulation_frames: u32,
};

struct PathState {
    origin_tmin: vec4<f32>,
    direction_tmax: vec4<f32>,
    normal_section_index: vec4<f32>,
    state_u32: vec4<u32>,
    // In flight, xyz holds extra diffuse sky gain until a hit replaces it with tangent data.
    hit_attr0: vec4<f32>,
    hit_attr1: vec4<f32>,
    shadow_origin: vec4<f32>,
    shadow_direction: vec4<f32>,
    shadow_radiance: vec4<f32>,
    path_weight: vec4<f32>,
    rng_sample_count: vec4<f32>,
    accumulated_radiance: vec4<f32>,
    primary_albedo: vec4<f32>,
};

// ─────────────────────────────────────────────────────────────────────────────
// Bindings
// ─────────────────────────────────────────────────────────────────────────────
@group(1) @binding(0) var<uniform> pt_params: PathTracerParams;
@group(1) @binding(1) var<uniform> scene_lighting_data: SceneLightingData;
@group(1) @binding(2) var<storage, read_write> path_state: array<PathState>;
@group(1) @binding(3) var<storage, read> dense_lights_buffer: DenseLightsBuffer;
@group(1) @binding(4) var skybox_texture: texture_cube<f32>;
@group(1) @binding(5) var output_tex: texture_storage_2d<rgba16float, write>;

// =============================================================================
// Main Compute Shader
// =============================================================================
@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = textureDimensions(output_tex);
    let pixel_coords = compute_phased_pixel_coords(
        gid.x,
        res,
        pt_params.trace_rate,
        pt_params.frame_phase,
        pt_params.sampling_tile_width
    );

    if pixel_coords.x >= res.x || pixel_coords.y >= res.y { return; }

    let pixel_index = pixel_coords.y * res.x + pixel_coords.x;
    
    // Get sun direction for sky evaluation
    let light_view_index = u32(scene_lighting_data.view_index);
    let sun_dir = normalize(-view_buffer[light_view_index].view_direction.xyz);

    // ─────────────────────────────────────────────────────────────────────────
    // Handle sky miss - ray escaped the scene (primary ray hit sky directly)
    // ─────────────────────────────────────────────────────────────────────────
    if path_state[pixel_index].state_u32.w != 0x0u {
        let ray_dir = normalize(path_state[pixel_index].direction_tmax.xyz);
        
        // Evaluate environment radiance
        let sky_radiance = sample_environment(
            ray_dir, 
            sun_dir, 
            scene_lighting_data,
            skybox_texture,
            true,
        );
        
        // Sky directly visible - no demodulation needed since primary_albedo is (1,1,1) for sky hits
        let sky_contrib = safe_clamp_vec3_max(sky_radiance, MAX_RADIANCE_LUMINANCE);
        path_state[pixel_index].accumulated_radiance                   += vec4<f32>(sky_contrib, 0.0);
        
        // Mark path as complete
        path_state[pixel_index].state_u32.y = 0u;

        return;
    }
    
    // ─────────────────────────────────────────────────────────────────────────
    // Read pre-computed material properties from G-buffer
    // ─────────────────────────────────────────────────────────────────────────
    let albedo = path_state[pixel_index].hit_attr0.rgb;
    let roughness = path_state[pixel_index].hit_attr0.w;
    let metallic = path_state[pixel_index].hit_attr1.x;
    let reflectance = path_state[pixel_index].hit_attr1.y;
    let emissive = path_state[pixel_index].hit_attr1.z;

    let hit_pos = path_state[pixel_index].origin_tmin.xyz;
    let n = path_state[pixel_index].normal_section_index.xyz;
    let spawn_normal = path_state[pixel_index].shadow_origin.xyz;
    let spawn_bias = path_state[pixel_index].shadow_origin.w;
    let spawn_origin = hit_pos + spawn_normal * spawn_bias;

    let v_dir = -normalize(path_state[pixel_index].direction_tmax.xyz);
    
    // ─────────────────────────────────────────────────────────────────────────
    // Emissive Contribution (camera direct hit) - Demodulated
    // ─────────────────────────────────────────────────────────────────────────
    // Store emissive without albedo; albedo will be reapplied in output pass
    let primary_albedo = path_state[pixel_index].primary_albedo.xyz;
    if emissive > 0.0 {
        let emissive_radiance = emitted_radiance(albedo, emissive);
        // Demodulate: divide by primary albedo since output will multiply it back
        let demod_emissive = demodulate(emissive_radiance, primary_albedo);
        let emissive_contrib = safe_clamp_vec3(demod_emissive * path_state[pixel_index].path_weight.xyz);
        path_state[pixel_index].accumulated_radiance                   += vec4<f32>(emissive_contrib, 0.0);
    }
    
    // ─────────────────────────────────────────────────────────────────────────
    // RNG Setup
    // ─────────────────────────────────────────────────────────────────────────
    var rng = u32(path_state[pixel_index].rng_sample_count.x);
    if rng == 0u { rng = hash(pixel_index ^ u32(frame_info.frame_index)); } else { rng = random_seed(rng); }
    
    // ─────────────────────────────────────────────────────────────────────────
    // BRDF Setup
    // ─────────────────────────────────────────────────────────────────────────
    let layers = layer_bits(path_state[pixel_index].normal_section_index.w);
    let surface = prepare_surface(albedo, vec4<f32>(reflectance, roughness, metallic, 1.0), dot(v_dir, n), layers);


    // ─────────────────────────────────────────────────────────────────────────
    // Direct Lighting via NEE (sample one light) - Demodulated
    // ─────────────────────────────────────────────────────────────────────────
    let num_lights = dense_lights_buffer.header.light_count;
    if num_lights > 0u {
        rng = random_seed(rng);
        let light_idx = u32(rand_float(rng) * f32(num_lights)) % num_lights;
        let light = dense_lights_buffer.lights[light_idx];

        let light_dir = get_light_dir(light, hit_pos);
        let attenuation = get_light_attenuation(light, hit_pos);

        let brdf = evaluate_surface(surface, n, v_dir, light_dir);

        let raw_light_contrib = brdf * light.color.rgb * light.intensity * attenuation * path_state[pixel_index].path_weight.xyz * f32(num_lights);
        // Demodulate: divide by primary albedo since output will multiply it back
        let demod_light_contrib = demodulate(raw_light_contrib, primary_albedo);
        let light_contrib = safe_clamp_vec3_max(demod_light_contrib, MAX_NEE_LUMINANCE);

        let to_light = select(light_dir, light.position.xyz - spawn_origin, light.light_type != 0.0);
        let light_distance = select(1e30, length(to_light), light.light_type != 0.0);
        path_state[pixel_index].shadow_origin = vec4<f32>(spawn_origin, 0.0001);
        path_state[pixel_index].shadow_direction = vec4<f32>(safe_normalize(to_light), light_distance * 0.999);
        path_state[pixel_index].shadow_radiance = vec4<f32>(light_contrib, f32(dot(spawn_normal, light_dir) > 0.0));
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Sample BRDF for First Bounce
    // ─────────────────────────────────────────────────────────────────────────
    rng = random_seed(rng);
    let r1 = rand_float(rng);
    rng = random_seed(rng);
    let r2 = rand_float(rng);
    rng = random_seed(rng);
    let r3 = rand_float(rng);

    let proposal = sample_surface(surface, n, v_dir, vec3<f32>(r1, r2, r3));
    let next_dir = proposal.xyz;
    let lobes = evaluate_lobes(surface, n, v_dir, next_dir);
    let response = lobes.diffuse + lobes.specular;
    let brdf_value = select(vec3<f32>(0.0), response, proposal.w > 0.0);
    let safe_pdf = max(proposal.w, 1e-12);

    // Monte Carlo estimator: (BRDF * cos(theta)) / PDF
    // Note: evaluate_lobes already includes the cosine term
    // Demodulate: divide BRDF by primary albedo so path_weight doesn't include it
    // This ensures all subsequent bounce contributions are also demodulated
    let demod_brdf = demodulate(brdf_value, primary_albedo);
    let throughput_update = select(vec3<f32>(0.0), demod_brdf / safe_pdf, dot(spawn_normal, next_dir) > 0.0);
    let new_path_weight = path_state[pixel_index].path_weight.xyz * throughput_update;

    path_state[pixel_index].hit_attr0 = vec4<f32>(diffuse_sky_gain(lobes.diffuse, response), 0.0);
    path_state[pixel_index].path_weight = vec4<f32>(new_path_weight, 0.0);
    path_state[pixel_index].origin_tmin = vec4<f32>(spawn_origin, 0.0001);
    path_state[pixel_index].direction_tmax = vec4<f32>(next_dir, 1e30);
    path_state[pixel_index].state_u32.x = 1u; // Move to bounce 1
    path_state[pixel_index].state_u32.y = u32(any(new_path_weight > vec3<f32>(0.0)));
    path_state[pixel_index].state_u32.w = 0xffffffffu; // Mark as needing intersection test
    path_state[pixel_index].rng_sample_count.x = f32(rng);
}
