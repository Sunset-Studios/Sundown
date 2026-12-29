#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "postprocess_common.wgsl"
#include "sky_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "visibility/visibility_position_correction.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(3) var<storage, read> ray_work: array<RTGIRayWork>;
@group(1) @binding(4) var<uniform> scene_lighting_data: SceneLightingData;
@group(1) @binding(5) var<storage, read> dense_lights_buffer: DenseLightsBuffer;
@group(1) @binding(6) var<storage, read> material_params: array<StandardMaterialParams>;
@group(1) @binding(7) var<storage, read> material_table_offset: array<u32>;
@group(1) @binding(8) var<storage, read> material_palette: array<u32>;
@group(1) @binding(9) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(10) var texture_pool_albedo: texture_2d_array<f32>;
@group(1) @binding(11) var texture_pool_metallic: texture_2d_array<f32>;
@group(1) @binding(12) var texture_pool_emission: texture_2d_array<f32>;
@group(1) @binding(13) var skybox_texture: texture_cube<f32>;
@group(1) @binding(14) var ray_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(15) var texture_pool_roughness: texture_2d_array<f32>;
@group(1) @binding(16) var texture_pool_specular: texture_2d_array<f32>;
@group(1) @binding(17) var texture_pool_ao: texture_2d_array<f32>;
@group(1) @binding(18) var primary_irradiance: texture_2d<f32>;
@group(1) @binding(19) var primary_normal: texture_2d<f32>;
@group(1) @binding(20) var primary_depth: texture_2d<f32>;
@group(1) @binding(21) var primary_motion: texture_2d<f32>;
@group(1) @binding(22) var<uniform> reflection_dispatch: vec4<u32>;

#include "gi/surface_cache_lookup.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "reflections/ssr_common.wgsl"
#include "reflections/rtgi_reflection_emissive_common.wgsl"

// Reuse the current RC solution only for the actual world-space hit. Neither
// lighting history nor screen reflection color enters the secondary cache.
fn reflection_primary_irradiance(position: vec3<f32>, normal: vec3<f32>, shading_normal: vec3<f32>) -> vec4<f32> {
    if batch.reflection_mode != 1u { return vec4<f32>(0.0); }
    let view_index = u32(frame_info.view_index);
    let view = view_buffer[view_index];
    let clip = view.view_projection_matrix * vec4<f32>(position, 1.0);
    if clip.w <= 0.0 { return vec4<f32>(0.0); }
    let projected = clip.xyz / clip.w;
    let uv = projected.xy * vec2<f32>(0.5,-0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) || projected.z < 0.0 || projected.z >= 1.0 { return vec4<f32>(0.0); }
    let size = textureDimensions(primary_irradiance);
    let pixel = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(pixel));
    let f = fract(pixel);
    let radius = clamp(distance(view.view_position.xyz, position) * 0.008, 0.02, 0.2);
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u),i32(i >> 1u));
        let tap = base + corner;
        if any(vec2<u32>(tap) >= size) { continue; }
        let kernel = 1.0 - abs(f - vec2<f32>(corner));
        let weight = kernel.x * kernel.y;
        if weight <= 1e-5 { continue; }
        let data = textureLoad(primary_irradiance,tap,0);
        if data.w < 0.15 { continue; }
        let tap_normal = textureLoad(primary_normal,tap,0).xyz;
        let alignment = dot(tap_normal,shading_normal);
        if alignment < 0.96 { continue; }
        let depth = textureLoad(primary_depth,tap,0).r;
        if depth >= 1.0 { continue; }
        let correction = textureLoad(primary_motion,tap,0).z;
        let world = visibility_reconstruct_corrected_position(coord_to_uv(tap,size),depth,correction,view_index);
        let delta = world - position;
        let plane_gap = abs(dot(normal,delta));
        if plane_gap > 0.0075 || dot(delta,delta) > radius * radius { continue; }
        sum = sum + vec4<f32>(data.rgb,1.0) * (weight * smoothstep(0.96,0.995,alignment));
    }
    return vec4<f32>(sum.rgb / max(sum.w,1e-8),sum.w);
}

fn reflection_irradiance(position: vec3<f32>, normal: vec3<f32>, shading_normal: vec3<f32>, hit_distance: f32, wide: bool) -> vec3<f32> {
    let current = reflection_primary_irradiance(position,normal,shading_normal);
    let support = smoothstep(0.15,0.85,current.w);
    if support >= 1.0 { return current.rgb; }
    let cached = surface_cache_sample(position,surface_cache_pack_normal(normal),hit_distance,params.frame + 1u,select(1u,2u,wide));
    if cached.w == 0.0 { return select(vec3<f32>(0.0),current.rgb,current.w >= 0.15); }
    return mix(cached.rgb,current.rgb,support);
}

// Match deferred lighting's compensated broad material response at the
// secondary receiver. The diffuse transport approximation is not a BSDF.
fn reflection_shade_hit(work: RTGIRayWork, source: RTGIRayWork) -> vec3<f32> {
    let entity = work.a.x;
    let transform = compact_transforms[entity];
    let v0 = decode_vertex(vertex_buffer[work.a.y]);
    let v1 = decode_vertex(vertex_buffer[work.a.z]);
    let v2 = decode_vertex(vertex_buffer[work.a.w]);
    let bary = bitcast<vec2<f32>>(work.b.xy);
    let w = 1.0 - bary.x - bary.y;
    let e1 = v1.position.xyz - v0.position.xyz;
    let e2 = v2.position.xyz - v0.position.xyz;
    let position = transform_local_point_from_instance(transform,v0.position.xyz + e1 * bary.x + e2 * bary.y);
    let normal = safe_normalize(transform_local_direction_from_instance(transform,cross(e1,e2)));
    let interpolated = safe_normalize(transform_local_direction_from_instance(transform,v0.normal.xyz * w + v1.normal.xyz * bary.x + v2.normal.xyz * bary.y));
    let shading_normal = select(normal,interpolated,dot(normal,interpolated) > 0.0);
    let outgoing = safe_normalize(bitcast<vec3<f32>>(source.a.xyz) - position);
    let palette_offset = material_table_offset[entity] + u32(v0.section_index);
    let material = material_params[material_palette[palette_offset]];
    let uv = (v0.uv * w + v1.uv * bary.x + v2.uv * bary.y) * material.emission_roughness_metallic_tiling.w;
    let albedo = sample_texture_or_vec4_param_handle(u32(material.albedo_handle),uv,material.albedo,u32(material.texture_flags1.x),texture_pool_albedo,0.0).rgb;
    let metallic = sample_texture_or_float_param_handle(u32(material.metallic_handle),uv,material.emission_roughness_metallic_tiling.z,u32(material.texture_flags1.w),texture_pool_metallic,0.0);
    let roughness = sample_texture_or_float_param_handle(u32(material.roughness_handle),uv,material.emission_roughness_metallic_tiling.y,u32(material.texture_flags1.z),texture_pool_roughness,0.0);
    let ao = sample_texture_or_float_param_handle(u32(material.ao_handle),uv,material.ao_height_specular.x,u32(material.texture_flags2.x),texture_pool_ao,0.0);
    let emission = sample_emission_handle(u32(material.emission_handle),uv,material.emission_roughness_metallic_tiling.x,u32(material.texture_flags2.w),texture_pool_emission,0.0);
    let broad = smoothstep(0.5,0.7,roughness);
    let layer_flags = u32(material.ao_height_specular.w);
    let receiver_roughness = bitcast<f32>(source.a.w & 0x7fffffffu);
    let wide = receiver_roughness <= SSR_MIRROR_ROUGHNESS;
    let hit_distance = bitcast<f32>(work.b.w);
    var radiance = emitted_radiance(albedo,emission);
    if emission > 0.0 && batch.reflection_mode == 1u && (source.a.w & 0x80000000u) != 0u {
        radiance     *= 1.0 - reflection_far_hit_weight(work.a, bitcast<vec3<f32>>(source.a.xyz), receiver_roughness, params.max_ray_length);
    }
    // Unit F0 with GGX energy compensation is exactly unit reflected energy.
    if metallic >= 1.0 && all(albedo >= vec3<f32>(1.0)) && layer_flags == 0u && work.b.z == INVALID_IDX {
        if broad * ao > 0.0 && hit_distance > RTGI_RAY_BIAS {
            radiance = radiance + broad * ao * reflection_irradiance(position,normal,shading_normal,hit_distance,wide);
        }
        return safe_clamp_vec3(radiance);
    }
    let specular = sample_texture_or_float_param_handle(u32(material.specular_handle),uv,material.ao_height_specular.z,u32(material.texture_flags2.z),texture_pool_specular,0.0);
    let surface = prepare_surface(albedo,vec4<f32>(specular,roughness,metallic,ao),dot(shading_normal,outgoing),layer_flags);
    let coat = surface.layers.coat * f_schlick_scalar(0.04,1.0,surface.nv);
    let indirect_weight = (surface.diffuse * (1.0 - surface.reflected) + broad * surface.reflected) * (1.0 - coat) * ao;
    if any(indirect_weight > vec3<f32>(0.0)) && hit_distance > RTGI_RAY_BIAS {
        radiance = radiance + indirect_weight * reflection_irradiance(position,normal,shading_normal,hit_distance,wide);
    }
    if work.b.z != INVALID_IDX {
        let light = dense_lights_buffer.lights[work.b.z];
        let direction = get_light_dir(light,position);
        let scale = light.intensity * get_light_attenuation(light,position) * bitcast<f32>(source.b.y);
        radiance = radiance + evaluate_surface(filter_direct_specular(surface,0.0),shading_normal,outgoing,direction) * light.color.rgb * scale;
    }
    return safe_clamp_vec3(radiance);
}

@compute @workgroup_size(64,1,1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= reflection_dispatch.x {return;}
    let local_index = ray_work[2u * batch.size + gid.x].b.z;
    if local_index >= batch.size {return;}
    let traced = ray_work[local_index];
    if traced.a.x == RTGI_INACTIVE || traced.a.x == RTGI_BACKFACE {return;}
    var radiance: vec3<f32>;
    if traced.a.x == INVALID_IDX {
        let direction = bitcast<vec3<f32>>(traced.b.xyz);
        if scene_lighting_data.sky_type < 1.0 {
            radiance = sample_skybox(direction,skybox_texture,scene_lighting_data);
        } else {
            let sun = safe_normalize(-view_buffer[u32(scene_lighting_data.view_index)].view_direction.xyz);
            radiance = evaluate_sky(direction,sun,scene_lighting_data,false);
        }
        radiance = safe_clamp_vec3(radiance);
    } else {
        radiance = reflection_shade_hit(traced,ray_work[batch.size + local_index]);
    }
    let index = batch.start + local_index;
    let width = textureDimensions(ray_output).x;
    let pixel = vec2<u32>(index % width,index / width);
    let travel = select(clamp(bitcast<f32>(traced.b.w),0.0001,65504.0),65504.0,traced.a.x == INVALID_IDX);
    textureStore(ray_output,pixel,vec4<f32>(min(radiance,vec3<f32>(65504.0)),-travel));
}
