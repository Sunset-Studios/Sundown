#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "postprocess_common.wgsl"
#include "sky_common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"

#if RTGI_WORLD_PACKET
const WORLD_PACKET = true;
#else
const WORLD_PACKET = false;
#endif
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(3) var<storage, read_write> ray_work: array<RTGIRayWork>;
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
#if PTGI_MODE
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(16) var<storage, read> update_queue: array<u32>;
#if PTGI_SPATIAL_PRIMARY
@group(1) @binding(17) var reuse_endpoints: texture_storage_2d<rgba32uint, write>;
@group(1) @binding(18) var reuse_secondary: texture_storage_2d<rgba16float, write>;
#endif
#else
@group(1) @binding(16) var guided_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(17) var<storage, read> update_queue: array<u32>;
#endif

#include "gi/surface_cache_lookup.wgsl"

// SRC and the cosine-sampled surface cache both integrate E / PI.
// A constant environment must retain its radiance, as in the path tracer.
fn rtgi_sky_radiance(direction: vec3<f32>) -> vec3<f32> {
    if scene_lighting_data.sky_type < 1.0 {
        return sample_skybox(direction, skybox_texture, scene_lighting_data);
    }
    let sun = safe_normalize(-view_buffer[u32(scene_lighting_data.view_index)].view_direction.xyz);
    return evaluate_sky(direction, sun, scene_lighting_data, false);
}

fn rtgi_shade_hit(work: RTGIRayWork, emission_weight: f32, emission_only: bool, light_weight: f32, reflected: ptr<function, vec3<f32>>) -> RTGIRayWork {
    let entity = work.a.x;
    let transform = compact_transforms[entity];
    let v0 = decode_vertex(vertex_buffer[work.a.y]);
    let v1 = decode_vertex(vertex_buffer[work.a.z]);
    let v2 = decode_vertex(vertex_buffer[work.a.w]);
    let bary = select(bitcast<vec2<f32>>(work.b.xy), unpack2x16unorm(work.b.x), emission_only);
    let w = 1.0 - bary.x - bary.y;
    let e1 = v1.position.xyz - v0.position.xyz;
    let e2 = v2.position.xyz - v0.position.xyz;
    let position = transform_local_point_from_instance(
        transform, v0.position.xyz + e1 * bary.x + e2 * bary.y
    );
    let normal = safe_normalize(transform_local_direction_from_instance(transform, cross(e1, e2)));
    let packed_normal = surface_cache_pack_normal(normal);
    let uv = v0.uv * w + v1.uv * bary.x + v2.uv * bary.y;

    let palette_offset = material_table_offset[entity] + u32(v0.section_index);
    let material = material_params[material_palette[palette_offset]];
    let base_uv = uv * material.emission_roughness_metallic_tiling.w;
    let albedo = sample_texture_or_vec4_param_handle(
        u32(material.albedo_handle), base_uv, material.albedo,
        u32(material.texture_flags1.x), texture_pool_albedo, 0.0
    ).xyz;
    let emission = sample_emission_handle(
        u32(material.emission_handle), base_uv, material.emission_roughness_metallic_tiling.x,
        u32(material.texture_flags2.w), texture_pool_emission, 0.0
    );
    let emitted = emitted_radiance(albedo, emission) * emission_weight;
    if emission_only || (SRC_LIGHTING_VIEW >= 6u && batch.cache_mode == 0u) {
        return RTGIRayWork(vec4<u32>(0u), vec4<u32>(bitcast<vec3<u32>>(safe_clamp_vec3(emitted)), 0u));
    }
    let metallic = sample_texture_or_float_param_handle(
        u32(material.metallic_handle), base_uv, material.emission_roughness_metallic_tiling.z,
        u32(material.texture_flags1.w), texture_pool_metallic, 0.0
    );

    var weight = 1.0;
    if metallic > 0.0 {
        let roughness = sample_texture_or_float_param_handle(
            u32(material.roughness_handle), base_uv, material.emission_roughness_metallic_tiling.y,
            u32(material.texture_flags1.z), texture_pool_roughness, 0.0
        );
        weight = src_indirect_weight(metallic, roughness);
    }

    var cached = vec4<f32>(0.0);
    let hit_distance = bitcast<f32>(work.b.w);
    if hit_distance > RTGI_RAY_BIAS && weight > 0.0 && (SRC_LIGHTING_VIEW == 0u || batch.cache_mode != 0u) {
        cached = surface_cache_lookup(position, packed_normal, hit_distance, params.frame);
    }
    var incident = cached.rgb;
    if work.b.z != INVALID_IDX {
        let light = dense_lights_buffer.lights[work.b.z];
        let direction = get_light_dir(light, position);
        let cosine = max(dot(normal, direction), 0.0);
        let light_scale = light.intensity * get_light_attenuation(light, position) * cosine * light_weight / PI;
        incident = incident + light.color.rgb * light_scale;
    }
    let reflectance = clamp(albedo, vec3<f32>(0.0), vec3<f32>(0.98)) * weight;
    *reflected = safe_clamp_vec3(reflectance * incident);
    let radiance = safe_clamp_vec3(emitted + reflectance * incident);
    let feedback = select(RTGI_HIT_FLAG, 0u, batch.cache_mode == 0u && cached.w > 0.0);
    return RTGIRayWork(
        vec4<u32>(packed_normal, bitcast<vec3<u32>>(position)),
        vec4<u32>(bitcast<vec3<u32>>(radiance), feedback)
    );
}

@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= batch.size {return;}
    var local_index = gid.x;
    if WORLD_PACKET {local_index = ray_work[2u * batch.size + gid.x].b.z;}
    if local_index >= batch.size {
        return;
    }

    let traced = ray_work[local_index];
    if WORLD_PACKET && batch.cache_mode > 2u && traced.a.x == RTGI_WORLD_INTERVAL_SKIP {
        ray_work[batch.size + local_index].a = vec4<u32>(0u,0u,0u,traced.b.w);
        ray_work[local_index] = RTGIRayWork(vec4<u32>(0u),vec4<u32>(0u,0u,0u,params.frame));
        return;
    }
#if PTGI_MODE
    let has_emitters = ray_work[ptgi_emitter_count_record(arrayLength(&ray_work))].b.w != 0u;
#else
    let has_emitters = true;
#endif
    var hit_distance = -1.0;
    var primary_weight = 1.0;
    var light_weight = 0.0;
    var guided = vec3<f32>(0.0);
    var guided_local_ratio = 0.0;
    var local_guide = vec3<f32>(0.0);
    var local_proxy = vec3<f32>(0.0);
    if traced.a.x != RTGI_INACTIVE {
        let guide = ray_work[batch.size + local_index];
        let has_local = has_emitters && batch.cache_mode != 1u && ((guide.b.z & 0x80000000u) != 0u);
        if has_local {
            let cv = ray_work[2u * batch.size + local_index];
            local_guide = bitcast<vec3<f32>>(cv.a.xyz);
            local_proxy = bitcast<vec3<f32>>(cv.b.xyz);
            guided_local_ratio = bitcast<f32>(cv.b.w);
        }
        primary_weight = select(1.0, bitcast<f32>(guide.b.w), has_emitters);
        light_weight = bitcast<f32>(guide.b.y);
        if has_emitters && guide.a.x != INVALID_IDX {
            let weight = bitcast<f32>(guide.b.z & 0x7fffffffu);
            var unused_reflected = vec3<f32>(0.0);
            let sample = rtgi_shade_hit(guide, weight, true, 0.0, &unused_reflected);
            guided = bitcast<vec3<f32>>(sample.b.xyz);
            local_guide = local_guide + rtgi_local_visible_residual(guided, local_proxy, weight, guided_local_ratio);
            guided = guided * (1.0 - guided_local_ratio);
        }
        hit_distance = bitcast<f32>(traced.b.w);
    }
    if batch.cache_mode == 0u {
        if SRC_LIGHTING_VIEW == 1u || SRC_LIGHTING_VIEW == 5u {
            primary_weight = 1.0;
            guided = vec3<f32>(0.0);
            local_guide = vec3<f32>(0.0);
        } else if SRC_LIGHTING_VIEW == 6u {
            guided = vec3<f32>(0.0);
            local_guide = vec3<f32>(0.0);
        } else if SRC_LIGHTING_VIEW == 4u {
            primary_weight = 0.0;
            guided = vec3<f32>(0.0);
            local_guide = vec3<f32>(0.0);
        }
    }
    var reflected = vec3<f32>(0.0);
    var shaded = RTGIRayWork(vec4<u32>(0u), vec4<u32>(0u));
    if traced.a.x == INVALID_IDX {
        let direction = bitcast<vec3<f32>>(traced.b.xyz);
        let radiance = select(rtgi_sky_radiance(direction) * SKY_DIFFUSE_INTENSITY, vec3<f32>(0.0), SRC_LIGHTING_VIEW >= 6u && batch.cache_mode == 0u);
        shaded.b = vec4<u32>(bitcast<vec3<u32>>(safe_clamp_vec3(radiance)), 0u);
    } else if traced.a.x == RTGI_BACKFACE {
        shaded.a = vec4<u32>(traced.b.x, traced.a.yzw);
    } else if traced.a.x != RTGI_INACTIVE && traced.a.x != RTGI_WORLD_DEFERRED && traced.a.x != RTGI_WORLD_INTERVAL_SKIP {
        shaded = rtgi_shade_hit(traced, primary_weight, false, light_weight, &reflected);
    }

    if traced.a.x != RTGI_INACTIVE {
        var lease = params.frame;
        if batch.cache_mode == 1u {
#if PTGI_MODE
            let training = max(dot(bitcast<vec3<f32>>(shaded.b.xyz), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
            ray_work[2u * batch.size + local_index].a.y = bitcast<u32>(min(training, 64.0));
#endif
            shaded.b = vec4<u32>(bitcast<vec3<u32>>(bitcast<vec3<f32>>(shaded.b.xyz) + guided), shaded.b.w);
            let offset = surface_cache_queue_offset(local_index, update_queue[0], update_queue[1], params.cell_count);
            lease = cells[update_queue[offset]].lease & SURFACE_CACHE_FRAME_MASK;
        }
        shaded.b.w = shaded.b.w | lease;
    }

    // Keep directional radiance unweighted until cascade integration.
    // Deferred lighting applies the visible pixel's albedo.
    if batch.cache_mode == 0u {
        let pixel = ptgi_sample_pixel(batch.start + local_index, params, batch);
        if all(vec2<u32>(pixel) < params.resolution) {
            let radiance = min(bitcast<vec3<f32>>(shaded.b.xyz), vec3<f32>(65504.0));
#if PTGI_MODE
            let valid = traced.a.x != RTGI_INACTIVE;
            let proposal = ray_work[2u * batch.size + local_index].a;
            let compensation = select(1.0, select(1.0 / max(bitcast<f32>(proposal.y), 1e-5), bitcast<f32>(proposal.w), has_emitters), valid);
#if PTGI_SPATIAL_PRIMARY
            let sky = traced.a.x == INVALID_IDX;
            let surface_hit = traced.a.x < RTGI_WORLD_INTERVAL_SKIP;
            var reusable = vec3<f32>(0.0);
            var endpoint = vec4<u32>(0u);
            var signed_compensation = 0.0;
            if sky {
                reusable = radiance;
                endpoint = vec4<u32>(traced.b.xyz, 0u);
                signed_compensation = -compensation;
            } else if surface_hit {
                reusable = min(reflected, radiance);
                endpoint = vec4<u32>(shaded.a.yzw, shaded.a.x);
                signed_compensation = compensation;
            }
            textureStore(reuse_endpoints, pixel, endpoint);
            textureStore(reuse_secondary, pixel, vec4<f32>(reusable, signed_compensation));
            let base = clamp((radiance - reusable) * compensation + guided + local_guide, vec3<f32>(-65504.0), vec3<f32>(65504.0));
            textureStore(ray_output, pixel, vec4<f32>(select(vec3<f32>(0.0), base, valid), f32(valid)));
#else
            let irradiance = safe_clamp_vec3_max(radiance * compensation + guided + local_guide, 65504.0);
            let output_pixel = src_ray_pixel(batch.start + local_index, ptgi_sample_resolution(params).x);
            var coverage = f32(valid);
            if params.primary_sampling == PTGI_HIT_DISTANCE && valid {
                let emitter = any(radiance > reflected + vec3<f32>(1e-4));
                let blocker = traced.a.x == RTGI_BACKFACE || (traced.a.x < RTGI_WORLD_INTERVAL_SKIP && !emitter);
                coverage = select(65504.0, clamp(hit_distance, 0.0001, 65504.0), blocker);
            }
            textureStore(ray_output, output_pixel, vec4<f32>(select(vec3<f32>(0.0), irradiance, valid), coverage));
#endif
#else
            textureStore(ray_output, pixel, vec4<f32>(select(radiance, vec3<f32>(0.0), SRC_LIGHTING_VIEW == 2u), select(src_distance_rank(hit_distance),-2.0,traced.a.x == RTGI_WORLD_DEFERRED)));
            textureStore(guided_output, pixel, vec4<f32>(min(guided, vec3<f32>(65504.0)), 0.0));
#endif
        }
    }
#if PTGI_MODE
#else
    if batch.cache_mode == 0u { ray_work[batch.size + local_index].a = vec4<u32>(bitcast<vec3<u32>>(local_guide),0u); }
#endif
    if WORLD_PACKET { ray_work[batch.size + local_index].a = vec4<u32>(bitcast<vec3<u32>>(guided),bitcast<u32>(hit_distance)); }
    ray_work[local_index] = shaded;
}
