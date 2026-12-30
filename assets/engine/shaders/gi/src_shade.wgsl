#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(4) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(5) var irradiance_atlas: texture_2d<f32>;
@group(1) @binding(6) var diffuse_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(7) var<storage, read> receiver_samples: array<u32>;
@group(1) @binding(8) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(9) var<storage, read> cells: array<SurfaceCacheCell>;
@group(1) @binding(10) var emitter_influence: texture_2d<u32>;
@group(1) @binding(11) var far_direct_texture: texture_2d<f32>;
@group(1) @binding(12) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(13) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(14) var anchors: texture_2d<u32>;
@group(1) @binding(15) var source_field: texture_2d<u32>;
@group(1) @binding(16) var receiver_geometry: texture_2d<u32>;
@group(1) @binding(17) var<storage,read> chart_words: array<u32>;
@group(1) @binding(18) var albedo_texture: texture_2d<f32>;
#include "gi/src_emitter_refinement.wgsl"

#include "gi/surface_cache_lookup.wgsl"

#include "gi/src_lookup.wgsl"
#include "gi/src_source_common.wgsl"
#include "gi/rtgi_far_receiver_common.wgsl"
#include "gi/src_source_lookup.wgsl"
#include "gi/src_source_diffuse.wgsl"

// Atlas RGB and alpha carry the numerator and denominator of the same integral.
fn src_atlas_tap(grid: vec3<i32>, key: u32, oct_local: vec2<f32>) -> vec4<f32> {
    let pid = src_lookup_local(0u, grid, key);
    if pid == INVALID_IDX { return vec4<f32>(0.0); }
    let tile = vec2<f32>(f32(pid % SRC_ATLAS_COLS), f32(pid / SRC_ATLAS_COLS));
    let uv = (tile * 8.0 + oct_local) / vec2<f32>(SRC_ATLAS_WIDTH, SRC_ATLAS_HEIGHT);
    return textureSampleLevel(irradiance_atlas, clamped_sampler, uv, 0.0);
}

// Quadratic B-spline weights for the previous, containing and next cell.
fn src_plane_weights(f: f32) -> vec3<f32> {
    let left = 0.5 * (1.0 - f) * (1.0 - f);
    let right = 0.5 * f * f;
    return vec3<f32>(left, 1.0 - left - right, right);
}

// A plane key has only two free coordinates. Spend the redundant normal-axis
// taps on tangent support so one sparse probe cannot own the entire estimate.
fn src_sample_lod(position: vec3<f32>, oct_local: vec2<f32>, key: u32) -> vec4<f32> {
    let coords = src_probe_coords(position, 0u, key);
    let plane = (key >> 4u) & 3u;
    var sum = vec4<f32>(0.0);
    if plane != 0u {
        let x = plane % 3u;
        let y = (plane + 1u) % 3u;
        let wx = src_plane_weights(fract(coords[x]));
        let wy = src_plane_weights(fract(coords[y]));
        let center = vec3<i32>(floor(coords));
        for (var k = 0u; k < 9u; k++) {
            var offset = vec3<i32>(0);
            offset[x] = i32(k % 3u) - 1;
            offset[y] = i32(k / 3u) - 1;
            sum = sum + src_atlas_tap(center + offset, key, oct_local) * (wx[k % 3u] * wy[k / 3u]);
        }
    } else {
        let u = coords - 0.5;
        let base = vec3<i32>(floor(u));
        let f = fract(u);
        for (var k = 0u; k < 8u; k++) {
            let offset = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
            let weights = vec3<f32>(1.0) - abs(vec3<f32>(offset) - f);
            sum = sum + src_atlas_tap(base + offset, key, oct_local) * (weights.x * weights.y * weights.z);
        }
    }
    if sum.w > 1e-6 { return vec4<f32>(sum.rgb / sum.w, sum.w); }
    return vec4<f32>(0.0);
}

// Integrate one pixel's projected receiver-plane footprint, not neighboring
// pixels. The same physical RC field and surface layer are evaluated at each
// Gauss point, independent of screen history or raster sample jitter.
fn src_sample_emitter_footprint(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, plane: vec3<f32>, oct_local: vec2<f32>, key: u32) -> vec4<f32> {
    let view_index = u32(frame_info.view_index);
    let view = view_buffer[view_index];
    let camera = view.view_position.xyz;
    let numerator = dot(position - camera, plane);
    let offset = view.projection_matrix[2].xy;
    let uv = coord_to_uv(pixel, size);
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        let point = (vec2<f32>(f32(j & 1u),f32(j >> 1u)) * 2.0 - 1.0) * 0.2886751346;
        let ray = visibility_camera_ray(uv + point / vec2<f32>(size), offset,view_index);
        let denominator = dot(ray, plane);
        if abs(denominator) < 1e-5 { continue; }
        let t = numerator / denominator;
        if t <= 0.0 { continue; }
        let sample = src_sample_lod(camera + ray * t, oct_local, key);
        sum               += vec4<f32>(sample.rgb * sample.w, sample.w) * 0.25;
    }
    if sum.w <= 1e-6 { return src_sample_lod(position, oct_local, key); }
    return vec4<f32>(sum.rgb / sum.w,sum.w);
}

// Blend by measured cosine support, not just distance to the shell boundary.
fn src_blend_lod(lo: vec4<f32>, hi: vec4<f32>, blend: f32) -> vec4<f32> {
    if hi.w <= 0.0 { return lo; }
    if lo.w <= 0.0 { return hi; }
    let support = mix(lo.w, hi.w, blend);
    return vec4<f32>(mix(lo.rgb, hi.rgb, blend * hi.w / support), support);
}

// Recover the actual pixel measurements when the sparse atlas has no
// support. RGBE zero denotes absence, distinct from a measured black sample.
fn src_recover_receiver(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, geometric: vec3<f32>, spacing: f32) -> vec4<f32> {
    let view = u32(frame_info.view_index);
    let tolerance = max(0.003, spacing * 0.06);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0; i < 15; i++) {
        let coord = pixel + vec2<i32>(i % 3 - 1, i / 3 - 2);
        if any(vec2<u32>(coord) >= size) { continue; }
        let packed = receiver_samples[u32(coord.y) * size.x + u32(coord.x)];
        if packed == 0u { continue; }
        let other = textureLoad(normal_texture, coord, 0).xyz;
        if dot(normal, other) < 0.94 {
            continue;
        }
        let depth = textureLoad(depth_texture, coord, 0).r;
        let correction = textureLoad(motion_texture, coord, 0).z;
        let delta = visibility_reconstruct_corrected_position(coord_to_uv(coord, size), depth, correction, view) - position;
        if abs(dot(delta, geometric)) > tolerance || dot(delta, delta) > spacing * spacing {
            continue;
        }
        let offset = vec2<f32>(coord - pixel);
        let weight = 1.0 / (1.0 + dot(offset, offset));
        sum = sum + surface_cache_decode(packed) * weight;
        total = total + weight;
    }
    return vec4<f32>(sum / max(total, 1e-6), total);
}

fn src_resolve(pixel: vec2<i32>, size: vec2<u32>) -> vec4<f32> {
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        return vec4<f32>(0.0);
    }

    if SRC_LIGHTING_VIEW == 5u {
        let packed = receiver_samples[u32(pixel.y) * size.x + u32(pixel.x)];
        return vec4<f32>(surface_cache_decode(packed), f32(packed != 0u));
    }
    let normal = safe_normalize(normal_data.xyz);
    let uv = coord_to_uv(pixel, size);
    let motion = textureLoad(motion_texture, pixel, 0);
    let raster_position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let receiver = src_receiver(pixel, size, safe_normalize(normal_data.xyz), depth, raster_position, depth_texture, motion_texture);
    let address_normal = src_address_normal(normal_data.xyz, receiver.normal, receiver.planar);
    let position = src_probe_position(pixel, size, raster_position, receiver);
    let oct_local = vec2<f32>(1.0) + encode_octahedral_normalized(normal) * 6.0;
    let lod = src_refined_lod(src_select_lod(position, address_normal, size.y, false),position,address_normal);
    let key = src_leaf_key(lod.base,address_normal,position);
    var estimate: vec4<f32>;
    let view = view_buffer[u32(frame_info.view_index)];
    let footprint = src_pixel_footprint(position - view.view_position.xyz, receiver.normal);
    let refine = !src_refinement_disabled && SRC_FORCE_LOD < 0 && src_world_mode == 1u && lod.base == SRC_EMITTER_REFINED_LOD && lod.blend == 0.0 && src_plane_axis(address_normal) < 3u && src_emitter_influence_at(position);
    if refine && receiver.planar && src_plane_axis(address_normal) < 3u && abs(view.projection_matrix[3].w) < 0.5 && footprint.x / footprint.y > 0.5 * src_spacing(0u,lod.base) {
        estimate = src_sample_emitter_footprint(pixel,size,raster_position,receiver.normal,oct_local,key);
    } else {
        estimate = src_sample_lod(select(position,raster_position,refine), oct_local, key);
    }
    if lod.base < SRC_MAX_LOD && lod.blend > 0.0 {
        let hi = src_sample_lod(position, oct_local, key + 1u);
        estimate = src_blend_lod(estimate, hi, lod.blend);
    }
    let local_guide = src_decode_signed_radiance(receiver_samples[size.x * size.y + u32(pixel.y) * size.x + u32(pixel.x)]);
    let far_count = ray_work[rtgi_far_list_base(arrayLength(&ray_work))].a.x;
    var far = vec4<f32>(0.0);
    if far_count > 0u && far_count <= SRC_SOURCE_CAP {
        let source_receiver = FarReceiver(raster_position,normal,receiver.normal,motion.z,max(-textureLoad(albedo_texture,pixel,0).a,0.0),true,receiver.planar);
        src_source_build_taps(pixel,size,source_receiver);
        if tap_count > 0u {far = vec4<f32>(source_resolve_radiance(source_receiver),1.0);}
    } else if far_count > 0u && far_count <= RTGI_FAR_LIST_CAP {far = textureLoad(far_direct_texture,pixel,0);}
    let direct = select(vec3<f32>(0.0),far.rgb,far.w > 0.0 && (SRC_LIGHTING_VIEW == 0u || SRC_LIGHTING_VIEW == 2u || SRC_LIGHTING_VIEW == 6u));
    var irr = estimate.rgb;
    let support_weight = estimate.w;
    var valid = support_weight > 0.0;
    if SRC_UNIT_RADIANCE {
        return select(vec4<f32>(1.0, 0.0, 1.0, 1.0), vec4<f32>(irr * 0.5, 1.0), valid);
    }
    if valid && (SRC_LIGHTING_VIEW != 0u || support_weight >= 0.15) {
        return vec4<f32>(clamp(irr + local_guide + direct, vec3<f32>(0.0),vec3<f32>(65504.0)), max(0.001, support_weight));
    }
    let geom_normal = receiver.normal;
    if !valid {
        let local = src_recover_receiver(pixel, size, raster_position, normal, geom_normal, src_spacing(0u, lod.base));
        irr = local.rgb;
        valid = local.w > 0.0;
    }
    irr = irr + local_guide + direct;
    if SRC_LIGHTING_VIEW == 0u && (!receiver.planar || support_weight < 0.0625) {
        let cached = surface_cache_lookup(position, surface_cache_pack_normal(geom_normal), params.max_ray_length, params.frame + 1u);
        let reliability = smoothstep(0.5, 1.0, abs(cached.w));
        if reliability > 0.0 || (!valid && cached.w != 0.0) {
            let peak = max(irr.r, max(irr.g, irr.b));
            let cached_peak = max(cached.r, max(cached.g, cached.b));
            let limit = select(0.15, 0.0625, receiver.planar);
            let agreement = 1.0 - smoothstep(1.5, 3.0, cached_peak / (peak + 0.02));
            let compatible = agreement * (1.0 - smoothstep(0.0, limit, support_weight));
            let blend = select(1.0, compatible * reliability, valid);
            irr = mix(irr, cached.rgb, blend);
            valid = true;
        }
    }
    let support = select(0.0, max(0.001, support_weight), valid || far.w > 0.0);
    return vec4<f32>(clamp(irr, vec3<f32>(0.0),vec3<f32>(65504.0)), support);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_world_mode = params.world_mode;
    src_refinement_disabled = params._pad0 != 0u;
    let size = textureDimensions(depth_texture);
    if all(gid.xy < size) {
        let pixel = vec2<i32>(gid.xy);
        textureStore(diffuse_output,pixel,src_resolve(pixel,size));
    }
}
