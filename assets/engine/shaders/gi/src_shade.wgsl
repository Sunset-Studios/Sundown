#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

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

#include "gi/surface_cache_lookup.wgsl"

#include "gi/src_lookup.wgsl"

// Atlas RGB and alpha carry the numerator and denominator of the same integral.
fn src_sample_lod(position: vec3<f32>, oct_local: vec2<f32>, key: u32) -> vec4<f32> {
    let u = position / src_spacing(0u, src_parent_lod(key)) - 0.5;
    let base = vec3<i32>(floor(u));
    let f = u - vec3<f32>(base);

    var sum = vec3<f32>(0.0);
    var total_w = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let offset = vec3<i32>(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
        let delta = vec3<f32>(offset) - f;
        let weights = vec3<f32>(1.0) - abs(delta);
        let w = weights.x * weights.y * weights.z;
        let corner = base + offset;
        let pid = src_lookup_local(0u, corner, key);
        if pid != INVALID_IDX {
            let tile_x = f32(pid % SRC_ATLAS_COLS);
            let tile_y = f32(pid / SRC_ATLAS_COLS);
            let uv = vec2<f32>(tile_x * 8.0 + oct_local.x, tile_y * 8.0 + oct_local.y) / vec2<f32>(SRC_ATLAS_WIDTH, SRC_ATLAS_HEIGHT);
            let s = textureSampleLevel(irradiance_atlas, clamped_sampler, uv, 0.0);
            if s.w > 0.0 {
                sum = sum + s.rgb * w;
                total_w = total_w + w * s.w;
            }
        }
    }
    if total_w > 1e-6 {
        return vec4<f32>(sum / total_w, total_w);
    }
    return vec4<f32>(0.0);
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
    let position = visibility_reconstruct_corrected_position(uv, depth, motion.z, u32(frame_info.view_index));
    let oct_local = vec2<f32>(1.0) + encode_octahedral_normalized(normal) * 6.0;
    let lod = src_select_lod(position, size.y);
    let key = src_leaf_key(lod.base, normal_data.xyz, position);
    let lo = src_sample_lod(position, oct_local, key);
    var irr = lo.rgb;
    var support_weight = lo.w;
    var valid = lo.w > 0.0;
    if lod.base < SRC_MAX_LOD && lod.blend > 0.0 {
        let hi = src_sample_lod(position, oct_local, key + 1u);
        if hi.w > 0.0 && lo.w > 0.0 {
            irr = mix(lo.rgb, hi.rgb, lod.blend);
            support_weight = mix(lo.w, hi.w, lod.blend);
        } else if hi.w > 0.0 {
            irr = hi.rgb;
            support_weight = hi.w;
            valid = true;
        }
    }
    if SRC_UNIT_RADIANCE {
        return select(vec4<f32>(1.0, 0.0, 1.0, 1.0), vec4<f32>(irr * 0.5, 1.0), valid);
    }
    if valid && (SRC_LIGHTING_VIEW != 0u || support_weight >= 0.15) {
        return vec4<f32>(min(irr, vec3<f32>(65504.0)), max(0.001, support_weight));
    }
    let receiver = src_receiver(pixel, size, normal, depth, position, depth_texture, motion_texture);
    let geom_normal = receiver.normal;
    if !valid {
        let local = src_recover_receiver(pixel, size, position, normal, geom_normal, src_spacing(0u, lod.base));
        irr = local.rgb;
        valid = local.w > 0.0;
    }
    if SRC_LIGHTING_VIEW == 0u && !receiver.planar {
        let cached = surface_cache_lookup(position, surface_cache_pack_normal(geom_normal), params.max_ray_length, params.frame + 1u);
        let reliability = smoothstep(0.5, 1.0, abs(cached.w));
        if reliability > 0.0 {
            let peak = max(irr.r, max(irr.g, irr.b));
            let cached_peak = max(cached.r, max(cached.g, cached.b));
            let agreement = 1.0 - smoothstep(1.5, 3.0, cached_peak / (peak + 0.02));
            let blend = select(1.0, agreement * reliability * (1.0 - smoothstep(0.0, 0.15, support_weight)), valid);
            irr = mix(irr, cached.rgb, blend);
            valid = true;
        }
    }
    let support = select(0.0, max(0.001, support_weight), valid);
    return vec4<f32>(min(irr, vec3<f32>(65504.0)), support);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    if all(gid.xy < size) {
        let pixel = vec2<i32>(gid.xy);
        textureStore(diffuse_output, pixel, src_resolve(pixel, size));
    }
}
