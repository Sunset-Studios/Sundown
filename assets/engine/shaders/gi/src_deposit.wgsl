#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var ray_radiance: texture_2d<f32>;
@group(1) @binding(1) var depth_texture: texture_2d<f32>;
@group(1) @binding(2) var normal_texture: texture_2d<f32>;
@group(1) @binding(3) var motion_texture: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(5) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(6) var<storage, read_write> cascade_0: array<SrcSlotAtomic>;
@group(1) @binding(7) var<storage, read_write> cascade_1: array<SrcSlotAtomic>;
@group(1) @binding(8) var<storage, read_write> cascade_2: array<SrcSlotAtomic>;
@group(1) @binding(9) var<storage, read_write> cascade_3: array<SrcSlotAtomic>;
@group(1) @binding(10) var<storage, read_write> receiver_samples: array<u32>;

fn src_lookup_local(level: u32, grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let offset = src_hash_offset(level);
    let mask = src_hash_size(level) - 1u;
    let probe_base = src_probe_offset(level);
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let entry = hashmaps[offset + ((kh.x + probe) & mask)];
        if entry.tag == 0u {
            return INVALID_IDX;
        }
        if entry.tag == kh.y && entry.probe_index != 0u {
            let local_idx = entry.probe_index - 1u;
            let p = probe_base + local_idx;
            if all(probes[p].grid == grid) && probes[p].lod == lod {
                return local_idx;
            }
        }
    }
    return INVALID_IDX;
}

fn src_quantize_radiance(rgb: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(SRC_MAX_RADIANCE)) * SRC_RADIANCE_SCALE);
}

// Each coarser Morton bin drops one pair of bits from the same C3 index.
// Only record transmittance when the next interval exists. On a sparse
// allocation miss the current bin owns the remainder of the ray instead.
fn src_deposit_lod(position: vec3<f32>, direction_bin: u32, q_rgb: vec3<u32>, hit_dist: f32, lod: u32, guided: vec3<u32>, normal: vec3<f32>) {
    let ds0 = src_spacing(0u, lod);
    let t0 = SRC_T0_RATIO * ds0;
    let t1 = 4.0 * t0;
    let t2 = 16.0 * t0;

    let layer = src_layer_key(lod, normal, position);
    let g0 = vec3<i32>(floor(src_grid_position(position, ds0, layer)));
    let key = layer & SRC_FACE_LOD_MASK;
    let p0 = src_lookup_local(0u, g0, layer);
    if p0 == INVALID_IDX {
        return;
    }
    let g1 = g0 >> vec3<u32>(1u);
    var p1 = INVALID_IDX;
    if hit_dist > t0 {
        p1 = src_lookup_local(1u, g1, key);
    }
    let has_radiance = any(q_rgb != vec3<u32>(0u));
    let extra = SRC_GUIDED_OFFSET + p0;
    if atomicAdd(&cascade_0[extra].beta_count, 1u) < SRC_MAX_SLOT_SAMPLES && any(guided != vec3<u32>(0u)) {
        atomicAdd(&cascade_0[extra].r, guided.x);
        atomicAdd(&cascade_0[extra].g, guided.y);
        atomicAdd(&cascade_0[extra].b, guided.z);
    }
    let s0 = p0 * 16u + (direction_bin >> 6u);
    let increment0 = select(1u, 0x00010001u, p1 != INVALID_IDX);
    let count0 = atomicAdd(&cascade_0[s0].beta_count, increment0) & 0xffffu;
    if count0 < SRC_MAX_SLOT_SAMPLES {
        if p1 == INVALID_IDX && has_radiance {
            atomicAdd(&cascade_0[s0].r, q_rgb.x);
            atomicAdd(&cascade_0[s0].g, q_rgb.y);
            atomicAdd(&cascade_0[s0].b, q_rgb.z);
        }
    } else {
        atomicSub(&cascade_0[s0].beta_count, increment0);
    }
    if p1 == INVALID_IDX {
        return;
    }

    let g2 = g1 >> vec3<u32>(1u);
    var p2 = INVALID_IDX;
    if hit_dist > t1 {
        p2 = src_lookup_local(2u, g2, key);
    }
    let s1 = p1 * 64u + (direction_bin >> 4u);
    let increment1 = select(1u, 0x00010001u, p2 != INVALID_IDX);
    let count1 = atomicAdd(&cascade_1[s1].beta_count, increment1) & 0xffffu;
    if count1 < SRC_MAX_SLOT_SAMPLES {
        if p2 == INVALID_IDX && has_radiance {
            atomicAdd(&cascade_1[s1].r, q_rgb.x);
            atomicAdd(&cascade_1[s1].g, q_rgb.y);
            atomicAdd(&cascade_1[s1].b, q_rgb.z);
        }
    } else {
        atomicSub(&cascade_1[s1].beta_count, increment1);
    }
    if p2 == INVALID_IDX {
        return;
    }

    let g3 = g2 >> vec3<u32>(1u);
    var p3 = INVALID_IDX;
    if hit_dist > t2 {
        p3 = src_lookup_local(3u, g3, key);
    }
    let s2 = p2 * 256u + (direction_bin >> 2u);
    let increment2 = select(1u, 0x00010001u, p3 != INVALID_IDX);
    let count2 = atomicAdd(&cascade_2[s2].beta_count, increment2) & 0xffffu;
    if count2 < SRC_MAX_SLOT_SAMPLES {
        if p3 == INVALID_IDX && has_radiance {
            atomicAdd(&cascade_2[s2].r, q_rgb.x);
            atomicAdd(&cascade_2[s2].g, q_rgb.y);
            atomicAdd(&cascade_2[s2].b, q_rgb.z);
        }
    } else {
        atomicSub(&cascade_2[s2].beta_count, increment2);
    }
    if p3 == INVALID_IDX {
        return;
    }

    let s3 = p3 * 1024u + direction_bin;
    let count3 = atomicAdd(&cascade_3[s3].beta_count, 1u) & 0xffffu;
    if count3 >= SRC_MAX_SLOT_SAMPLES {
        atomicSub(&cascade_3[s3].beta_count, 1u);
    } else if has_radiance {
        atomicAdd(&cascade_3[s3].r, q_rgb.x);
        atomicAdd(&cascade_3[s3].g, q_rgb.y);
        atomicAdd(&cascade_3[s3].b, q_rgb.z);
    }
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(ray_radiance);
    let pixel = src_sample_pixel(gid.x, gid.y, u32(frame_info.frame_index));
    let stride = (size.x + 1u) >> 1u;
    if gid.x >= stride || gid.y >= size.y {
        return;
    }
    let index = gid.y * stride + gid.x;
    if any(vec2<u32>(pixel) >= size) {
        receiver_samples[index] = 0u;
        return;
    }
    let ray = textureLoad(ray_radiance, pixel, 0);
    if ray.w < 0.0 {
        receiver_samples[index] = 0u;
        return;
    }

    let depth = textureLoad(depth_texture, pixel, 0).r;
    let shading_normal = safe_normalize(textureLoad(normal_texture, pixel, 0).xyz);
    let position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel, size),
        depth,
        textureLoad(motion_texture, pixel, 0).z,
        u32(frame_info.view_index)
    );
    let receiver = src_receiver(pixel, size, shading_normal, depth, position, depth_texture, motion_texture);
    let lod = src_select_lod(position, receiver);
    let ds0 = src_spacing(0u, lod.base);
    let stable_pos = src_unjittered_position(pixel, size, position, receiver.normal, ds0);
    let direction = src_world_ray_dir(stable_pos, receiver.normal, ds0);
    let direction_bin = src_dir_index(encode_octahedral_normalized(direction), 3u);
    let q_rgb = src_quantize_radiance(ray.rgb);
    let complement = vec2<i32>(pixel.x ^ 1, pixel.y);
    var guided = vec3<u32>(0u);
    if u32(complement.x) < size.x {
        guided = src_quantize_radiance(textureLoad(ray_radiance, complement, 0).rgb);
    }
    let cosine = max(dot(direction, receiver.normal), 0.0);
    receiver_samples[index] = surface_cache_encode(ray.rgb * (2.0 * cosine) + vec3<f32>(guided) * SRC_RADIANCE_INV_SCALE);
    src_deposit_lod(stable_pos, direction_bin, q_rgb, ray.w, lod.base, guided, receiver.normal);
    if lod.blend > 0.0 && lod.base < SRC_MAX_LOD {
        src_deposit_lod(stable_pos, direction_bin, q_rgb, ray.w, lod.base + 1u, guided, receiver.normal);
    }
}
