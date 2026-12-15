#include "common.wgsl"
#include "gi/gi_common.wgsl"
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

fn src_deposit_lod(position: vec3<f32>, oct_uv: vec2<f32>, q_rgb: vec3<u32>, hit_dist: f32, lod: u32, guided: vec3<u32>, normal: vec3<f32>) {
    let ds0 = src_spacing(0u, lod);
    let t0 = SRC_T0_RATIO * ds0;
    let t1 = 4.0 * t0;
    let t2 = 16.0 * t0;

    let g0 = vec3<i32>(floor(position / ds0));
    let p0 = src_lookup_local(0u, g0, src_receiver_key(lod, normal));
    if p0 != INVALID_IDX {
        let extra = SRC_GUIDED_OFFSET + p0;
        if atomicAdd(&cascade_0[extra].beta_count, 1u) < SRC_MAX_SLOT_SAMPLES && any(guided != vec3<u32>(0u)) {
            atomicAdd(&cascade_0[extra].r, guided.x);
            atomicAdd(&cascade_0[extra].g, guided.y);
            atomicAdd(&cascade_0[extra].b, guided.z);
        }
        let s0 = p0 * 16u + src_dir_index(oct_uv, 0u);
        let below_cap = (atomicLoad(&cascade_0[s0].beta_count) & 0xffffu) < SRC_MAX_SLOT_SAMPLES;
        if hit_dist <= t0 {
            if below_cap {
                atomicAdd(&cascade_0[s0].r, q_rgb.x);
                atomicAdd(&cascade_0[s0].g, q_rgb.y);
                atomicAdd(&cascade_0[s0].b, q_rgb.z);
                atomicAdd(&cascade_0[s0].beta_count, 1u);
            }
            return;
        }
        if below_cap {
            atomicAdd(&cascade_0[s0].beta_count, 0x00010001u);
        }
    } else if hit_dist <= t0 {
        return;
    }

    let g1 = g0 >> vec3<u32>(1u);
    let p1 = src_lookup_local(1u, g1, lod);
    if p1 != INVALID_IDX {
        let s1 = p1 * 64u + src_dir_index(oct_uv, 1u);
        let below_cap = (atomicLoad(&cascade_1[s1].beta_count) & 0xffffu) < SRC_MAX_SLOT_SAMPLES;
        if hit_dist <= t1 {
            if below_cap {
                atomicAdd(&cascade_1[s1].r, q_rgb.x);
                atomicAdd(&cascade_1[s1].g, q_rgb.y);
                atomicAdd(&cascade_1[s1].b, q_rgb.z);
                atomicAdd(&cascade_1[s1].beta_count, 1u);
            }
            return;
        }
        if below_cap {
            atomicAdd(&cascade_1[s1].beta_count, 0x00010001u);
        }
    } else if hit_dist <= t1 {
        return;
    }

    let g2 = g1 >> vec3<u32>(1u);
    let p2 = src_lookup_local(2u, g2, lod);
    if p2 != INVALID_IDX {
        let s2 = p2 * 256u + src_dir_index(oct_uv, 2u);
        let below_cap = (atomicLoad(&cascade_2[s2].beta_count) & 0xffffu) < SRC_MAX_SLOT_SAMPLES;
        if hit_dist <= t2 {
            if below_cap {
                atomicAdd(&cascade_2[s2].r, q_rgb.x);
                atomicAdd(&cascade_2[s2].g, q_rgb.y);
                atomicAdd(&cascade_2[s2].b, q_rgb.z);
                atomicAdd(&cascade_2[s2].beta_count, 1u);
            }
            return;
        }
        if below_cap {
            atomicAdd(&cascade_2[s2].beta_count, 0x00010001u);
        }
    } else if hit_dist <= t2 {
        return;
    }

    let g3 = g2 >> vec3<u32>(1u);
    let p3 = src_lookup_local(3u, g3, lod);
    if p3 != INVALID_IDX {
        let s3 = p3 * 1024u + src_dir_index(oct_uv, 3u);
        let below_cap = (atomicLoad(&cascade_3[s3].beta_count) & 0xffffu) < SRC_MAX_SLOT_SAMPLES;
        if below_cap {
            atomicAdd(&cascade_3[s3].r, q_rgb.x);
            atomicAdd(&cascade_3[s3].g, q_rgb.y);
            atomicAdd(&cascade_3[s3].b, q_rgb.z);
            atomicAdd(&cascade_3[s3].beta_count, 1u);
        }
    }
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(ray_radiance);
    let pixel = src_sample_pixel(gid.x, gid.y, u32(frame_info.frame_index));
    if any(vec2<u32>(pixel) >= size) {
        return;
    }
    let ray = textureLoad(ray_radiance, pixel, 0);
    if ray.w < 0.0 {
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
    let oct_uv = encode_octahedral_normalized(src_world_ray_dir(stable_pos, receiver.normal, ds0));
    let q_rgb = vec3<u32>(clamp(ray.rgb, vec3<f32>(0.0), vec3<f32>(255.0)) * SRC_RADIANCE_SCALE);
    let complement = vec2<i32>(pixel.x ^ 1, pixel.y);
    var guided = vec3<u32>(0u);
    if u32(complement.x) < size.x {
        guided = vec3<u32>(textureLoad(ray_radiance, complement, 0).rgb * SRC_RADIANCE_SCALE);
    }
    src_deposit_lod(stable_pos, oct_uv, q_rgb, ray.w, lod.base, guided, receiver.normal);
    if lod.blend > 0.0 && lod.base < SRC_MAX_LOD {
        src_deposit_lod(stable_pos, oct_uv, q_rgb, ray.w, lod.base + 1u, guided, receiver.normal);
    }
}
