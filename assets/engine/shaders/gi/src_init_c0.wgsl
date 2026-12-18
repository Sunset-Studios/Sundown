#include "common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(4) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(5) var<storage, read_write> counter_0: SrcCounterAtomic;

fn src_insert_c0(grid: vec3<i32>, lod: u32) {
    let kh = src_probe_key_hash(grid, lod);
    let mask = SRC_HASH_SIZE_0 - 1u;
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let slot = SRC_HASH_OFFSET_0 + ((kh.x + probe) & mask);
        // Lookup stops at the first empty slot; never skip one on a
        // spurious weak-CAS failure.
        var observed = 0u;
        for (var retry = 0u; retry < 4u; retry++) {
            let res = atomicCompareExchangeWeak(&hashmaps[slot].tag, 0u, kh.y);
            if res.exchanged {
                let idx = atomicAdd(&counter_0.probe_count, 1u);
                if idx < SRC_MAX_PROBES_0 {
                    probes[SRC_PROBE_OFFSET_0 + idx] = SrcProbe(grid, lod);
                    atomicStore(&hashmaps[slot].probe_index, idx + 1u);
                    if idx % 64u == 0u {
                        atomicAdd(&counter_0.thread_dispatch_x, 1u);
                    }
                    if idx == 0u {
                        counter_0.probe_dispatch_y = 2u;
                    }
                    if idx % 2u == 0u {
                        atomicAdd(&counter_0.probe_dispatch_x, 1u);
                    }
                }
                return;
            }
            observed = res.old_value;
            if observed != 0u {
                break;
            }
        }
        if observed == 0u || observed == kh.y {
            return;
        }
    }
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    let pixel = src_sample_pixel(gid.x, gid.y, u32(frame_info.frame_index));
    if any(vec2<u32>(pixel) >= size) {
        return;
    }
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        return;
    }

    let position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel, size),
        depth,
        textureLoad(motion_texture, pixel, 0).z,
        u32(frame_info.view_index)
    );
    let receiver = src_receiver(pixel, size, safe_normalize(normal_data.xyz), depth, position, depth_texture, motion_texture);
    let lod = src_select_lod(position, receiver);
    let ds0 = src_spacing(0u, lod.base);
    let stable_pos = src_unjittered_position(pixel, size, position, receiver.normal, ds0);
    let key = src_layer_key(lod.base, receiver.normal, stable_pos);
    src_insert_c0(vec3<i32>(floor(src_grid_position(stable_pos, ds0, key))), key);
    if lod.blend > 0.0 && lod.base < SRC_MAX_LOD {
        let ds_next = src_spacing(0u, lod.base + 1u);
        let next_key = src_layer_key(lod.base + 1u, receiver.normal, stable_pos);
        src_insert_c0(vec3<i32>(floor(src_grid_position(stable_pos, ds_next, next_key))), next_key);
    }
}
