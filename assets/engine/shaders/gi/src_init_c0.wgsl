#include "common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var depth_texture: texture_2d<f32>;
@group(1) @binding(1) var normal_texture: texture_2d<f32>;
@group(1) @binding(2) var motion_texture: texture_2d<f32>;
@group(1) @binding(3) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(4) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(5) var<storage, read_write> counter_0: SrcCounterAtomic;

@group(1) @binding(6) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(7) var<storage, read_write> ray_indices: array<u32>;

fn src_insert_c0(grid: vec3<i32>, lod: u32) -> u32 {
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
                    ranges.slot[idx] = slot;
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
                return slot;
            }
            observed = res.old_value;
            if observed != 0u {
                break;
            }
        }
        if observed == kh.y { return slot; }
        if observed == 0u { break; }
    }
    return INVALID_IDX;
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(depth_texture);
    let pixel = vec2<i32>(gid.xy);
    if any(vec2<u32>(pixel) >= size) {
        return;
    }
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal_data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || normal_data.w <= 0.0 || dot(normal_data.xyz, normal_data.xyz) <= 1e-8 {
        return;
    }

    let raster_position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel, size),
        depth,
        textureLoad(motion_texture, pixel, 0).z,
        u32(frame_info.view_index)
    );
    let receiver = src_receiver(pixel, size, safe_normalize(normal_data.xyz), depth, raster_position, depth_texture, motion_texture);
    let address_normal = src_address_normal(normal_data.xyz, receiver.normal, receiver.planar);
    let position = src_probe_position(pixel, size, raster_position, address_normal);
    let lod = src_select_lod(position, address_normal, size.y, true);
    let key = src_leaf_key(lod.base, address_normal, position);
    let grid = vec3<i32>(floor(src_probe_coords(position, 0u, key)));
    let slot = src_insert_c0(grid, key);
    ray_indices[gid.y * size.x + gid.x] = slot;
    if slot != INVALID_IDX { atomicAdd(&ranges.cursor[slot], 1u); }
    if lod.blend > 0.0 && lod.base < SRC_MAX_LOD {
        let next = src_insert_c0(grid >> vec3<u32>(1u), key + 1u);
        if next != INVALID_IDX { atomicAdd(&ranges.cursor[next], 1u); }
    }
}
