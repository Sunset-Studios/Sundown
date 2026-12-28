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
@group(1) @binding(8) var<storage, read_write> extra_counts: array<atomic<u32>>;

@group(1) @binding(9) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(10) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"
#include "gi/src_insert_c0.wgsl"

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if capacity.enabled == 0u {return;}
    src_world_mode = capacity.mode;
    src_refinement_disabled = capacity._pad1 != 0u;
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
    let topology_sample = (gid.x & 3u) == 0u && (gid.y & 3u) == 0u;
    if topology_sample {
        atomicAdd(&counter_0._pad2,1u);
        if src_plane_axis(address_normal) < 3u {atomicAdd(&counter_0._pad1,1u);}
    }
    let position = src_probe_position(pixel, size, raster_position, receiver);
    let lod = src_refined_lod(src_select_lod(position, address_normal, size.y, true),position,address_normal);
    let key = src_leaf_key(lod.base, address_normal, position);
    let grid = vec3<i32>(floor(src_probe_coords(position, 0u, key)));
    let slot = src_insert_c0(grid, key);
    let stratified = lod.base >= SRC_DISTANT_TICKET_LOD;
    let use_ticket = ((key >> 4u) & 3u) == 0u || stratified;
    let packed_slot = slot | select(0u, SRC_ANGULAR_TICKET_FLAG, use_ticket) | select(0u, SRC_STRATIFIED_TICKET_FLAG, stratified);
    let invalid = select(INVALID_IDX, SRC_STRATIFIED_NO_SLOT, stratified);
    ray_indices[gid.y * size.x + gid.x] = select(packed_slot, invalid, slot == INVALID_IDX);
    if slot != INVALID_IDX {
        atomicAdd(&ranges.cursor[slot], 1u);
        if SRC_FORCE_LOD < 0 && lod.base < SRC_MAX_LOD {
            atomicAdd(&extra_counts[slot], 1u);
            if lod.blend > 0.0 {
                atomicAdd(&extra_counts[SRC_HASH_SIZE_0 + slot], 1u);
            }
        }
    }
}
