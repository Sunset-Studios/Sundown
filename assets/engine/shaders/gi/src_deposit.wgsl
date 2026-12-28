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
@group(1) @binding(10) var<storage, read_write> indices_and_samples: array<u32>;
@group(1) @binding(11) var guided_radiance: texture_2d<f32>;

@group(1) @binding(12) var<storage, read_write> oldest: SrcHistory;
@group(1) @binding(13) var<uniform> baseline_counter: SrcCounter;
@group(1) @binding(14) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"

#include "gi/src_interval.wgsl"

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_world_mode = baseline_counter._pad0;
    src_refinement_disabled = baseline_counter._pad4 != 0u;
    let size = textureDimensions(ray_radiance);
    if any(gid.xy >= size) { return; }
    let pixel = vec2<i32>(gid.xy);
    let index = gid.y * size.x + gid.x;
    oldest.observations[index] = SrcObservation();
    let ray = textureLoad(ray_radiance, pixel, 0);
    if ray.w < 0.0 {
        indices_and_samples[index] = 0u;
        if ray.w != -2.0 { indices_and_samples[index + size.x * size.y] = 0u; }
        return;
    }

    let depth = textureLoad(depth_texture, pixel, 0).r;
    let normal = textureLoad(normal_texture, pixel, 0).xyz;
    let shading_normal = safe_normalize(normal);
    let raster_position = visibility_reconstruct_corrected_position(
        coord_to_uv(pixel, size),
        depth,
        textureLoad(motion_texture, pixel, 0).z,
        u32(frame_info.view_index)
    );
    let receiver = src_receiver(pixel, size, shading_normal, depth, raster_position, depth_texture, motion_texture);
    let address_normal = src_address_normal(normal, receiver.normal, receiver.planar);
    let position = src_probe_position(pixel, size, raster_position, receiver);
    let lod = src_refined_lod(src_select_lod(position, address_normal, size.y, true),position,address_normal);
    var direction: vec3<f32>;
    if src_use_stratified(lod.base, baseline_counter.probe_count) {
        direction = src_stratified_direction(indices_and_samples[index], receiver.normal);
    } else {
        direction = src_primary_direction(indices_and_samples[index], receiver.normal);
    }
    let direction_bin = src_dir_index(src_encode_sphere(direction), 3u);
    let q_rgb = src_quantize_radiance(select(ray.rgb, vec3<f32>(1.0), SRC_UNIT_RADIANCE));
    var guided = vec3<u32>(0u);
    if !SRC_UNIT_RADIANCE {
        guided = src_quantize_radiance(textureLoad(guided_radiance,pixel,0).rgb);
    }
    let cosine = max(dot(direction, receiver.normal), 0.0);
    indices_and_samples[index] = surface_cache_encode(max(vec3<f32>(0.0),ray.rgb * (2.0 * cosine) + vec3<f32>(guided) * SRC_RADIANCE_INV_SCALE));
    let terminal = src_rank_terminal(ray.w, lod.base);
    let key = src_leaf_key(lod.base, address_normal, position);
    let grid = vec3<i32>(floor(src_probe_coords(position, 0u, key)));
    let leaf = src_deposit_lod(grid, direction_bin, q_rgb, terminal, key, guided, false);
    var path = leaf | (direction_bin << 16u) | (terminal << 27u);
    let collect_other = lod.blend > 0.0 || ((src_world_mode != 0u || src_plane_axis(address_normal) == 3u) && src_allow_broad_shells(baseline_counter.probe_count));
    if collect_other && lod.base < SRC_MAX_LOD {
        let next_terminal = src_rank_terminal(ray.w, lod.base + 1u);
        let next = src_deposit_lod(grid >> vec3<u32>(1u), direction_bin, q_rgb, next_terminal, key + 1u, guided, false);
        if next != INVALID_IDX { path = path | 0x80000000u | (next_terminal << 29u); }
    }
    if leaf != INVALID_IDX {
        oldest.observations[index] = SrcObservation(path, surface_cache_encode(ray.rgb), surface_cache_encode(vec3<f32>(guided) * SRC_RADIANCE_INV_SCALE));
    }
}
