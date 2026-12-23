#include "common.wgsl"
#include "visibility/visibility_common.wgsl"
#include "shadow/shadows_common.wgsl"

// ------------------------------------------------------------------------------------
// Data Structures
// ------------------------------------------------------------------------------------ 

struct ShadowMeshletCullParams {
    view_index: u32,
    clipmap_index: u32,
    shadow_index: u32,
    meshlet_count: u32,
}

// ------------------------------------------------------------------------------------
// Buffers
// ------------------------------------------------------------------------------------ 

@group(1) @binding(0) var<storage, read> entity_transforms: array<EntityTransform>;
@group(1) @binding(1) var<storage, read> frustum_result: ShadowDrawInput;
@group(1) @binding(2) var<storage, read> object_instances: array<ObjectInstance>;
@group(1) @binding(3) var<uniform> params: ShadowMeshletCullParams;
@group(1) @binding(4) var<uniform> vsm_settings: ASVSMSettings;
@group(1) @binding(5) var<storage, read> entity_flags: array<u32>;
// Last consumer of feedback: claim each visible page once across overlapping meshlets and poses.
@group(1) @binding(6) var<storage, read_write> bitmask: array<atomic<u32>>;
@group(1) @binding(7) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(8) var page_table: texture_storage_2d_array<r32uint, read_write>;
@group(1) @binding(9) var page_offset: texture_storage_2d_array<rgba32float, write>;
@group(1) @binding(10) var<storage, read> meshlets: array<MeshletRecord>;

// ------------------------------------------------------------------------------------
// Helper Functions
// ------------------------------------------------------------------------------------ 

// Project the local box onto the directional light's two clip axes without enumerating corners.
fn mark_pose(transform: mat4x4<f32>, center: vec3<f32>, extent: vec3<f32>) {
    let view_index = params.view_index;
    let vp = view_buffer[view_index].view_projection_matrix;
    let lod = params.clipmap_index;
    let world = transform * vec4<f32>(center, 1.0);
    let projected = vp * transform;
    let radius = (abs(projected[0].xy) * extent.x + abs(projected[1].xy) * extent.y + abs(projected[2].xy) * extent.z) / f32(bitmask_pow2(lod));
    let sample_center = vsm_calculate_sample_clip_value_from_world_pos(world, lod, vp, vsm_settings).xy;
    let render_center = sample_center + vsm_snapped_translation_for_lod(vp, lod, vsm_settings).xy;
    if any(abs(render_center) > vec2<f32>(1.0) + radius) {
        return;
    }

    let count = i32(vsm_settings.virtual_tiles_per_row);
    let tile_scale = 0.5 * f32(count);
    let first = vec2<i32>(floor((sample_center - radius + 1.0) * tile_scale));
    let last = vec2<i32>(floor((sample_center + radius + 1.0) * tile_scale));
    let span = min(last - first + 1, vec2<i32>(count));
    let slice = params.shadow_index * u32(vsm_settings.max_lods) + lod;
    for (var y = 0; y < span.y; y++) {
        for (var x = 0; x < span.x; x++) {
            let tile = vec2<u32>(((first + vec2<i32>(x, y)) % count + count) % count);
            let bits = vsm_get_virtual_tile_word_and_mask(tile, lod, params.shadow_index, vsm_settings);
            let claimed = atomicAnd(&bitmask[bits.x], ~bits.y) & bits.y;
            if claimed == 0u { continue; }
            let pte = textureLoad(page_table, tile, slice).r;
            if !vsm_pte_is_resident(pte) { continue; }
            textureStore(page_table, tile, slice, vec4<u32>(vsm_pte_mark_dirty_lingering(pte)));
            textureStore(page_offset, tile, slice, view_buffer[view_index].view_matrix[3]);
        }
    }
}

fn mark_cluster(id: u32, transform: mat4x4<f32>) {
    let index = id - 1u;
    if index >= arrayLength(&meshlets) { return; }
    let meshlet = meshlets[index];
    let center = (meshlet.bounds_min + meshlet.bounds_max) * 0.5;
    let extent = (meshlet.bounds_max - meshlet.bounds_min) * 0.5;
    mark_pose(transform, center, extent);
}

@compute @workgroup_size(256)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
#if SHADOWS_ENABLED
    if gid.x >= params.meshlet_count || params.clipmap_index >= u32(vsm_settings.max_lods) { return; }
    let instance = frustum_result.selection[gid.x];
    if instance.object_instance_index >= arrayLength(&object_instances) || (instance.current_id | instance.previous_id) == 0u { return; }
    let row = get_entity_row(object_instances[instance.object_instance_index].row);
    if row >= arrayLength(&entity_index_lookup) { return; }
    let entity = entity_index_lookup[row];
    if entity >= arrayLength(&entity_flags) || entity >= arrayLength(&entity_transforms) { return; }
    let moved = (entity_flags[entity] & EF_MOVED) != 0u;
    if !moved && instance.current_id == instance.previous_id { return; }

    let poses = entity_transforms[entity];
    mark_cluster(instance.current_id, poses.transform);
    if moved && poses.prev_transform[3].w != 0.0 {
        mark_cluster(instance.previous_id, poses.prev_transform);
    } else {
        mark_cluster(instance.previous_id, poses.transform);
    }
#endif
}
