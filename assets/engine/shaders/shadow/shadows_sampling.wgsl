#include "shadow/shadows_common.wgsl"

// ------------------------------------------------------------------------------------
// Shadows
// ------------------------------------------------------------------------------------
#if SHADOWS_ENABLED

fn vsm_shadow_depth(
    world_pos: vec4<f32>,
    view_idx: u32,
    shadow_idx: u32,
    page_offset: texture_storage_2d_array<rgba32float, read>,
    vsm_settings: ASVSMSettings,
) -> f32 {
    let camera_vp = view_buffer[u32(frame_info.view_index)].view_projection_matrix;
    let light_vp = view_buffer[view_idx].view_projection_matrix;
    let vtile_info = vsm_world_to_virtual_tile(world_pos, camera_vp, light_vp, vsm_settings);

    let page_index = vtile_info.clipmap_index + shadow_idx * u32(vsm_settings.max_lods);
    let offset = textureLoad(page_offset, vtile_info.tile_coords, page_index);

    let light_projection = view_buffer[view_idx].projection_matrix;

    var adjusted_light_view = view_buffer[view_idx].view_matrix;
    adjusted_light_view[3] = offset;

    let new_light_vp = light_projection * adjusted_light_view;

    let light_clip_pos = vsm_calculate_render_clip_value_from_world_pos(
                                world_pos,
                                vtile_info.clipmap_index,
                                new_light_vp,
                                vsm_settings
                            );
    let depth_ndc = light_clip_pos.z / light_clip_pos.w;

    return depth_ndc;
}

// Performs a 3×3 PCF (percentage-closer filter) from the shadow atlas for the fragment at
// world_pos. It uses the same virtual-→physical mapping logic as the regular
// sample helper and falls back to 1.0 when the page is not resident.
fn vsm_sample_shadow(
    ref_depth: f32,
    world_pos: vec4<f32>,
    view_idx: u32,
    shadow_idx: u32,
    page_table: texture_storage_2d_array<r32uint, read>,
    settings: ASVSMSettings,
) -> ShadowFilterResult {
    var out: ShadowFilterResult;

    // Build tile mappings
    let camera_vp = view_buffer[u32(frame_info.view_index)].view_projection_matrix;
    let light_vp = view_buffer[view_idx].view_projection_matrix;
    let vtile_info = vsm_world_to_virtual_tile(world_pos, camera_vp, light_vp, settings);
    let ptile_info = vsm_vtile_to_ptile(vtile_info, settings, shadow_idx, page_table);

    // 3×3 PCF gather inside the atlas
    let mem_pool = ptile_info.memory_pool_index;
    let phys_dim = u32(settings.physical_dim);
    let tile_size = u32(settings.tile_size);

    let pixel = ptile_info.physical_pixel;

    let tile_origin = ptile_info.physical_xy * tile_size;
    let tile_last = tile_origin + vec2<u32>(tile_size - 1u);
    let base_index = mem_pool * phys_dim * phys_dim;
    let x0 = pixel.x;
    let y0 = pixel.y;
    let x1 = max(x0, tile_origin.x + 1u) - 1u;
    let y1 = max(y0, tile_origin.y + 1u) - 1u;
    let x2 = min(x0 + 1u, tile_last.x);
    let y2 = min(y0 + 1u, tile_last.y);

    let idx00 = base_index + y0 * phys_dim + x0;
    let idx10 = base_index + y0 * phys_dim + x1;
    let idx01 = base_index + y1 * phys_dim + x0;
    let idx11 = base_index + y1 * phys_dim + x1;
    let idx02 = base_index + y2 * phys_dim + x0;
    let idx12 = base_index + y2 * phys_dim + x1;
    let idx20 = base_index + y0 * phys_dim + x2;
    let idx21 = base_index + y1 * phys_dim + x2;
    let idx22 = base_index + y2 * phys_dim + x2;

    let d00 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx00]));
    let d10 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx10]));
    let d01 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx01]));
    let d11 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx11]));
    let d02 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx02]));
    let d12 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx12]));
    let d20 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx20]));
    let d21 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx21]));
    let d22 = select(0.0, 1.0, ref_depth >= unpack_depth(shadow_atlas_depth[idx22]));

    // Average the nine sampled depths (simple PCF)
    let filtered = (d00 + d10 + d01 + d11 + d02 + d12 + d20 + d21 + d22) / 9.0;

    if !ptile_info.is_resident {
        out.depth = 1.0;   // fully lit
        out.valid = false;
        return out;
    }

    out.depth = filtered;
    out.valid = true;

    return out;
}

#endif
