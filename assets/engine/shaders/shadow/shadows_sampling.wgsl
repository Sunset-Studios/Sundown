#include "shadow/shadows_common.wgsl"

#if SHADOWS_ENABLED
// One raster subpixel of XY uncertainty, converted to reverse-Z by the receiver gradient.
const vsm_raster_subpixel = 1.0 / 256.0;

// Search the opposite row or column, widening only for narrow triangle tips.
const vsm_axis_offsets = array<i32, 7>(0, 1, -1, 2, -2, 4, -4);

fn vsm_surface_id(pixel: vec2<i32>) -> vec2<u32> {
    return vec2<u32>(textureLoad(visibility_entity_texture, pixel, 0).r, textureLoad(visibility_surface_texture, pixel, 0).r);
}

// At primitive boundaries the other quad lane may belong to a different plane.
fn vsm_receiver_axis(
    position: vec3<f32>,
    axis: vec3<f32>,
    pixel: vec2<i32>,
    step: vec2<i32>,
    surface: vec2<u32>,
    view_index: u32
) -> vec3<f32> {
    let dims = textureDimensions(depth_texture);
    for (var i = 0; i < 7; i++) {
        let neighbor = pixel + step + step.yx * vsm_axis_offsets[i];
        if all(neighbor >= vec2<i32>(0)) && all(neighbor < vec2<i32>(dims)) && all(vsm_surface_id(neighbor) == surface) {
            let depth = textureLoad(depth_texture, neighbor, 0).r;
            let uv = coord_to_uv(neighbor, dims);
            let correction = textureLoad(motion_emissive_texture, neighbor, 0).z;
            return visibility_reconstruct_corrected_position(uv, depth, correction, view_index) - position;
        }
    }
    return axis;
}

// Split IDs into exactly representable halves before taking quad differences.
fn vsm_receiver_plane(position: vec3<f32>, pixel: vec2<i32>, view_index: u32) -> vec3<f32> {
    let surface = vsm_surface_id(pixel);
    let halves = vec4<f32>(vec4<u32>(surface & vec2<u32>(65535u), surface >> vec2<u32>(16u)));
    let edge_x = any(dpdxFine(halves) != vec4<f32>(0.0));
    let edge_y = any(dpdyFine(halves) != vec4<f32>(0.0));
    let quad_dx = dpdxFine(position);
    let quad_dy = dpdyFine(position);
    var dx = quad_dx;
    var dy = quad_dy;
    let opposite = (pixel & vec2<i32>(1)) * 2 - 1;
    if edge_x {
        dx = vsm_receiver_axis(position, dx, pixel, vec2<i32>(opposite.x, 0), surface, view_index);
    }
    if edge_y {
        dy = vsm_receiver_axis(position, dy, pixel, vec2<i32>(0, opposite.y), surface, view_index);
    }
    let plane = cross(dx, dy);
    return select(plane, cross(quad_dx, quad_dy), all(plane == vec3<f32>(0.0)));
}

// Directional clipmaps scale XY by the LOD but retain the original reverse-Z range.
fn vsm_receiver_gradient(plane: vec3<f32>, view_idx: u32, lod: u32, settings: ASVSMSettings) -> vec2<f32> {
    let light_normal = (view_buffer[view_idx].view_matrix * vec4<f32>(plane, 0.0)).xyz;
    let texel_size = 2.0 * settings.clip0_extent * f32(bitmask_pow2(lod)) / settings.virtual_dim;
    let depth_scale = view_buffer[view_idx].projection_matrix[2].z * texel_size;
    let denominator = max(abs(light_normal.z), max(0.05 * length(light_normal), 1e-12));
    return -light_normal.xy * sign(light_normal.z) * depth_scale / denominator;
}

// Evaluate the receiver plane at each actual texel center, including clamped edge taps.
fn vsm_sample_shadow(
    world_pos: vec4<f32>,
    plane: vec3<f32>,
    view_idx: u32,
    shadow_idx: u32,
    page_table: texture_storage_2d_array<r32uint, read>,
    page_offset: texture_storage_2d_array<rgba32float, read>,
    settings: ASVSMSettings,
) -> ShadowFilterResult {
    let camera_vp = view_buffer[u32(frame_info.view_index)].view_projection_matrix;
    let light_vp = view_buffer[view_idx].view_projection_matrix;
    let tile = vsm_world_to_virtual_tile(world_pos, camera_vp, light_vp, settings);
    let physical = vsm_vtile_to_ptile(tile, settings, shadow_idx, page_table);
    if !physical.is_resident {
        return ShadowFilterResult(1.0, false);
    }

    let lod = tile.clipmap_index;
    let slice = lod + shadow_idx * u32(settings.max_lods);
    var light_view = view_buffer[view_idx].view_matrix;
    light_view[3] = textureLoad(page_offset, tile.tile_coords, slice);
    let cached_vp = view_buffer[view_idx].projection_matrix * light_view;
    let clip = cached_vp * world_pos;
    let depth = clip.z / clip.w;
    let gradient = vsm_receiver_gradient(plane, view_idx, lod, settings);
    let raster_error = dot(abs(gradient), vec2<f32>(vsm_raster_subpixel));
    let sample_clip = vsm_calculate_sample_clip_value_from_world_pos(world_pos, lod, light_vp, settings);
    let subpixel = fract((sample_clip.xy * 0.5 + 0.5) * settings.virtual_dim) - 0.5;
    let local = vec2<i32>(tile.local_pixel);
    let last = vec2<i32>(i32(settings.tile_size) - 1);
    var visibility = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let tap = clamp(local + vec2<i32>(x, y), vec2<i32>(0), last);
            let delta = tap - local;
            let index = i32(physical.physical_id) + delta.y * i32(settings.physical_dim) + delta.x;
            let reference = depth + raster_error + dot(gradient, vec2<f32>(delta) - subpixel);
            let stored = unpack_depth(shadow_atlas_depth[index]);

            visibility = visibility + select(0.0, 1.0, reference >= stored);
        }
    }
    return ShadowFilterResult(visibility / 9.0, true);
}
#endif
