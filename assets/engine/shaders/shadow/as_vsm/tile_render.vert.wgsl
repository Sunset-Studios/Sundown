// AS-VSM Stage B: Render Shadow Casters into shadow atlas (Vertex)
// Renders geometry into each requested tile viewport.
#include "common.wgsl"
#include "visibility/visibility_common.wgsl"
#include "shadow/shadows_common.wgsl"

@group(1) @binding(0) var<storage, read> entity_transforms: array<EntityTransform>;
@group(1) @binding(1) var<storage, read> visible_meshlets: array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> meshlets: array<MeshletRecord>;
@group(1) @binding(3) var<storage, read> meshlet_vertices: array<u32>;
@group(1) @binding(4) var<storage, read> meshlet_triangles: array<u32>;
@group(1) @binding(5) var<uniform> vsm_settings: ASVSMSettings;
@group(1) @binding(6) var<uniform> light_ub: ShadowCasterLight;

#if TEXT_SHADOWS
#include "text_common.wgsl"

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) glyph_uv: vec2<f32>,
    @location(1) @interpolate(flat) is_text: u32,
};
#else
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};
#endif

@vertex
fn vs(@builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32) -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4<f32>(-2.0, -2.0, 1.0, 1.0);
#if SHADOWS_ENABLED
    let clip_index = light_ub.clip_index;
    let visible_entry = visible_meshlets[ii];
    let entity_row = visible_entry.z;
    let global_meshlet_index = meshlet_index(visible_entry);
    if global_meshlet_index >= arrayLength(&meshlets) {
        return out;
    }

    let meshlet = meshlets[global_meshlet_index];
    let triangle_index = vi / 3u;
    let corner_index = vi % 3u;
    if triangle_index >= meshlet.triangle_count {
        return out;
    }

    let local_triangle_index = meshlet.triangle_offset + triangle_index * 3u + corner_index;
    let local_vertex_index = meshlet_triangles[local_triangle_index];
    let global_vertex_index = meshlet_vertices[meshlet.vertex_offset + local_vertex_index];

    let view_index = light_ub.view_index;
    let vertex = vertex_buffer[global_vertex_index];
    let transform = entity_transforms[entity_row];
    var world_pos = transform.transform * vertex_position4(vertex);
#if TEXT_SHADOWS
  out.is_text = visible_entry.w & OIF_TEXT;
    if out.is_text != 0u {
        let uv = vertex_uv(vertex);
        world_pos = ui_3d_world_position(uv, entity_row, transform);
        out.glyph_uv = atlas_uv(entity_row, uv);
    }
#endif

    let clipmap0_vp = view_buffer[view_index].view_projection_matrix;

    let vtile_info = vsm_world_to_virtual_tile_for_clip(
    world_pos,
    clipmap0_vp,
    vsm_settings,
    clip_index,
  );

    let clip_pos = vsm_calculate_render_clip_value_from_world_pos(
    world_pos,
    vtile_info.clipmap_index,
    clipmap0_vp,
    vsm_settings
  );

    out.position = clip_pos;
#endif
  return out;
}

#if TEXT_SHADOWS
@fragment
fn fs(input: VertexOutput) {
    if input.is_text != 0u {
        let msdf = textureSampleLevel(font_page_texture, global_sampler, input.glyph_uv, 0.0);
        if median3(msdf.r, msdf.g, msdf.b) < 0.5 {
            discard;
        }
    }
}
#endif
