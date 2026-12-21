#define CUSTOM_DEPTH_VS
#define CUSTOM_RASTER_VS
#define CUSTOM_VERTEX_POSITION
#define CUSTOM_DEPTH_FRAGMENT_MASK
#define CUSTOM_RASTER_FRAGMENT_MASK
#define CUSTOM_FORWARD_FRAGMENT
#define CUSTOM_RESOLVE_FRAGMENT
#define CUSTOM_RESOLVE_WORLD_POSITION

#include "visibility/visibility_draw_base.wgsl"

#include "text_common.wgsl"

fn text_alpha(entity_row: u32, uv: vec2<f32>) -> f32 {
    let sample_color = textureSample(font_page_texture, global_sampler, uv);

    let dist = median3(sample_color.r, sample_color.g, sample_color.b);
    let sd = dist - 0.5;
    let w = fwidth(sd);

    return smoothstep(-w, w, sd);
}

fn text_coverage_mask(position: vec4<f32>, entity_row: u32, uv: vec2<f32>) -> f32 {
    let alpha = text_alpha(entity_row, atlas_uv(entity_row, uv));
#if TRANSPARENT
    return alpha;
#else
    return alpha - dither_mask(position.xy / frame_info.resolution, frame_info.resolution);
#endif
}

#if MESHLET_DEPTH_PASS
fn depth_vertex(v_out: ptr<function, DepthVertexOutput>) -> DepthVertexOutput {
    var output = *v_out;
    if output.entity_id == INVALID_IDX {
        return output;
    }
    let view_index = u32(frame_info.view_index);
    output.position = view_buffer[view_index].view_projection_matrix * ui_3d_world_position(output.uv, output.entity_id, entity_transforms[output.entity_id]);
    return output;
}

fn depth_fragment_mask(input: DepthVertexOutput) -> f32 {
    return text_coverage_mask(input.position, input.entity_id, input.uv);
}

#endif

#if MESHLET_RASTER_PASS
fn raster_vertex(v_out: ptr<function, RasterVertexOutput>) -> RasterVertexOutput {
    var output = *v_out;
    if output.entity_id == INVALID_IDX {
        return output;
    }
    let view_index = u32(frame_info.view_index);
    output.position = view_buffer[view_index].view_projection_matrix * ui_3d_world_position(output.uv, output.entity_id, entity_transforms[output.entity_id]);
    return output;
}

fn raster_fragment_mask(input: RasterVertexOutput) -> f32 {
    return text_coverage_mask(input.position, input.entity_id, input.uv);
}

fn forward_fragment(
    input: RasterVertexOutput,
    f_out: ptr<function, ForwardFragmentOutput>
) -> ForwardFragmentOutput {
    let data = ui_data[input.entity_id];
    let alpha = text_alpha(input.entity_id, atlas_uv(input.entity_id, input.uv)) * data.color.a;
    f_out.color = vec4<f32>(data.color.rgb, alpha);
    return *f_out;
}

#endif

#if MESHLET_RESOLVE_PASS
fn resolve_world_position(
    decoded: DecodedVertex,
    entity_id: u32,
    entity_transform: EntityTransform
) -> vec4<f32> {
    return ui_3d_world_position(decoded.uv, entity_id, entity_transform);
}

fn resolve_fragment(
    input: ResolveFragmentInput,
    f_out: ptr<function, ResolveFragmentOutput>
) -> ResolveFragmentOutput {
    let entity_row = input.entity_id;
    let glyph_uv = atlas_uv(entity_row, input.uv);
    let alpha = text_alpha(entity_row, glyph_uv);
    let data = ui_data[entity_row];

    f_out.albedo = vec4<f32>(data.color.rgb, alpha * data.color.a);
    f_out.smra = vec4<f32>(1.0, 0.5, 0.1, 1.0);
    f_out.normal = vec4<f32>(
        safe_normalize(cross(data.x_axis.xyz, data.y_axis.xyz)),
        1.0
    );
    f_out.motion_emissive.a = data.params.z;

    return *f_out;
}

#endif
