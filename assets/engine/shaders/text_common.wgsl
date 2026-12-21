struct GlyphData {
    width: u32,
    height: u32,
    x: i32,
    y: i32,
};

struct UIData {
    origin: vec4<f32>,
    x_axis: vec4<f32>,
    y_axis: vec4<f32>,
    uv_rect: vec4<f32>,
    color: vec4<f32>,
    border_color: vec4<f32>,
    params: vec4<f32>,
};

#if TEXT_SHADOWS
@group(1) @binding(7) var<storage, read> ui_text_glyphs: array<u32>;
@group(1) @binding(8) var<storage, read> font_glyph_data: array<GlyphData>;
@group(1) @binding(9) var font_page_texture: texture_2d<f32>;
@group(1) @binding(10) var<storage, read> ui_data: array<UIData>;
#else
@group(2) @binding(0) var<storage, read> ui_text_glyphs: array<u32>;
@group(2) @binding(1) var<storage, read> font_glyph_data: array<GlyphData>;
@group(2) @binding(2) var font_page_texture: texture_2d<f32>;
@group(2) @binding(3) var<storage, read> ui_data: array<UIData>;
#endif

fn atlas_uv(entity_row: u32, corner_uv: vec2<f32>) -> vec2<f32> {
    let data = ui_data[entity_row];
    let glyph_data = font_glyph_data[ui_text_glyphs[entity_row]];

    var corner_offset = corner_uv;
    corner_offset.y = 1.0 - corner_offset.y;

    let page_texture_size = max(data.uv_rect.zw, vec2<f32>(1.0));
    var uv_top_left = vec2<f32>(f32(glyph_data.x), f32(glyph_data.y)) / page_texture_size;
    let uv_size = vec2<f32>(f32(glyph_data.width), f32(glyph_data.height)) / page_texture_size;

    uv_top_left.y = 1.0 - uv_top_left.y - uv_size.y;
    return uv_top_left + corner_offset * uv_size;
}

fn ui_3d_local_position(uv: vec2<f32>, entity_id: u32) -> vec4<f32> {
    let instance = ui_data[entity_id];
    return vec4<f32>(
        instance.origin.xyz + instance.x_axis.xyz * uv.x + instance.y_axis.xyz * uv.y,
        1.0
    );
}

fn ui_3d_world_position(uv: vec2<f32>, entity_id: u32, entity_transform: EntityTransform) -> vec4<f32> {
    return entity_transform.transform * ui_3d_local_position(uv, entity_id);
}
