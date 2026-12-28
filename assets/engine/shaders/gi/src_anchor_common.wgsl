// Both closest tangent hits are outward-facing, opposed faces of one slab.
// A repair must remain within the cell. If both exits are in the cell the
// address spans two disconnected exposed portions; leave it to native rays.
fn src_anchor_slab_exits(position: f32, center: f32, spacing: f32, low: f32, high: f32) -> vec2<f32> {
    let lo = position - low - 0.002;
    let hi = position + high + 0.002;
    let lo_inside = abs(lo - center) < spacing * 0.5;
    let hi_inside = abs(hi - center) < spacing * 0.5;
    if lo_inside == hi_inside { return vec2<f32>(0.0); }
    return vec2<f32>(select(lo,hi,hi_inside),1.0);
}
