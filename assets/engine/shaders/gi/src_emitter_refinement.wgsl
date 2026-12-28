#include "gi/src_emitter_influence_common.wgsl"
var<private> src_refinement_disabled: bool = false;
fn src_emitter_influence_test(bit: u32) -> bool {
    let word = bit >> 5u;
    return (textureLoad(emitter_influence,vec2<i32>(i32(word & 255u),i32(word >> 8u)),0).r & (1u << (bit & 31u))) != 0u;
}
fn src_emitter_influence_cell(cell: vec3<i32>) -> bool {
    let bits = src_emitter_influence_bits(cell);
    return src_emitter_influence_test(bits.x) && src_emitter_influence_test(bits.y);
}
fn src_emitter_influence_at(position: vec3<f32>) -> bool {
    return src_emitter_influence_cell(vec3<i32>(floor(position / SRC_EMITTER_INFLUENCE_WIDTH)));
}
fn src_emitter_influence_near(position: vec3<f32>, margin: f32) -> bool {
    let lo = vec3<i32>(floor((position - margin) / SRC_EMITTER_INFLUENCE_WIDTH));
    let hi = vec3<i32>(floor((position + margin) / SRC_EMITTER_INFLUENCE_WIDTH));
    for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                if src_emitter_influence_cell(vec3<i32>(x,y,z)) { return true; }
            }
        }
    }
    return false;
}
fn src_refined_lod(lod: SrcLod, position: vec3<f32>, normal: vec3<f32>) -> SrcLod {
    if !src_refinement_disabled && SRC_FORCE_LOD < 0 && src_world_mode == 1u && lod.base >= SRC_EMITTER_REFINED_LOD && src_plane_axis(normal) < 3u && src_emitter_influence_at(position) {
        return SrcLod(SRC_EMITTER_REFINED_LOD,0.0);
    }
    return lod;
}

fn src_refinement_point(p: SrcProbe, level: u32) -> vec3<f32> {
    var point = (vec3<f32>(p.grid) + 0.5) * src_spacing(level,src_parent_lod(p.lod));
    let axis = (p.lod >> 4u) & 3u;
    if axis != 0u {point[axis - 1u] = f32(bitcast<i32>(p.lod) >> 7u) * SRC_BASE_SPACING;}
    return point;
}
fn src_refinement_probe(p: SrcProbe, level: u32) -> bool {
    return !src_refinement_disabled && SRC_FORCE_LOD < 0 && src_parent_lod(p.lod) == SRC_EMITTER_REFINED_LOD && ((p.lod >> 4u) & 3u) != 0u && src_emitter_influence_near(src_refinement_point(p,level),src_spacing(level,SRC_EMITTER_REFINED_LOD) * 2.0);
}
