#include "gi/src_source_chart_common.wgsl"
var<private> receiver_chart: u32;
var<private> tap_indices: array<u32,24>;
var<private> tap_weights: array<f32,24>;
var<private> tap_count: u32;

fn source_plane_weights(f: f32) -> vec3<f32> {
    let left = 0.5 * (1.0 - f) * (1.0 - f);let right = 0.5 * f * f;return vec3<f32>(left,1.0 - left - right,right);
}
fn source_resolve_tap(grid: vec3<i32>, key: u32, receiver: FarReceiver, weight: f32) {
    if weight <= 0.0 {return;}
    var slot = src_lookup_local(0u,grid,key);
    if slot == INVALID_IDX {return;}
    let plane = (key >> 4u) & 3u;
    if plane == 0u {
        let first = hash(receiver_chart) & (SRC_CHART_SLOTS - 1u);
        for (var k = 0u; k < SRC_CHART_SLOTS; k++) {
            let record = src_chart_record(slot,(first + k) & (SRC_CHART_SLOTS - 1u));
            if chart_words[record] == receiver_chart {
                if chart_words[record + 2u] > 0u { slot = chart_words[record + 2u] - 1u; }
                break;
            }
            if chart_words[record] == 0u {break;}
        }
    }
    let anchor = textureLoad(anchors,src_source_anchor_coord(slot),0);
    if anchor.w == 0u {return;}
    if plane == 0u {
        let n = src_source_anchor_normal(anchor.w);
        let delta = bitcast<vec3<f32>>(anchor.xyz) - receiver.position;
        let spacing = src_spacing(0u,src_parent_lod(key));
        if dot(n,receiver.geometric) < 0.8 || abs(dot(delta,n)) > max(0.01,spacing * 0.3 + receiver.lod_error) {return;}
    }
    if tap_count < 24u {
        tap_indices[tap_count] = slot;tap_weights[tap_count] = weight;tap_count++;
    }
}
fn source_resolve_taps(position: vec3<f32>, receiver: FarReceiver, key: u32, shell_weight: f32) {
    let coords = src_probe_coords(position,0u,key);
    let plane = (key >> 4u) & 3u;
    if plane != 0u {
        let x = plane % 3u;let y = (plane + 1u) % 3u;
        let wx = source_plane_weights(fract(coords[x]));
        let wy = source_plane_weights(fract(coords[y]));
        for (var k = 0u; k < 9u; k++) {
            var grid = vec3<i32>(floor(coords));
            grid[x]       += i32(k % 3u) - 1;grid[y]       += i32(k / 3u) - 1;
            source_resolve_tap(grid,key,receiver,wx[k % 3u] * wy[k / 3u] * shell_weight);
        }
    } else {
        let f = fract(coords - 0.5);
        let base = vec3<i32>(floor(coords - 0.5));
        for (var k = 0u; k < 8u; k++) {
            let offset = vec3<i32>(i32(k & 1u),i32((k >> 1u) & 1u),i32(k >> 2u));
            let weights = vec3<f32>(1.0) - abs(vec3<f32>(offset) - f);
            source_resolve_tap(base + offset,key,receiver,weights.x * weights.y * weights.z * shell_weight);
        }
    }
}
fn source_resolve_shells(position: vec3<f32>, receiver: FarReceiver, key: u32, lod: SrcLod) {
    let first = tap_count;
    if lod.blend < 1.0 {source_resolve_taps(position,receiver,key,1.0);}
    let middle = tap_count;
    if lod.base < SRC_MAX_LOD && lod.blend > 0.0 {source_resolve_taps(position,receiver,key + 1u,1.0);}
    var low_mass = 0.0;
    var high_mass = 0.0;
    for (var i = first; i < middle; i++) {low_mass     += tap_weights[i];}
    for (var i = middle; i < tap_count; i++) {high_mass     += tap_weights[i];}
    let low_blend = select(1.0,1.0 - lod.blend,high_mass > 0.0);
    let high_blend = select(1.0,lod.blend,low_mass > 0.0);
    for (var i = first; i < middle; i++) {tap_weights[i]     *= low_blend / max(low_mass,1e-6);}
    for (var i = middle; i < tap_count; i++) {tap_weights[i]     *= high_blend / max(high_mass,1e-6);}
}
fn source_resolve_wider(position: vec3<f32>, receiver: FarReceiver, key: u32) {
    let coords = src_probe_coords(position,0u,key);let center = vec3<i32>(floor(coords));
    let plane = (key >> 4u) & 3u;
    for (var z = -1; z <= 1; z++) {for (var y = -1; y <= 1; y++) {for (var x = -1; x <= 1; x++) {
                let off = vec3<i32>(x,y,z);
                if plane != 0u && off[plane - 1u] != 0 {continue;}
                let d = vec3<f32>(center + off) + 0.5 - coords;
                let weight = max(0.0,1.0 - length(d) / 1.8);
                source_resolve_tap(center + off,key,receiver,weight);
            }}}
}
fn source_resolve_visibility(slot: u32) -> array<f32,16> {
    var result: array<f32,16>;
    var total = 0.0;
    var fully_visible = 0.0;
    for (var tap = 0u; tap < tap_count; tap++) {
        let data = textureLoad(source_field,src_source_coord(tap_indices[tap],slot),0);
        let mask = src_source_mask(data.x,slot);
        let weight = tap_weights[tap];
        total     += weight;
        if mask == 0u {continue;}
        if mask == 65535u {fully_visible     += weight;continue;}
        for (var j = 0u; j < 16u; j++) {
            result[j]     += f32((mask >> j) & 1u) * weight;
        }
    }
    let inverse = 1.0 / max(total,1e-6);
    for (var j = 0u; j < 16u; j++) {result[j] = (result[j] + fully_visible) * inverse;}
    return result;
}

fn src_source_build_taps(pixel: vec2<i32>, size: vec2<u32>, receiver: FarReceiver) {
    src_world_mode = params.world_mode;
    src_refinement_disabled = params._pad0 != 0u;
    var actual = receiver;
    let geo = textureLoad(receiver_geometry,pixel,0).x;
    if geo != 0u {actual.geometric = src_source_anchor_normal(geo);}
    receiver_chart = src_chart_key(receiver.position,geo);
    let address = src_address_normal(receiver.normal,receiver.geometric,receiver.planar);
    let position = src_probe_position(pixel,size,receiver.position,SrcReceiver(receiver.geometric,receiver.planar));
    let lod = src_refined_lod(src_select_lod(position,address,size.y,false),position,address);
    let key = src_leaf_key(lod.base,address,position);
    tap_count = 0u;
    let actual_axis = src_plane_axis(actual.geometric);
    if actual_axis < 3u && src_plane_axis(address) != actual_axis {
        let exact_key = src_leaf_key(lod.base,actual.geometric,actual.position);
        source_resolve_shells(actual.position,actual,exact_key,lod);
        if tap_count > 0u {return;}
    }
    source_resolve_shells(position,actual,key,lod);
    if tap_count == 0u {
        let allocated = src_refined_lod(src_select_lod(position,address,size.y,true),position,address);
        let alloc_key = src_leaf_key(allocated.base,address,position);
        source_resolve_taps(position,actual,alloc_key,1.0);
        if tap_count == 0u {source_resolve_wider(position,actual,alloc_key);}
    }
    if tap_count == 0u && actual_axis < 3u {
        let exact_key = src_leaf_key(lod.base,actual.geometric,actual.position);
        source_resolve_wider(actual.position,actual,exact_key);
    }
}
