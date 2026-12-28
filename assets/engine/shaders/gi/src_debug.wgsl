#include "common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var depth_texture: texture_2d<f32>;
@group(1) @binding(2) var normal_texture: texture_2d<f32>;
@group(1) @binding(3) var motion_texture: texture_2d<f32>;
@group(1) @binding(4) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(5) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(6) var<storage, read> slots: array<vec4<u32>>;
@group(1) @binding(7) var result: texture_storage_2d<rgba16float, write>;

@group(1) @binding(8) var<uniform> capacity: SrcCapacityControl;
@group(1) @binding(9) var emitter_influence: texture_2d<u32>;
#include "gi/src_emitter_refinement.wgsl"
#include "gi/src_lookup.wgsl"

// Fraction of the merge stencil allocated, independent of directional occupancy.
fn src_parent_coverage(level: u32, p: SrcProbe) -> f32 {
    let taps = SRC_PARENT_TAPS;
    var present = 0u;
    for (var k = 0u; k < taps; k++) {
        let parent = SrcProbe((p.grid >> vec3<u32>(1u)) + src_parent_offset(p.grid, k), p.lod);
        present = present + u32(src_lookup_local(level + 1u, parent.grid, parent.lod) != INVALID_IDX);
    }
    return f32(present) / f32(taps);
}

// A Morton quartet contributes one cone if any child was observed, even black.
fn src_debug_occupancy(index: u32) -> vec3<f32> {
    var occupied = 0u;
    var cones = 0u;
    for (var d = 0u; d < stage.dirs; d = d + 4u) {
        var children = 0u;
        for (var i = 0u; i < 4u; i++) {
            let votes = slots[index * stage.dirs + d + i].w;
            children = children + u32((votes & 0xffffu) != 0u);
        }
        occupied = occupied + children;
        cones = cones + u32(children != 0u);
    }
    let bins = select(occupied, cones * 4u, stage.debug_metric == 6u);
    return vec3<f32>(f32(bins) / f32(stage.dirs));
}

// Aggregate raw votes rather than averaging bins with unequal sample counts.
fn src_debug_probe(p: SrcProbe) -> vec3<f32> {
    let index = src_lookup_local(stage.level, p.grid, p.lod);
    if index == INVALID_IDX { return vec3<f32>(1.0, 0.0, 1.0); }
    if stage.debug_metric >= 5u { return src_debug_occupancy(index); }
    if stage.debug_metric == 4u {
        if stage.level == 3u { return vec3<f32>(0.0, 0.0, 1.0); }
        return vec3<f32>(src_parent_coverage(stage.level, p));
    }
    var total = vec3<f32>(0.0);
    var samples = 0u;
    var passes = 0u;
    for (var d = 0u; d < stage.dirs; d++) {
        let raw = slots[index * stage.dirs + d];
        total = total + vec3<f32>(raw.rgb);
        samples = samples + (raw.w & 0xffffu);
        passes = passes + (raw.w >> 16u);
    }
    if samples == 0u { return vec3<f32>(0.0, 1.0, 1.0); }
    if stage.debug_metric == 1u { return total * (SRC_RADIANCE_INV_SCALE / f32(samples)); }
    if stage.debug_metric == 2u { return vec3<f32>(f32(passes) / f32(samples)); }
    return vec3<f32>(min(log2(1.0 + f32(samples)) / 12.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    src_world_mode = capacity.mode;
    src_refinement_disabled = capacity._pad1 != 0u;
    let size = textureDimensions(result);
    if any(gid.xy >= size) { return; }
    let pixel = vec2<i32>(gid.xy);
    let depth = textureLoad(depth_texture, pixel, 0).r;
    let data = textureLoad(normal_texture, pixel, 0);
    if depth >= 1.0 || data.w <= 0.0 || dot(data.xyz, data.xyz) <= 1e-8 {
        textureStore(result, pixel, vec4<f32>(0.0));
        return;
    }
    let raster_position = visibility_reconstruct_corrected_position(coord_to_uv(pixel, size), depth, textureLoad(motion_texture, pixel, 0).z, u32(frame_info.view_index));
    let receiver = src_receiver(pixel, size, safe_normalize(data.xyz), depth, raster_position, depth_texture, motion_texture);
    let address_normal = src_address_normal(data.xyz, receiver.normal, receiver.planar);
    let position = src_probe_position(pixel, size, raster_position, receiver);
    let shell = src_refined_lod(src_select_lod(position, address_normal, size.y, false),position,address_normal);
    if stage.debug_next != 0u && shell.blend == 0.0 {
        textureStore(result, pixel, vec4<f32>(0.0));
        return;
    }
    let lod = shell.base + stage.debug_next;
    let key = src_leaf_key(lod, address_normal, position);
    let p = SrcProbe(vec3<i32>(floor(src_probe_coords(position, stage.level, key))), key);
    textureStore(result, pixel, vec4<f32>(src_debug_probe(p), 1.0));
}
