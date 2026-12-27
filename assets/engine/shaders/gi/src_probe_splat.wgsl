#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> counter: SrcCounter;
@group(1) @binding(3) var<storage, read> slots: array<vec4<u32>>;
@group(1) @binding(4) var depth_texture: texture_2d<f32>;
@group(1) @binding(5) var<storage, read_write> debug_depth: array<atomic<u32>>;

fn pack_marker(rgb: vec3<f32>) -> u32 {
    let c = vec3<u32>(round(rgb * vec3<f32>(31,63,31)));
    return (c.r << 11u) | (c.g << 5u) | c.b;
}

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= min(counter.probe_count, src_max_probes(stage.level)) { return; }
    let p = probes[src_probe_offset(stage.level) + i];
    let lod = src_parent_lod(p.lod);
    if stage.debug_metric != 0u && stage.debug_metric != lod + 1u { return; }
    var position = (vec3<f32>(p.grid) + 0.5) * src_spacing(stage.level, lod);
    let axis = (p.lod >> 4u) & 3u;
    if axis != 0u {
        position[axis - 1u] = f32(bitcast<i32>(p.lod) >> 7u) * SRC_BASE_SPACING;
    }
    let view = view_buffer[u32(frame_info.view_index)];
    let clip = view.projection_matrix * (view.view_matrix * vec4<f32>(position, 1.0));
    if clip.w <= 0.0 || any(abs(clip.xy) > vec2<f32>(clip.w)) { return; }
    let res = textureDimensions(depth_texture);
    let center = vec2<i32>((clip.xy / clip.w * vec2<f32>(0.5,-0.5) + 0.5) * vec2<f32>(res));
    var total = vec3<f32>(0.0);
    var samples = 0u;
    for (var d = 0u; d < stage.dirs; d++) {
        let raw = slots[i * stage.dirs + d];
        total   += vec3<f32>(raw.rgb);
        samples   += raw.w & 0xffffu;
    }
    let mean = total * (SRC_RADIANCE_INV_SCALE / f32(max(samples,1u)));
    let fill = pack_marker(mean / (mean + 0.25));
    let heat = min(log2(1.0 + f32(samples)) / 12.0, 1.0);
    let rim = select(0xf81fu, pack_marker(mix(vec3<f32>(0,0.8,1), vec3<f32>(1,0.7,0), heat)), samples > 0u);
    // Match the shared probe resolve: nearest marker wins, RGB565 in low bits.
    let z = u32(clamp(log2(1.0 + clip.w) * 4096.0,0.0,65534.0)) << 16u;
    let radius = 3 + i32(stage.level);
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let pixel = center + vec2<i32>(x,y);
            let r2 = x * x + y * y;
            if r2 > radius * radius || any(pixel < vec2<i32>(0)) || any(pixel >= vec2<i32>(res)) { continue; }
            let color = select(fill,rim,r2 >= (radius - 1) * (radius - 1));
            atomicMin(&debug_depth[u32(pixel.y) * res.x + u32(pixel.x)],z | color);
        }
    }
}
