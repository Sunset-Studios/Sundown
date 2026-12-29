#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
@group(1) @binding(0) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(1) var<uniform> counter_1: SrcCounter;
@group(1) @binding(2) var<uniform> counter_2: SrcCounter;
@group(1) @binding(3) var<uniform> counter_3: SrcCounter;
@group(1) @binding(4) var<storage,read> world_anchors: array<vec4<f32>>;
@group(1) @binding(5) var probe_metadata: texture_storage_2d<rgba32uint,write>;
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= SRC_FAR_PROBE_COLS || id.y >= SRC_FAR_PROBE_ROWS {return;}
    let index = id.y * SRC_FAR_PROBE_COLS + id.x;
    let level = src_far_upper_level(index);
    let slot = index - (src_probe_offset(level) - SRC_MAX_PROBES_0);
    let count = select(select(counter_1.probe_count,counter_2.probe_count,level == 2u),counter_3.probe_count,level == 3u);
    var result = vec4<u32>(0u,0u,0u,INVALID_IDX);
    if slot < min(count,src_max_probes(level)) {
        let p = probes[src_probe_offset(level) + slot];
        let planar = ((p.lod >> 4u) & 3u) != 0u;
        if planar && world_anchors[src_probe_offset(level) + slot].w <= 0.0 {result = vec4<u32>(bitcast<vec3<u32>>(p.grid),p.lod);}
    }
    textureStore(probe_metadata,vec2<i32>(id.xy),result);
}
