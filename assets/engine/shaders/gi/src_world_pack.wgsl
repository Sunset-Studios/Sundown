#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<uniform> counter: SrcCounter;
@group(1) @binding(1) var<uniform> stage: SrcStageParams;
@group(1) @binding(2) var<storage,read> anchors: array<vec4<f32>>;
@group(1) @binding(3) var<storage,read_write> packets: array<atomic<u32>>;
var<workgroup> count: atomic<u32>;
var<workgroup> base: u32;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let eligible = id.x < min(counter.probe_count,src_max_probes(stage.level)) && anchors[src_probe_offset(stage.level) + id.x].w > 0.0;
    var rank = 0u;
    if eligible {rank = atomicAdd(&count,1u);}
    workgroupBarrier();
    if lane == 0u {base = atomicAdd(&packets[0],atomicLoad(&count));}
    workgroupBarrier();
    if eligible {atomicStore(&packets[1u + base + rank],id.x);}
}
