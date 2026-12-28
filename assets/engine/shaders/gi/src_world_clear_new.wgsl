#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> counter: SrcCounter;
@group(1) @binding(2) var<storage, read_write> cascade: array<vec4<u32>>;


@group(1) @binding(3) var<uniform> before: SrcCounter;
@compute @workgroup_size(64, 1, 1) fn cs(@builtin(workgroup_id) group_id:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let probe=group_id.x;
    if probe < min(before.probe_count,src_max_probes(stage.level)) || probe >= min(counter.probe_count,src_max_probes(stage.level)){return;}
    for(var d=lane;d<stage.dirs;d+=64u){cascade[probe*stage.dirs+d]=vec4<u32>(0u);}
}
