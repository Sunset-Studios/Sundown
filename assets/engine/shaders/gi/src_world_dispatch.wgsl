#include "common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_world_packet_common.wgsl"
@group(1) @binding(0) var<storage, read> counter: SrcCounter;
@group(1) @binding(1) var<uniform> stage: SrcStageParams;
@group(1) @binding(2) var<storage, read_write> args: array<u32>;
@group(1) @binding(3) var<uniform> capacity:SrcCapacityControl;
const WORLD_BATCH_SIZE=262144u;
@compute @workgroup_size(8)
fn cs(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x >= arrayLength(&args)/9u { return; }
    let total=select(min(counter.probe_count,src_max_probes(stage.level))*src_world_packet_rays(stage.level),0u,capacity.mode>=2u);
    let offset=id.x*WORLD_BATCH_SIZE;
    let count=min(WORLD_BATCH_SIZE,max(total,offset)-offset);
    let base=id.x*9u;
    args[base]=(count+127u)/128u;
    args[base+1u]=1u;args[base+2u]=1u;
    args[base+3u]=(count+63u)/64u;
    args[base+4u]=1u;args[base+5u]=1u;
    args[base+6u]=(count*2u+63u)/64u;
    args[base+7u]=1u;args[base+8u]=1u;
}
