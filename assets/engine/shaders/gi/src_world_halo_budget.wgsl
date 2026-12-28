#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<uniform> stage:SrcStageParams;
@group(1) @binding(1) var<storage,read> counter:SrcCounter;
@group(1) @binding(2) var<storage,read_write> budget:array<u32>;
@compute @workgroup_size(1) fn cs(){
    let cap=src_max_probes(stage.level+1u);
    var remaining=cap-min(counter._pad1,cap);
    var accepted=0u;
    for(var i=0u;i<16u;i++) {if budget[i]>remaining {break;}remaining-=budget[i];accepted=i+1u;}
    budget[16]=accepted;
}
