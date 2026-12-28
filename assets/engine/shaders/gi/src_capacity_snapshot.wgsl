#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<uniform> capacity:SrcCapacityControl;
@group(1) @binding(1) var<storage,read> source_words:array<u32>;
@group(1) @binding(2) var<storage,read_write> snapshot_words:array<u32>;
@group(1) @binding(3) var<storage,read_write> dispatch_args:array<u32>;
@compute @workgroup_size(16) fn cs(@builtin(local_invocation_index) i:u32){
    if capacity.enabled!=0u && i<12u {snapshot_words[i]=source_words[i];}
    if i==0u {dispatch_args[0]=select(0u,source_words[4],capacity.enabled!=0u);dispatch_args[1]=1u;dispatch_args[2]=1u;}
}
