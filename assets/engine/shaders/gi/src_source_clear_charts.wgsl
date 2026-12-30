#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_source_chart_common.wgsl"
@group(1) @binding(0) var<uniform> counter: SrcCounter;
@group(1) @binding(1) var<storage,read_write> chart_words: array<u32>;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= min(counter.probe_count,SRC_MAX_PROBES_0) {return;}
    let base = src_chart_primary(id.x);
    for (var j = 0u; j < SRC_CHART_STRIDE; j++) {chart_words[base + j] = 0u;}
}
