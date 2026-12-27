#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> counter: SrcCounter;
@group(1) @binding(2) var<storage, read_write> cascade: array<vec4<u32>>;

// Each published dense probe owns all of its direction slots and C0's guided
// slot. The current hash map cannot reference any inactive capacity.
@compute @workgroup_size(64, 1, 1)
fn cs(
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let level = stage.level;
    let probe = select(group_id.x, group_id.x * 2u + group_id.y, level == 0u);
    if probe >= min(counter.probe_count, src_max_probes(level)) {
        return;
    }
    let first = probe * stage.dirs;
    for (var direction = lane; direction < stage.dirs; direction   += 64u) {
        cascade[first + direction] = vec4<u32>(0u);
    }
    if level == 0u && lane == 0u {
        cascade[SRC_GUIDED_OFFSET + probe] = vec4<u32>(0u);
    }
}
