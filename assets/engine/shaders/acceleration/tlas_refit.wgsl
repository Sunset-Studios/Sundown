#include "common.wgsl"
#include "acceleration_common.wgsl"

@group(1) @binding(0) var<storage, read_write> bounds: array<AABB>;
@group(1) @binding(1) var<storage, read> ordered_nodes: array<u32>;
@group(1) @binding(2) var<storage, read> levels: array<u32, 65>;
@group(1) @binding(3) var<uniform> params: vec4<u32>;

@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let depth = params.x;
    if gid.x >= levels[depth] {
        return;
    }
    let index = ordered_nodes[levels[depth + 32u] + gid.x];
    let node = bounds[index];
    let left = bounds[u32(node.min.w)];
    let right = bounds[u32(node.max.w)];
    bounds[index] = AABB(
        vec4<f32>(min(left.min.xyz, right.min.xyz), node.min.w),
        vec4<f32>(max(left.max.xyz, right.max.xyz), node.max.w)
    );
}
