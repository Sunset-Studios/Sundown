#include "common.wgsl"
#include "acceleration_common.wgsl"

@group(1) @binding(0) var<uniform> info: BVHInfo;
@group(1) @binding(1) var<storage, read> parents: array<u32>;
@group(1) @binding(2) var<storage, read_write> identities: array<vec2<u32>>;
@group(1) @binding(3) var<storage, read_write> levels: array<atomic<u32>, 65>;
@group(1) @binding(4) var<storage, read_write> ordered_nodes: array<u32>;

@compute @workgroup_size(128)
fn classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = info.prim_count + gid.x;
    if info.leaf_count < 2u || index >= info.bvh2_count {
        return;
    }
    var depth = 0u;
    var node = index;
    let root = info.bvh2_count - 1u;
    while node != root && depth < 32u {
        let parent = parents[node];
        if parent <= node || parent > root {
            break;
        }
        node = parent;
        depth++;
    }
    if node != root || depth >= 32u {
        atomicStore(&levels[64], 1u);
        return;
    }
    let ordinal = atomicAdd(&levels[depth], 1u);
    identities[index] = vec2<u32>(depth, ordinal);
}

@compute @workgroup_size(1)
fn scan(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    var offset = 0u;
    for (var i = 0u; i < 32u; i++) {
        atomicStore(&levels[i + 32u], offset);
        offset   += atomicLoad(&levels[i]);
    }
    if info.leaf_count > 0u && offset != info.leaf_count - 1u {
        atomicStore(&levels[64], 1u);
    }
}

@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = info.prim_count + gid.x;
    if info.leaf_count < 2u || index >= info.bvh2_count || atomicLoad(&levels[64]) != 0u {
        return;
    }
    let classification = identities[index];
    ordered_nodes[atomicLoad(&levels[classification.x + 32u]) + classification.y] = index;
}
