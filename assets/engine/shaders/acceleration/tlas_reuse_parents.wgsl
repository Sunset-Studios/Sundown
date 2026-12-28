#include "common.wgsl"
#include "acceleration_common.wgsl"

@group(1) @binding(0) var<storage, read> info: BVHInfo;
@group(1) @binding(1) var<storage, read> bounds: array<AABB>;
@group(1) @binding(2) var<storage, read_write> parents: array<u32>;
@group(1) @binding(3) var<storage, read_write> identities: array<vec2<u32>>;

fn record_leaf(leaf: u32, parent: u32) {
    let bound = bounds[leaf];
    parents[leaf] = parent;
    identities[leaf] = vec2<u32>(u32(bound.min.w), u32(-bound.max.w - 1.0));
}

@compute @workgroup_size(128)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if info.leaf_count == 1u && gid.x == 0u {
        record_leaf(info.bvh2_count - 1u, INVALID_IDX);
    }
    let index = info.prim_count + gid.x;
    if info.leaf_count < 2u || index >= info.bvh2_count {
        return;
    }
    let node = bounds[index];
    let left = u32(node.min.w);
    let right = u32(node.max.w);
    parents[left] = index;
    parents[right] = index;
    if left < info.prim_count {
        record_leaf(left, index);
    }
    if right < info.prim_count {
        record_leaf(right, index);
    }
    if index + 1u == info.bvh2_count {
        parents[index] = INVALID_IDX;
    }
}
