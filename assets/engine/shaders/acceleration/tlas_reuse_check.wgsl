#include "common.wgsl"
#include "acceleration_common.wgsl"

@group(1) @binding(0) var<uniform> previous_info: BVHInfo;
@group(1) @binding(1) var<storage, read> aabb_bounds: array<AABB>;
@group(1) @binding(2) var<storage, read> leaf_parents: array<u32>;
@group(1) @binding(3) var<storage, read> leaf_identity: array<vec2<u32>>;
@group(1) @binding(4) var<storage, read> entity_flags: array<u32>;
@group(1) @binding(5) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(6) var<storage, read_write> reuse_state: array<atomic<u32>, 5>;

fn admitted_leaf(bound: AABB) -> bool {
    if !is_leaf(bound) {
        return false;
    }
    let row = u32(-bound.max.w - 1.0);
    if row >= arrayLength(&entity_index_lookup) {
        return false;
    }
    let resolved = entity_index_lookup[row];
    return resolved != INVALID_IDX && resolved < arrayLength(&entity_flags) && (entity_flags[resolved] & EF_IGNORE_TLAS) == 0u;
}

fn classify_change(row: u32) -> u32 {
    if atomicLoad(&reuse_state[0]) != 0u {
        return 0u;
    }
    if previous_info.prim_count != atomicLoad(&reuse_state[2]) {
        return 1u;
    }
    let current = aabb_bounds[row];
    let admitted = admitted_leaf(current);
    var previous_admitted = false;
    var inside = false;
    var displaced = false;
    if previous_info.leaf_count == 1u {
        previous_admitted = row + 1u == previous_info.bvh2_count;
        inside = previous_admitted;
    } else if previous_info.leaf_count > 1u {
        let parent_id = leaf_parents[row];
        if parent_id >= previous_info.prim_count && parent_id < previous_info.bvh2_count {
            let parent = aabb_bounds[parent_id];
            previous_admitted = u32(parent.min.w) == row || u32(parent.max.w) == row;
            inside = all(current.min.xyz >= parent.min.xyz) && all(current.max.xyz <= parent.max.xyz);
            let slack = max(max(parent.max.x - parent.min.x, parent.max.y - parent.min.y), parent.max.z - parent.min.z) * 0.125;
            displaced = any(current.min.xyz < parent.min.xyz - vec3<f32>(slack)) || any(current.max.xyz > parent.max.xyz + vec3<f32>(slack));
        }
    }
    if admitted != previous_admitted {
        return 1u;
    }
    if !admitted {
        return 0u;
    }
    let zero_bounds = all(current.min.xyz == vec3<f32>(0.0)) && all(current.max.xyz == vec3<f32>(0.0));
    let identity = vec2<u32>(u32(current.min.w), u32(-current.max.w - 1.0));
    if zero_bounds || displaced || any(identity != leaf_identity[row]) {
        return 1u;
    }
    let resolved = entity_index_lookup[identity.y];
    return select(0u, 2u, !inside || (entity_flags[resolved] & EF_MOVED) != 0u);
}

@compute @workgroup_size(256)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let change = classify_change(gid.x);
    let subgroup_change = subgroupOr(change);
    if subgroupElect() && subgroup_change != 0u {
        atomicOr(&reuse_state[1], subgroup_change);
    }
}
