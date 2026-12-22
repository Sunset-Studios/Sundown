#include "common.wgsl"
#include "acceleration_common.wgsl"

// H-PLOC Step 2.5: Initialize leaf clusters.

// -----------------------------------------------------------------------------
// Data Structures
// -----------------------------------------------------------------------------
struct BVHData {
    leaf_count: atomic<u32>,
    bvh2_count: atomic<u32>,
    prim_count: u32,
    prim_base: u32,
    node_base: u32,
    is_blas: u32,
};

struct IndexPair {
    hi: u32,
    lo: u32,
};

//------------------------------------------------------------------------------
// Bindings & Uniforms
//------------------------------------------------------------------------------
@group(1) @binding(0) var<storage, read> bounds: array<AABB>;
@group(1) @binding(1) var<storage, read_write> cluster_idx: array<u32>;
@group(1) @binding(2) var<storage, read_write> counters: BVHData;
@group(1) @binding(3) var<storage, read> morton_codes: array<u32>;
@group(1) @binding(4) var<storage, read_write> parent_idx: array<u32>;
@group(1) @binding(5) var<storage, read_write> index_pairs: array<IndexPair>;
@group(1) @binding(6) var<storage, read> entity_flags: array<u32>;
@group(1) @binding(7) var<storage, read> entity_index_lookup: array<u32>;

fn is_tlas_build_leaf(bound: AABB) -> bool {
    if counters.is_blas != 0u {
        return is_leaf(bound);
    }

    if !is_leaf(bound) {
        return false;
    }

    let entity_row = u32(-bound.max.w - 1.0);
    if entity_row >= arrayLength(&entity_index_lookup) {
        return false;
    }

    let entity_resolved = entity_index_lookup[entity_row];
    if entity_resolved == INVALID_IDX || entity_resolved >= arrayLength(&entity_flags) {
        return false;
    }

    return (entity_flags[entity_resolved] & EF_IGNORE_TLAS) == 0u;
}

//------------------------------------------------------------------------------
// HPLOC Kernels 
//------------------------------------------------------------------------------

// Reduce both counters per subgroup. Sparse leaves require the highest valid
// slot plus one, not the number of leaves, as the first internal node index.
@compute @workgroup_size(HPLOC_WAVE_SIZE)
fn initialize_leaf_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let prim_idx = gid.x;
    var valid_leaf = false;
    if prim_idx < arrayLength(&parent_idx) && prim_idx < arrayLength(&index_pairs) && counters.prim_base + prim_idx < arrayLength(&bounds) {
        valid_leaf = is_tlas_build_leaf(bounds[counters.prim_base + prim_idx]);
        parent_idx[prim_idx] = INVALID_IDX;
        index_pairs[prim_idx] = IndexPair(INVALID_IDX, INVALID_IDX);
    }

    let count = subgroupAdd(select(0u, 1u, valid_leaf));
    let end_slot = subgroupMax(select(0u, prim_idx + 1u, valid_leaf));
    if subgroupElect() && count > 0u {
        atomicAdd(&counters.leaf_count, count);
        atomicMax(&counters.bvh2_count, end_slot);
    }
}
