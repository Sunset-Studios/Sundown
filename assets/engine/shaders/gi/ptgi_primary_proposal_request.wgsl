#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/ptgi_light_tree_common.wgsl"
#include "gi/ptgi_primary_proposal_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> work: array<atomic<u32>>;
// Coalesce adjacent requests with the same exact world key before touching
// globally contended hash slots. Leaders publish one cluster representative.
var<workgroup> ptgi_request_keys: array<vec4<i32>, 64>;
var<workgroup> ptgi_request_valid: array<u32, 64>;
var<workgroup> ptgi_request_slots: array<u32, 64>;

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let index = id.x;
    var request_valid = false;
    var key = vec4<i32>(0);
    var receiver = vec4<u32>(0u);
    if index < batch.size {
        request_valid = atomicLoad(&work[index * 8u]) != RTGI_INACTIVE;
        if request_valid {
            let r = (batch.size + index) * 8u;
            receiver = vec4<u32>(atomicLoad(&work[r]), atomicLoad(&work[r+1u]), atomicLoad(&work[r+2u]), atomicLoad(&work[r+3u]));
            key = ptgi_proposal_key(receiver);
        }
    }
    ptgi_request_keys[lane] = key;
    ptgi_request_valid[lane] = u32(request_valid);
    ptgi_request_slots[lane] = 0u;
    workgroupBarrier();
    let first = lane & ~7u;
    var leader = lane;
    if request_valid {
        for (var j = first; j < lane; j++) {
            if ptgi_request_valid[j] != 0u && all(ptgi_request_keys[j] == key) { leader = j; break; }
        }
    }
    if request_valid && leader == lane {
        var count = 0u;
        var representative = index;
        for (var j = lane; j < first + 8u; j++) {
            if ptgi_request_valid[j] != 0u && all(ptgi_request_keys[j] == key) {
                count++;
                representative = index + j - lane;
            }
        }
        let home = ptgi_proposal_slot(receiver);
        let base = ptgi_proposal_base(arrayLength(&work) / 8u);
        for (var probe = 0u; probe < 8u; probe++) {
            let slot = (home + probe * (probe + 1u) / 2u) & (PTGI_PROPOSAL_SLOTS - 1u);
            var owner = atomicLoad(&work[base + slot]);
            if owner == 0u {
                for (var retry = 0u; retry < 4u; retry++) {
                    let claim = atomicCompareExchangeWeak(&work[base + slot], 0u, representative + 1u);
                    if claim.exchanged { owner = representative + 1u; break; }
                    owner = claim.old_value;
                    if owner != 0u { break; }
                }
            }
            if owner == 0u { continue; }
            let o = (batch.size + owner - 1u) * 8u;
            let owner_receiver = vec4<u32>(atomicLoad(&work[o]), atomicLoad(&work[o+1u]), atomicLoad(&work[o+2u]), atomicLoad(&work[o+3u]));
            if all(ptgi_proposal_key(owner_receiver) == key) {
                atomicMax(&work[base + slot], representative + 1u);
                atomicAdd(&work[base + PTGI_PROPOSAL_SLOTS + slot], count);
                ptgi_request_slots[lane] = slot + 1u;
                break;
            }
        }
    }
    workgroupBarrier();
    if request_valid { atomicStore(&work[(2u * batch.size + index) * 8u + 2u], ptgi_request_slots[leader]); }
}
