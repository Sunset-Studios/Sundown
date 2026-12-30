#include "common.wgsl"
#include "lighting_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
@group(1) @binding(0) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(1) var<storage,read_write> reservoirs: array<u32>;
@group(1) @binding(2) var<storage,read_write> emitter_next: array<atomic<u32>>;

// Preserve non-tied legacy ranking. Complete the old 8-bit identity
// tie-break with the remaining hash bits and exact identity, never the
// compact emitter index. Admission and ranking are both order independent.
fn rtgi_rank_power(weight: f32) -> u32 {
    return u32(clamp(128.0 + 8.0 * log2(weight),1.0,255.0));
}
fn rtgi_rank_seed(id: vec4<u32>) -> u32 {
    let h = rtgi_emitter_triangle_hash(id);
    return ((h & 0xff0000u) << 8u) | ((h & 0xff000000u) >> 8u) | (h & 65535u);
}
fn rtgi_rank_before(power: u32, seed: u32, id: vec4<u32>, other: EmissiveLight) -> bool {
    let p = rtgi_rank_power(other.radiance_weight.w);
    if power != p {return power > p;}
    let h = rtgi_rank_seed(other.triangle);
    if seed != h {return seed > h;}
    return rtgi_far_identity_before(id,other.triangle);
}
const CELL_WORDS = 16u;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= RTGI_EMITTER_HOME_BUCKETS {return;}
    let records = arrayLength(&reservoirs) / RTGI_EMITTER_RECORD_WORDS;
    let base = (records - RTGI_EMITTER_RECORDS) * RTGI_EMITTER_RECORD_WORDS;
    let head = rtgi_emitter_heads(records) * RTGI_EMITTER_RECORD_WORDS + id.x;
    var next = reservoirs[head];
    if next == 0u {return;}
    // The home stores an emitter chain before this pass, and a cell chain
    // afterwards. One lane owns that home and every descriptor it creates.
    reservoirs[head] = 0u;
    let limit = min(RTGI_EMITTER_CELL_CAP,min(emitters.header.light_count,arrayLength(&emitters.lights)));
    for (var step = 0u; step < limit && next != 0u; step++) {
        let index = next - 1u;
        if index >= limit {break;}
        next = atomicLoad(&emitter_next[index]);
        let light = emitters.lights[index];
        let width = rtgi_emitter_width(light.normal_area.w);
        let cell = vec3<i32>(floor(light.position_radius.xyz / width));
        let key = rtgi_emitter_key(cell,width);
        let tag = rtgi_emitter_exact_tag(cell,width,key);
        var current = reservoirs[head];
        var start = 0u;
        var found = false;
        // Only cells sharing this home are visited. Distinct physical
        // cells can share a 32-bit hash without sharing ranked slots.
        for (var j = 0u; j < limit && current != 0u; j++) {
            let src = base + (current - 1u) * CELL_WORDS;
            if reservoirs[src + RTGI_EMITTER_TAG_WORD] == tag {
                var same = (tag & 0x80000000u) != 0u;
                if !same {
                    let first = emitters.lights[reservoirs[src] & 65535u];
                    same = rtgi_emitter_same_cell(first.position_radius.xyz,first.normal_area.w,cell,width);
                }
                if same {start = src;found = true;break;}
            }
            current = reservoirs[src + 15u];
        }
        if !found {
            // Every distinct cell is admitted, so the dense append counter
            // only chooses a scratch address. It never decides membership.
            // Compact active cells keep the proposal read working set small.
            let allocated = atomicAdd(&emitter_next[RTGI_EMITTER_CELL_CAP],1u);
            if allocated >= RTGI_EMITTER_CELL_CAP {return;}
            start = base + allocated * CELL_WORDS;
            for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {reservoirs[start + j] = 0u;}
            reservoirs[start + 12u] = tag;
            reservoirs[start + 13u] = 0u;reservoirs[start + 14u] = 0u;
            reservoirs[start + 15u] = reservoirs[head];
            reservoirs[head] = allocated + 1u;
        }
        reservoirs[start + 13u] = max(reservoirs[start + 13u],bitcast<u32>(max(light.position_radius.w,0.0)));
        reservoirs[start + 14u] |= rtgi_centroid_slices(light.position_radius.xyz,width);
        let power = rtgi_rank_power(light.radiance_weight.w);
        let seed = rtgi_rank_seed(light.triangle);
        let coarse_rank = (power << 8u) | (seed >> 24u);
        var insertion = RTGI_EMITTER_SLOTS;
        var duplicate = false;
        for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {
            let slot = reservoirs[start + j];
            if slot == 0u {insertion = j;break;}
            // Most comparisons are resolved entirely from the packed
            // legacy priority. Read the physical identity only for ties.
            let old_rank = slot >> 16u;
            if coarse_rank > old_rank {insertion = j;break;}
            if coarse_rank == old_rank {
                let old = emitters.lights[slot & 65535u];
                if all(light.triangle == old.triangle) {duplicate = true;break;}
                if rtgi_rank_before(power,seed,light.triangle,old) {insertion = j;break;}
            }
        }
        if duplicate || insertion >= RTGI_EMITTER_SLOTS {continue;}
        for (var j = RTGI_EMITTER_SLOTS - 1u; j > insertion; j--) {
            reservoirs[start + j] = reservoirs[start + j - 1u];
        }
        reservoirs[start + insertion] = (coarse_rank << 16u) | index;
    }
    // Convert rank words into conservative facing metadata after all
    // candidates have competed. Proposal traversal uses the exact same
    // retained indices and order, but can skip provably backfacing loads.
    var cell_link = reservoirs[head];
    while cell_link != 0u {
        let start = base + (cell_link - 1u) * CELL_WORDS;
        for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {
            let slot = reservoirs[start + j];
            if slot == 0u {break;}
            let index = slot & 65535u;
            let light = emitters.lights[index];
            reservoirs[start + j] = rtgi_emitter_slot_metadata(index,light.position_radius.xyz,light.normal_area.xyz,rtgi_emitter_width(light.normal_area.w));
        }
        cell_link = reservoirs[start + 15u];
    }
}
