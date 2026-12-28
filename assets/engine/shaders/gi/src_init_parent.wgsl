#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> src_counter: SrcCounter;
@group(1) @binding(4) var<storage, read_write> dst_counter: SrcCounterAtomic;

@group(1) @binding(5) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(6) var<storage, read_write> tickets: array<atomic<u32>>;

@group(1) @binding(7) var<storage, read> world_anchors: array<vec4<f32>>;
@group(1) @binding(8) var<uniform> capacity: SrcCapacityControl;

@group(1) @binding(9) var<storage,read_write> native_budget: array<atomic<u32>>;
#include "gi/src_insert_parent.wgsl"

// Anchor the sampling lattice to the unjittered projected world cell. Planar
// descendants share physical phases across LOD 0..2 and LOD 3..5. Other leaves
// keep their own phase. Integer pans cancel without an issue-order-dependent rank.
fn src_lattice_origin(p: SrcProbe) -> u32 {
    let lod = src_parent_lod(p.lod);
    let phase_level = src_plane_phase_level(p.lod);
    let phase_grid = src_phase_grid(p.grid, phase_level);
    var center = (vec3<f32>(phase_grid) + 0.5) * src_spacing(phase_level, lod);
    let axis = (p.lod >> 4u) & 3u;
    if axis != 0u {
        center[axis - 1u] = f32(bitcast<i32>(p.lod) >> 7u) * SRC_BASE_SPACING;
    }
    let view = u32(frame_info.view_index);
    let local = view_buffer[view].view_matrix * vec4<f32>(center, 1.0);
    let projection = projection_without_jitter(view_buffer[view].projection_matrix, view_buffer[view].projection_jitter.xy);
    let clip = projection * local;
    let ndc = clip.xy / max(clip.w, 1e-5);
    let uv = ndc * vec2<f32>(0.5, -0.5) + 0.5;
    let anchor = vec2<i32>(floor(uv * frame_info.resolution.xy));
    return src_probe_key_hash(phase_grid, (p.lod & ~15u) | (lod + phase_level)).x - src_lattice_index(anchor);
}

@compute @workgroup_size(64, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let level = stage.level;
    let count = min(src_counter.probe_count, src_max_probes(level));
    if gid.x >= count {
        return;
    }
    let index = src_probe_offset(level) + gid.x;
    let p = probes[index];
    let slot = ranges.slot[index];
    let count_rays = atomicLoad(&ranges.cursor[slot]);
    let min_rays = 4u << (2u * level);
    let plane = (p.lod >> 4u) & 3u;
    // A world-owned child will allocate its parents only after it observes
    // actual transmission. Native rays still need their containing chain
    // before screen-space deposition; preserve coarse-shell overlap rays.
    var native = count_rays > 0u;
    if level == 0u && plane != 0u && world_anchors[index].w > 0.0 {
        native = atomicLoad(&tickets[SRC_HASH_SIZE_0 + slot]) > 0u;
    }
    let native_child = native || capacity.mode >= 2u;
    let sufficient_support = p.lod <= SRC_MAX_LOD || count_rays >= min_rays || (plane != 0u && capacity.mode < 2u);
    if native_child && sufficient_support {
        var parent = INVALID_IDX;
        if capacity.mode >= 2u {
            let r = src_reserve_parent(level + 1u,p.grid >> vec3<u32>(1u),p.lod);
            parent = r.slot;
            if parent == INVALID_IDX {atomicAdd(&dst_counter._pad2,1u);}
        } else {
            parent = src_insert_parent(level + 1u,p.grid >> vec3<u32>(1u),p.lod);
        }
        if parent != INVALID_IDX { atomicAdd(&ranges.cursor[parent], count_rays); }
    }
    if level == 0u {
        atomicStore(&ranges.cursor[slot], src_lattice_origin(p));
        let use_ticket = ((p.lod >> 4u) & 3u) == 0u || src_parent_lod(p.lod) >= SRC_DISTANT_TICKET_LOD;
        if use_ticket {
            atomicStore(&tickets[slot], src_probe_key_hash(p.grid, p.lod).x);
        }
    }
}

// Count one candidate per reserved parent, after child observations have
// accumulated. Native upper levels may saturate even when C0 is sparse,
// especially on scenes with many signed plane keys. Preserve C0 resolution
// and prioritize actual angular evidence instead of coarsening the whole view.
fn src_native_parent_slot(grid: vec3<i32>, key: u32, level: u32) -> u32 {
    let kh = src_probe_key_hash(grid,key);
    for (var i = 0u; i < SRC_HASH_PROBES; i++) {
        let slot = src_hash_offset(level) + ((kh.x + i) & (src_hash_size(level) - 1u));
        let tag = atomicLoad(&hashmaps[slot].tag);
        if tag == 0u {break;}
        if tag == kh.y {return slot;}
    }
    return INVALID_IDX;
}
fn src_native_priority(grid: vec3<i32>, key: u32, count: u32) -> u32 {
    let support = min(15u,firstLeadingBit(max(1u,count)));
    return 63u - support * 4u - (src_parent_halo_bucket(grid,key) & 3u);
}
fn src_native_admit(id: vec3<u32>, publish: bool) {
    if capacity.mode < 2u || id.x >= min(src_counter.probe_count,src_max_probes(stage.level)) {return;}
    let p = probes[src_probe_offset(stage.level) + id.x];
    let grid = p.grid >> vec3<u32>(1u);
    let level = stage.level + 1u;
    let slot = src_native_parent_slot(grid,p.lod,level);
    if slot == INVALID_IDX {return;}
    let count = atomicLoad(&ranges.cursor[slot]);
    let bucket = src_native_priority(grid,p.lod,count);
    let accepted = publish && bucket < atomicLoad(&native_budget[64]);
    for (var retry = 0u; retry < 4u; retry++) {
        let before = select(0u,INVALID_IDX,publish);
        let after = select(INVALID_IDX,select(0u,INVALID_IDX - 1u,accepted),publish);
        let r = atomicCompareExchangeWeak(&hashmaps[slot].probe_index,before,after);
        if r.exchanged {
            if !publish {atomicAdd(&native_budget[bucket],1u);} else if accepted {let valid = src_publish_parent(level,slot,grid,p.lod);} else {atomicAdd(&dst_counter._pad3,1u);}
            break;
        }
        if r.old_value != before {break;}
    }
}
@compute @workgroup_size(64)fn cs_count(@builtin(global_invocation_id) id: vec3<u32>) {src_native_admit(id,false);}
@compute @workgroup_size(64)fn cs_publish(@builtin(global_invocation_id) id: vec3<u32>) {src_native_admit(id,true);}
