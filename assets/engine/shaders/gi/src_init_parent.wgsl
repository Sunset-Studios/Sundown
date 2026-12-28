#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read_write> hashmaps: array<SrcHashEntryAtomic>;
@group(1) @binding(2) var<storage, read_write> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> src_counter: SrcCounter;
@group(1) @binding(4) var<storage, read_write> dst_counter: SrcCounterAtomic;

@group(1) @binding(5) var<storage, read_write> ranges: SrcRayRanges;
@group(1) @binding(6) var<storage, read_write> tickets: array<atomic<u32>>;

fn src_insert_parent(level: u32, grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let offset = src_hash_offset(level);
    let mask = src_hash_size(level) - 1u;
    let max_probes = src_max_probes(level);
    let probe_base = src_probe_offset(level);
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let slot = offset + ((kh.x + probe) & mask);
        // Lookup stops at the first empty slot; never skip one on a
        // spurious weak-CAS failure.
        var observed = 0u;
        for (var retry = 0u; retry < 4u; retry++) {
            let res = atomicCompareExchangeWeak(&hashmaps[slot].tag, 0u, kh.y);
            if res.exchanged {
                let idx = atomicAdd(&dst_counter.probe_count, 1u);
                if idx < max_probes {
                    probes[probe_base + idx] = SrcProbe(grid, lod);
                    ranges.slot[probe_base + idx] = slot;
                    atomicStore(&hashmaps[slot].probe_index, idx + 1u);
                    atomicMax(&dst_counter.thread_dispatch_x, (idx >> 6u) + 1u);
                    atomicMax(&dst_counter.probe_dispatch_x, idx + 1u);
                }
                return slot;
            }
            observed = res.old_value;
            if observed != 0u {
                break;
            }
        }
        if observed == kh.y { return slot; }
        if observed == 0u { break; }
    }
    return INVALID_IDX;
}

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
    if plane != 0u || p.lod <= SRC_MAX_LOD || count_rays >= min_rays {
        let parent = src_insert_parent(level + 1u, p.grid >> vec3<u32>(1u), p.lod);
        if parent != INVALID_IDX { atomicAdd(&ranges.cursor[parent], count_rays); }
        if plane != 0u {
            let x=plane%3u;
            let y=(plane+1u)%3u;
            let side=(p.grid & vec3<i32>(1))*2-vec3<i32>(1);
            for(var k=1u;k<4u;k++) {
                var offset=vec3<i32>(0);
                offset[x]=side[x]*i32(k&1u);
                offset[y]=side[y]*i32(k>>1u);
                let unused=src_insert_parent(level+1u,(p.grid >> vec3<u32>(1u))+offset,p.lod);
            }
        }
    }
    if level == 0u {
        atomicStore(&ranges.cursor[slot], src_lattice_origin(p));
        let use_ticket = ((p.lod >> 4u) & 3u) == 0u || src_parent_lod(p.lod) >= SRC_DISTANT_TICKET_LOD;
        if use_ticket {
            atomicStore(&tickets[slot], src_probe_key_hash(p.grid, p.lod).x);
        }
    }
}
