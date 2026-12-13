#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(2) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> counter: SrcCounter;
@group(1) @binding(4) var<storage, read> cascade_upper: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> cascade_curr: array<vec4<u32>>;

var<workgroup> shared_neighbor: array<u32, 8>;
var<workgroup> shared_weight: array<f32, 8>;
var<workgroup> shared_chunk: array<vec4<f32>, 64>;

fn src_lookup_upper(level: u32, grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let offset = src_hash_offset(level);
    let mask = src_hash_size(level) - 1u;
    let probe_base = src_probe_offset(level);
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let entry = hashmaps[offset + ((kh.x + probe) & mask)];
        if entry.tag == 0u {
            return INVALID_IDX;
        }
        if entry.tag == kh.y && entry.probe_index != 0u {
            let local_idx = entry.probe_index - 1u;
            let p = probe_base + local_idx;
            if all(probes[p].grid == grid) && probes[p].lod == lod {
                return local_idx;
            }
        }
    }
    return INVALID_IDX;
}

@compute @workgroup_size(64, 1, 1)
fn cs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let level = stage.level;
    let probe_idx = wg_id.x;
    if probe_idx >= min(counter.probe_count, src_max_probes(level)) {
        return;
    }

    let dirs = stage.dirs;
    let upper_stride = dirs << 2u;
    if level < 3u && lane < 8u {
        let p = probes[src_probe_offset(level) + probe_idx];
        let u = vec3<f32>(p.grid) * 0.5 - 0.25;
        let base = vec3<i32>(floor(u));
        let f = u - vec3<f32>(base);
        let corner = base + vec3<i32>(i32(lane & 1u), i32((lane >> 1u) & 1u), i32(lane >> 2u));
        let wx = select(1.0 - f.x, f.x, (lane & 1u) != 0u);
        let wy = select(1.0 - f.y, f.y, (lane & 2u) != 0u);
        let wz = select(1.0 - f.z, f.z, (lane & 4u) != 0u);
        shared_neighbor[lane] = src_lookup_upper(level + 1u, corner, p.lod);
        shared_weight[lane] = wx * wy * wz;
    }
    workgroupBarrier();

    let probe_base = probe_idx * dirs;
    for (var base_d = 0u; base_d < dirs; base_d = base_d + 64u) {
        let d = base_d + lane;
        let raw = cascade_curr[probe_base + d];
        let count = raw.w & 0xffffu;
        var val = vec4<f32>(0.0);
        if count > 0u {
            let inv_count = 1.0 / f32(count);
            let j_rad = vec3<f32>(f32(raw.x), f32(raw.y), f32(raw.z)) * (inv_count * SRC_RADIANCE_INV_SCALE);
            let beta = f32(raw.w >> 16u) * inv_count;
            var merged = j_rad;
            var resolved = true;
            if level < 3u && beta > 0.0 {
                var upper_rad = vec3<f32>(0.0);
                var upper_w = 0.0;
                for (var k = 0u; k < 8u; k++) {
                    let nidx = shared_neighbor[k];
                    if nidx != INVALID_IDX {
                        let entry = cascade_upper[nidx * upper_stride + d];
                        if entry.w > 0.0 {
                            let w = shared_weight[k];
                            upper_rad = upper_rad + entry.rgb * w;
                            upper_w = upper_w + w;
                        }
                    }
                }
                if upper_w > 0.0 {
                    merged = merged + beta * (upper_rad / upper_w);
                } else if beta > 0.5 {
                    resolved = false;
                }
            }
            if resolved {
                val = vec4<f32>(merged, 1.0);
            }
        }

        shared_chunk[lane] = val;
        workgroupBarrier();

        if lane < 16u {
            var sum = vec3<f32>(0.0);
            var valid_count = 0.0;
            let cbase = lane * 4u;
            for (var s = 0u; s < 4u; s++) {
                let sub = shared_chunk[cbase + s];
                if sub.w > 0.0 {
                    sum = sum + sub.rgb;
                    valid_count = valid_count + 1.0;
                }
            }
            var avg = vec4<f32>(0.0);
            if valid_count > 0.0 {
                avg = vec4<f32>(sum / valid_count, 1.0);
            }
            cascade_curr[probe_base + (base_d >> 2u) + lane] = bitcast<vec4<u32>>(avg);
        }
        workgroupBarrier();
    }
}
