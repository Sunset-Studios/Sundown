#include "common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<uniform> stage: SrcStageParams;
@group(1) @binding(1) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(2) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(3) var<storage, read> counter: SrcCounter;
@group(1) @binding(4) var<storage, read> cascade_upper: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> cascade_curr: array<vec4<u32>>;

// Only the open-ended interval needs a wide gather to distribute sparse distant emitter hits.
const SRC_DISTANT_TAPS = 27u;
var<workgroup> shared_neighbor: array<u32, SRC_DISTANT_TAPS>;
var<workgroup> shared_weight: array<f32, SRC_DISTANT_TAPS>;
var<workgroup> shared_far_neighbor: array<u32, 6>;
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

// Approximate solid angle of a texel in the far octahedral grid at its center.
fn src_far_solid_angle(d: u32) -> f32 {
    var ix = 0u;
    var iy = 0u;
    for (var b = 0u; b < 5u; b++) {
        ix |= ((d >> (2u * b)) & 1u) << b;
        iy |= ((d >> (2u * b + 1u)) & 1u) << b;
    }
    return src_oct_solid_angle((vec2<f32>(f32(ix), f32(iy)) + 0.5) / 32.0);
}

fn src_far_complete(d: u32) -> vec4<f32> {
    var total = vec3<f32>(0.0);
    var n = 0u;
    for (var k = 0u; k < 6u; k++) {
        let probe = shared_far_neighbor[k];
        if probe == INVALID_IDX { continue; }
        let raw = bitcast<vec4<u32>>(cascade_upper[probe * 1024u + d]);
        let count = raw.w & 0xffffu;
        if count > 0u {
            total += vec3<f32>(raw.rgb) * (SRC_RADIANCE_INV_SCALE / f32(count));
            n++;
        }
    }
    if n < 1u { return vec4<f32>(0.0); }
    return vec4<f32>(total / f32(n),1.0);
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
    let upper_stride = select(dirs << 2u, dirs, level == 2u);
    if level == 3u && lane < 6u {
        let p = probes[SRC_PROBE_OFFSET_3 + probe_idx];
        let s = select(-1, 1, (lane & 1u) == 1u);
        let axis = lane >> 1u;
        let offset = vec3<i32>(select(0,s,axis==0u),select(0,s,axis==1u),select(0,s,axis==2u));
        shared_far_neighbor[lane] = src_lookup_upper(3u,p.grid + offset,p.lod);
    }
    let taps = select(SRC_PARENT_TAPS, SRC_DISTANT_TAPS, level == 2u);
    if level < 3u && lane < taps {
        let p = probes[src_probe_offset(level) + probe_idx];
        var offset: vec3<i32>;
        if level == 2u {
            offset = vec3<i32>(i32(lane % 3u), i32(lane / 3u % 3u), i32(lane / 9u)) - vec3<i32>(1);
            let side = (p.grid & vec3<i32>(1)) * 2 - vec3<i32>(1);
            let weights = vec3<i32>(4) - 2 * abs(offset) + side * offset;
            shared_weight[lane] = f32(weights.x * weights.y * weights.z);
        } else {
            offset = src_parent_offset(p.grid, lane);
            shared_weight[lane] = src_parent_weight(offset);
        }
        let corner = (p.grid >> vec3<u32>(1u)) + offset;
        shared_neighbor[lane] = src_lookup_upper(level + 1u, corner, p.lod);
    }
    workgroupBarrier();

    let probe_base = probe_idx * dirs;
    for (var base_d = 0u; base_d < dirs; base_d = base_d + 64u) {
        let d = base_d + lane;
        var raw: vec4<u32>;
        if level == 3u {
            raw = bitcast<vec4<u32>>(cascade_upper[probe_base + d]);
        } else {
            raw = cascade_curr[probe_base + d];
        }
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
                for (var k = 0u; k < taps; k++) {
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
        storageBarrier();
        workgroupBarrier();

        if lane < 16u {
            var sum = vec3<f32>(0.0);
            var valid_count = 0.0;
            var angular_weight = 0.0;
            let cbase = lane * 4u;
            for (var s = 0u; s < 4u; s++) {
                var sub = shared_chunk[cbase + s];
                let sd = base_d + cbase + s;
                var w = 1.0;
                if level == 3u {
                    // An observed zero is valid, and is never refilled.
                    if sub.w == 0.0 {
                        sub = src_far_complete(sd);
                    }
                    w = src_far_solid_angle(sd);
                }
                if sub.w > 0.0 {
                    sum = sum + sub.rgb * w;
                    valid_count = valid_count + 1.0;
                    angular_weight += w;
                }
            }
            var avg = vec4<f32>(0.0);
            if valid_count > 0.0 {
                avg = vec4<f32>(sum / angular_weight, 1.0);
            }
            let out_base = select(probe_base, probe_idx * 256u, level == 3u);
            cascade_curr[out_base + (base_d >> 2u) + lane] = bitcast<vec4<u32>>(avg);
        }
        workgroupBarrier();
    }
}
