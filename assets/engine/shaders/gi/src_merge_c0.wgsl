#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> counter_0: SrcCounter;
@group(1) @binding(3) var<storage, read> cascade_1: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> cascade_0: array<vec4<u32>>;
@group(1) @binding(5) var irradiance_atlas: texture_storage_2d<rgba16float, write>;

var<workgroup> shared_neighbor: array<u32, 8>;
var<workgroup> shared_weight: array<f32, 8>;
var<workgroup> shared_i0: array<vec4<f32>, 16>;
var<workgroup> shared_dirs: array<vec4<f32>, 16>;
var<workgroup> shared_counts: array<f32, 16>;
var<workgroup> shared_oct: array<vec4<f32>, 36>;
var<workgroup> shared_hemisphere: vec4<f32>;

fn src_lookup_c1(grid: vec3<i32>, lod: u32) -> u32 {
    let kh = src_probe_key_hash(grid, lod);
    let mask = SRC_HASH_SIZE_1 - 1u;
    for (var probe = 0u; probe < SRC_HASH_PROBES; probe++) {
        let entry = hashmaps[SRC_HASH_OFFSET_1 + ((kh.x + probe) & mask)];
        if entry.tag == 0u {
            return INVALID_IDX;
        }
        if entry.tag == kh.y && entry.probe_index != 0u {
            let local_idx = entry.probe_index - 1u;
            let p = SRC_PROBE_OFFSET_1 + local_idx;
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
    let probe_idx = wg_id.x;
    if probe_idx >= min(counter_0.probe_count, SRC_MAX_PROBES_0) {
        return;
    }

    if lane < 8u {
        let p = probes[SRC_PROBE_OFFSET_0 + probe_idx];
        let u = vec3<f32>(p.grid) * 0.5 - 0.25;
        let base = vec3<i32>(floor(u));
        let f = u - vec3<f32>(base);
        let corner = base + vec3<i32>(i32(lane & 1u), i32((lane >> 1u) & 1u), i32(lane >> 2u));
        let wx = select(1.0 - f.x, f.x, (lane & 1u) != 0u);
        let wy = select(1.0 - f.y, f.y, (lane & 2u) != 0u);
        let wz = select(1.0 - f.z, f.z, (lane & 4u) != 0u);
        shared_neighbor[lane] = src_lookup_c1(corner, p.lod);
        shared_weight[lane] = wx * wy * wz;
    }
    if lane < 16u {
        let oct_uv = src_c0_oct_uv(lane);
        shared_dirs[lane] = vec4<f32>(decode_octahedral(oct_uv), src_oct_solid_angle(oct_uv));
    }
    workgroupBarrier();

    var upper_rad = vec3<f32>(0.0);
    var upper_w = 0.0;
    var count = 0u;
    if lane < 16u {
        let raw = cascade_0[probe_idx * 16u + lane];
        count = raw.w & 0xffffu;
        let inv_count = select(0.0, 1.0 / f32(count), count > 0u);
        let beta = select(1.0, f32(raw.w >> 16u) * inv_count, count > 0u);
        if beta > 0.0 {
            for (var k = 0u; k < 8u; k++) {
                let nidx = shared_neighbor[k];
                if nidx != INVALID_IDX {
                    let entry = cascade_1[nidx * 64u + lane];
                    if entry.w > 0.0 {
                        let w = shared_weight[k];
                        upper_rad = upper_rad + entry.rgb * w;
                        upper_w = upper_w + w;
                    }
                }
            }
        }
        var val = vec4<f32>(0.0);
        if count > 0u {
            let j_rad = vec3<f32>(f32(raw.x), f32(raw.y), f32(raw.z)) * (inv_count * SRC_RADIANCE_INV_SCALE);
            var merged = j_rad;
            var resolved = true;
            if beta > 0.0 {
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
        shared_i0[lane] = val;
        shared_counts[lane] = f32(count);
    }
    workgroupBarrier();

    if lane == 0u {
        var avg_dir = vec3<f32>(0.0);
        var total_rays = 0.0;
        for (var d = 0u; d < 16u; d++) {
            if shared_i0[d].w > 0.0 {
                let c = max(shared_counts[d], 1.0);
                avg_dir = avg_dir + shared_dirs[d].xyz * c;
                total_rays = total_rays + c;
            }
        }
        shared_hemisphere = vec4<f32>(safe_normalize(avg_dir), total_rays);
    }
    workgroupBarrier();

    if lane < 16u && count == 0u && shared_hemisphere.w > 0.0 && upper_w > 0.0 {
        if dot(shared_dirs[lane].xyz, shared_hemisphere.xyz) > 0.0 {
            shared_i0[lane] = vec4<f32>(upper_rad / upper_w, 1.0);
        }
    }
    workgroupBarrier();

    let confidence = smoothstep(0.0, 24.0, shared_hemisphere.w);
    if lane < 36u {
        let ix = lane % 6u;
        let iy = lane / 6u;
        let oct_uv = (vec2<f32>(f32(ix), f32(iy)) + 0.5) / 6.0;
        let n_oct = decode_octahedral(oct_uv);
        var sum = vec3<f32>(0.0);
        var w_sum = 0.0;
        for (var d = 0u; d < 16u; d++) {
            let s = shared_i0[d];
            if s.w > 0.0 {
                let d_info = shared_dirs[d];
                let ndotl = max(dot(n_oct, d_info.xyz), 0.0) * d_info.w;
                sum = sum + s.rgb * ndotl;
                w_sum = w_sum + ndotl;
            }
        }
        var irr = vec4<f32>(0.0);
        if w_sum > 1e-4 && confidence > 0.0 {
            irr = vec4<f32>(min(sum / w_sum, vec3<f32>(65504.0)) * confidence, confidence);
        }
        shared_oct[lane] = irr;
    }
    workgroupBarrier();

    let tx = lane & 7u;
    let ty = lane >> 3u;
    let bx = tx == 0u || tx == 7u;
    let by = ty == 0u || ty == 7u;
    var sx = clamp(i32(tx) - 1, 0, 5);
    var sy = clamp(i32(ty) - 1, 0, 5);
    if bx && by {
        sx = select(0, 5, tx == 0u);
        sy = select(0, 5, ty == 0u);
    } else if bx {
        sx = select(5, 0, tx == 0u);
        sy = 5 - sy;
    } else if by {
        sy = select(5, 0, ty == 0u);
        sx = 5 - sx;
    }

    let tile_x = probe_idx % SRC_ATLAS_COLS;
    let tile_y = probe_idx / SRC_ATLAS_COLS;
    textureStore(
        irradiance_atlas,
        vec2<u32>(tile_x * 8u + tx, tile_y * 8u + ty),
        shared_oct[u32(sy) * 6u + u32(sx)]
    );
}
