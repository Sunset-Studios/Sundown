#include "common.wgsl"
#include "gi/gi_common.wgsl"
#include "gi/src_common.wgsl"

@group(1) @binding(0) var<storage, read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(1) var<storage, read> probes: array<SrcProbe>;
@group(1) @binding(2) var<storage, read> counter_0: SrcCounter;
@group(1) @binding(3) var<storage, read> cascade_0: array<vec4<u32>>;
@group(1) @binding(4) var irradiance_atlas: texture_storage_2d<rgba16float, write>;

var<workgroup> shared_neighbor: array<u32, SRC_PARENT_TAPS>;
var<workgroup> shared_weight: array<f32, SRC_PARENT_TAPS>;
var<workgroup> shared_i0: array<vec4<f32>, 32>;
var<workgroup> shared_dirs: array<vec3<f32>, 32>;
var<workgroup> shared_oct: array<vec4<f32>, 36>;
var<workgroup> shared_guided: vec3<f32>;

#include "gi/src_lookup.wgsl"

// Preserve the cosine integral through both bilinear and trilinear interpolation.
// With 32 equal-area bins the full hemisphere has weight pi / (4*pi/32) = 8.
fn src_atlas_integral(sum: vec3<f32>, weight: f32, guided: vec3<f32>) -> vec4<f32> {
    if weight <= 1e-4 { return vec4<f32>(0.0); }
    let integral = (sum + guided * weight) * 0.125;
    return vec4<f32>(min(integral, vec3<f32>(65504.0)), weight * 0.125);
}

// Octahedral seams reflect along the same edge; the four corners share the south pole.
fn src_oct_atlas_source(tx: u32, ty: u32) -> vec2<i32> {
    let bx = tx == 0u || tx == 7u;
    let by = ty == 0u || ty == 7u;
    let sx = clamp(i32(tx) - 1, 0, 5);
    let sy = clamp(i32(ty) - 1, 0, 5);
    if bx && by {
        return vec2<i32>(5 - sx, 5 - sy);
    }
    if bx {
        return vec2<i32>(sx, 5 - sy);
    }
    if by {
        return vec2<i32>(5 - sx, sy);
    }
    return vec2<i32>(sx, sy);
}

@compute @workgroup_size(64, 1, 1)
fn cs(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let probe_idx = wg_id.x * 2u + wg_id.y;
    if probe_idx >= min(counter_0.probe_count, SRC_MAX_PROBES_0) {
        return;
    }

    if lane < SRC_PARENT_TAPS {
        let p = probes[SRC_PROBE_OFFSET_0 + probe_idx];
        let offset = src_parent_offset(p.grid, lane);
        let plane = (p.lod >> 4u) & 3u;
        shared_neighbor[lane] = INVALID_IDX;
        shared_weight[lane] = src_parent_weight(offset) / 48.0;
        if plane != 0u && src_parent_lod(p.lod) < SRC_MAX_LOD {
            // The next camera shell has identical plane identity and twice
            // the spatial spacing, but the same base angular grid.
            shared_neighbor[lane] = src_lookup_local(0u,(p.grid >> vec3<u32>(1u)) + offset,p.lod + 1u);
        }
    }
    workgroupBarrier();

    if lane < 32u {
        shared_dirs[lane] = src_decode_sphere(src_c0_uv(lane));
        let raw = bitcast<vec4<f32>>(cascade_0[probe_idx * 32u + lane]);
        var upper = vec4<f32>(0.0);
        if raw.w < 1.0 {
            for (var k = 0u; k < SRC_PARENT_TAPS; k++) {
                let idx = shared_neighbor[k];
                if idx == INVALID_IDX {continue;}
                let t = bitcast<vec4<f32>>(cascade_0[idx * 32u + lane]);
                upper += t * shared_weight[k];
            }
        }
        // An entirely missing or partially opaque cone may borrow only the
        // missing mass; every measured fine direction stays intact.
        shared_i0[lane] = src_reconstruct_c0(raw, select(vec4<f32>(0.0), upper, upper.w > 1e-6));
    }
    if lane == 0u {
        let guided = cascade_0[SRC_GUIDED_OFFSET + probe_idx];
        let samples = clamp(guided.w, 1u, SRC_MAX_SLOT_SAMPLES);
        shared_guided = vec3<f32>(guided.rgb) * (SRC_RADIANCE_INV_SCALE / f32(samples));
    }
    workgroupBarrier();

    if lane < 36u {
        let ix = lane % 6u;
        let iy = lane / 6u;
        let oct_uv = (vec2<f32>(f32(ix), f32(iy)) + 0.5) / 6.0;
        let n_oct = decode_octahedral(oct_uv);
        var sum = vec3<f32>(0.0);
        var w_sum = 0.0;
        for (var d = 0u; d < 32u; d++) {
            let s = shared_i0[d];
            let d_info = shared_dirs[d];
            let ndotl = max(dot(n_oct, d_info), 0.0) * s.w;
            sum = sum + s.rgb * ndotl;
            w_sum = w_sum + ndotl;
        }
        shared_oct[lane] = src_atlas_integral(sum, w_sum, shared_guided);
    }
    workgroupBarrier();

    let tx = lane & 7u;
    let ty = lane >> 3u;
    let source_texel = src_oct_atlas_source(tx, ty);

    let tile_x = probe_idx % SRC_ATLAS_COLS;
    let tile_y = probe_idx / SRC_ATLAS_COLS;
    textureStore(
        irradiance_atlas,
        vec2<u32>(tile_x * 8u + tx, tile_y * 8u + ty),
        shared_oct[u32(source_texel.y) * 6u + u32(source_texel.x)]
    );
}
