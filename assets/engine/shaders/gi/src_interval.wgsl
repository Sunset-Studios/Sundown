// A sparse interval stream: 16-bit C0 index, 11-bit direction, two 2-bit
// terminal levels and an overlap flag. RGBE zero means absent, not black.
struct SrcObservation {
    path: u32,
    radiance: u32,
    guided: u32,
};

struct SrcHistory {
    keys: array<SrcProbe, SRC_MAX_PROBES_0>,
    observations: array<SrcObservation>,
};

#include "gi/src_lookup.wgsl"

fn src_quantize_radiance(rgb: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(SRC_MAX_RADIANCE)) * SRC_RADIANCE_SCALE);
}

// Each coarser Morton bin drops one pair of bits from the same C3 index.
// Only record transmittance when the next interval exists. On a sparse
// allocation miss the current bin owns the remainder of the ray instead.
fn src_deposit_lod(g0: vec3<i32>, direction_bin: u32, q_rgb: vec3<u32>, terminal: u32, key: u32, guided: vec3<u32>, replay: bool) -> u32 {
    let p0 = src_lookup_local(0u, g0, key);
    let lod = src_parent_lod(key);
    let g1 = g0 >> vec3<u32>(1u);
    var p1 = INVALID_IDX;
    if terminal > 0u {
        p1 = src_lookup_local(1u, g1, lod);
    }
    let has_radiance = any(q_rgb != vec3<u32>(0u));
    if !replay && p0 == INVALID_IDX { return INVALID_IDX; }
    if p0 != INVALID_IDX {
        let extra = SRC_GUIDED_OFFSET + p0;
        if atomicAdd(&cascade_0[extra].beta_count, 1u) >= SRC_MAX_SLOT_SAMPLES {
            atomicSub(&cascade_0[extra].beta_count, 1u);
        } else if any(guided != vec3<u32>(0u)) {
            atomicAdd(&cascade_0[extra].r, guided.x);
            atomicAdd(&cascade_0[extra].g, guided.y);
            atomicAdd(&cascade_0[extra].b, guided.z);
        }
        let s0 = p0 * 32u + (direction_bin >> 6u);
        let increment0 = select(1u, 0x00010001u, terminal > 0u && (replay || p1 != INVALID_IDX));
        let count0 = atomicAdd(&cascade_0[s0].beta_count, increment0) & 0xffffu;
        if count0 < SRC_MAX_SLOT_SAMPLES {
            if increment0 == 1u && has_radiance {
                atomicAdd(&cascade_0[s0].r, q_rgb.x);
                atomicAdd(&cascade_0[s0].g, q_rgb.y);
                atomicAdd(&cascade_0[s0].b, q_rgb.z);
            }
        } else {
            atomicSub(&cascade_0[s0].beta_count, increment0);
        }
    }
    if terminal == 0u || (!replay && p1 == INVALID_IDX) { return p0; }

    let g2 = g1 >> vec3<u32>(1u);
    var p2 = INVALID_IDX;
    if terminal > 1u {
        p2 = src_lookup_local(2u, g2, lod);
    }
    if p1 != INVALID_IDX {
        let s1 = p1 * 128u + (direction_bin >> 4u);
        let increment1 = select(1u, 0x00010001u, terminal > 1u && (replay || p2 != INVALID_IDX));
        let count1 = atomicAdd(&cascade_1[s1].beta_count, increment1) & 0xffffu;
        if count1 < SRC_MAX_SLOT_SAMPLES {
            if increment1 == 1u && has_radiance {
                atomicAdd(&cascade_1[s1].r, q_rgb.x);
                atomicAdd(&cascade_1[s1].g, q_rgb.y);
                atomicAdd(&cascade_1[s1].b, q_rgb.z);
            }
        } else {
            atomicSub(&cascade_1[s1].beta_count, increment1);
        }
    }
    if terminal == 1u || (!replay && p2 == INVALID_IDX) { return p0; }

    let g3 = g2 >> vec3<u32>(1u);
    var p3 = INVALID_IDX;
    if terminal > 2u {
        p3 = src_lookup_local(3u, g3, lod);
    }
    if p2 != INVALID_IDX {
        let s2 = p2 * 512u + (direction_bin >> 2u);
        let increment2 = select(1u, 0x00010001u, terminal > 2u && (replay || p3 != INVALID_IDX));
        let count2 = atomicAdd(&cascade_2[s2].beta_count, increment2) & 0xffffu;
        if count2 < SRC_MAX_SLOT_SAMPLES {
            if increment2 == 1u && has_radiance {
                atomicAdd(&cascade_2[s2].r, q_rgb.x);
                atomicAdd(&cascade_2[s2].g, q_rgb.y);
                atomicAdd(&cascade_2[s2].b, q_rgb.z);
            }
        } else {
            atomicSub(&cascade_2[s2].beta_count, increment2);
        }
    }
    if terminal == 2u || p3 == INVALID_IDX { return p0; }

    let s3 = p3 * 2048u + direction_bin;
    let count3 = atomicAdd(&cascade_3[s3].beta_count, 1u) & 0xffffu;
    if count3 >= SRC_MAX_SLOT_SAMPLES {
        atomicSub(&cascade_3[s3].beta_count, 1u);
    } else if has_radiance {
        atomicAdd(&cascade_3[s3].r, q_rgb.x);
        atomicAdd(&cascade_3[s3].g, q_rgb.y);
        atomicAdd(&cascade_3[s3].b, q_rgb.z);
    }
    return p0;
}

fn src_terminal(distance: f32, lod: u32) -> u32 {
    let t = src_interval_limit(lod);
    return u32(distance > t) + u32(distance > 4.0 * t) + u32(distance > 16.0 * t);
}
