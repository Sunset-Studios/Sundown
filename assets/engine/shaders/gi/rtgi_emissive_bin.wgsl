#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "lighting_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

@group(1) @binding(0) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(1) var<storage, read_write> reservoirs: array<atomic<u32>>;
@group(1) @binding(2) var<storage,read> material_params: array<StandardMaterialParams>;
@group(1) @binding(3) var<storage,read> material_table_offset: array<u32>;
@group(1) @binding(4) var<storage,read> material_palette: array<u32>;
@group(1) @binding(5) var<storage,read> compact_transforms: array<RayInstanceTransform>;

// Keep the strongest triangles without slot collisions or frame-wide random
// changes in proposal support. Break power ties by persistent triangle identity.
@compute @workgroup_size(128, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if index >= min(65536u, min(emitters.header.light_count, arrayLength(&emitters.lights))) {
        return;
    }
    let light = emitters.lights[index];
    if light.normal_area.w >= 16.0 && light.radiance_weight.w >= 128.0 {
        let section = u32(vertex_section_index(vertex_buffer[light.triangle.y]));
        let material = material_params[material_palette[material_table_offset[light.triangle.x] + section]];
        if material.texture_flags1.x == 0.0 && material.texture_flags2.w == 0.0 {
            let list_base = rtgi_far_list_base(arrayLength(&reservoirs) / 8u) * 8u;
            let slot = atomicAdd(&reservoirs[list_base],1u);
            if slot < RTGI_FAR_LIST_CAP {
                atomicStore(&reservoirs[list_base + slot + 1u],index);
                let base = (rtgi_far_vertex_base(arrayLength(&reservoirs) / 8u) + slot * 2u) * 8u;
                let tr = compact_transforms[light.triangle.x];
                let v0 = bitcast<vec3<u32>>(transform_local_point_from_instance(tr,vertex_position(vertex_buffer[light.triangle.y])));
                let v1 = bitcast<vec3<u32>>(transform_local_point_from_instance(tr,vertex_position(vertex_buffer[light.triangle.z])));
                let v2 = bitcast<vec3<u32>>(transform_local_point_from_instance(tr,vertex_position(vertex_buffer[light.triangle.w])));
                for (var j = 0u; j < 3u; j++) {
                    atomicStore(&reservoirs[base + j],v0[j]);
                    atomicStore(&reservoirs[base + 4u + j],v1[j]);
                    atomicStore(&reservoirs[base + 8u + j],v2[j]);
                }
            }
        }
    }
    let membership = arrayLength(&reservoirs) - (RTGI_EMITTER_RECORDS + RTGI_EMITTER_GRIDS + RTGI_EMITTER_MEMBERSHIP_RECORDS) * RTGI_EMITTER_RECORD_WORDS;
    let h = rtgi_emitter_triangle_hash(light.triangle);
    let b0 = h & RTGI_EMITTER_MEMBERSHIP_MASK;
    let b1 = hash(h ^ 0x9e3779b9u) & RTGI_EMITTER_MEMBERSHIP_MASK;
    atomicOr(&reservoirs[membership + (b0 >> 5u)],1u << (b0 & 31u));
    atomicOr(&reservoirs[membership + (b1 >> 5u)],1u << (b1 & 31u));
    let width = rtgi_emitter_width(light.normal_area.w);
    let cell = vec3<i32>(floor(light.position_radius.xyz / width));
    let row_base = arrayLength(&reservoirs) - (RTGI_EMITTER_RECORDS + RTGI_EMITTER_GRIDS + RTGI_EMITTER_ROW_RECORDS + RTGI_EMITTER_MEMBERSHIP_RECORDS) * RTGI_EMITTER_RECORD_WORDS;
    atomicOr(&reservoirs[row_base + rtgi_emitter_row_index(cell,width)],1u << (bitcast<u32>(cell.x) & 31u));
    let grid = u32(width == RTGI_LARGE_EMITTER_CELL_SIZE);
    let bounds = arrayLength(&reservoirs) - (RTGI_EMITTER_RECORDS + RTGI_EMITTER_GRIDS - grid) * RTGI_EMITTER_RECORD_WORDS;
    let ordered = bitcast<vec3<u32>>(cell) ^ vec3<u32>(RTGI_CELL_SIGN);
    for (var axis = 0u; axis < 3u; axis++) {
        atomicMax(&reservoirs[bounds + axis], ~ordered[axis]);
        atomicMax(&reservoirs[bounds + 4u + axis], ordered[axis]);
    }
    let key = rtgi_emitter_key(cell, width);
    var start = INVALID_IDX;
    let base = arrayLength(&reservoirs) - RTGI_EMITTER_RECORDS * RTGI_EMITTER_RECORD_WORDS;
    for (var probe = 0u; probe < RTGI_EMITTER_HASH_PROBES; probe++) {
        let bucket = rtgi_emitter_bucket(key, probe);
        let candidate_start = base + bucket * RTGI_EMITTER_RECORD_WORDS;
        let tag = candidate_start + RTGI_EMITTER_TAG_WORD;
        var observed = 0u;
        // Never advance past an empty bucket after a spurious weak CAS.
        for (var retry = 0u; retry < 4u; retry++) {
            let claim = atomicCompareExchangeWeak(&reservoirs[tag], 0u, key);
            if claim.exchanged || claim.old_value == key {
                start = candidate_start;
                break;
            }
            observed = claim.old_value;
            if observed != 0u { break; }
        }
        if start != INVALID_IDX || observed == 0u { break; }
    }
    if start == INVALID_IDX { return; }
    // Bound every triangle, including ones later displaced from ranked slots.
    // Positive float bit order is monotone, so the atomic maximum is safe.
    atomicMax(&reservoirs[start + RTGI_EMITTER_TAG_WORD + 1u],bitcast<u32>(max(light.position_radius.w,0.0)));
    atomicOr(&reservoirs[start + RTGI_EMITTER_TAG_WORD + 2u],rtgi_centroid_slices(light.position_radius.xyz,width));
    let seed = hash(light.triangle.x ^ hash(light.triangle.y ^ hash(light.triangle.z ^ hash(light.triangle.w))));
    let power = clamp(128.0 + 8.0 * log2(light.radiance_weight.w), 1.0, 255.0);
    var candidate = (u32(power) << 24u) | (seed & 0xff0000u) | index;
    for (var slot = 0u; slot < RTGI_EMITTER_SLOTS; slot++) {
        let old = atomicMax(&reservoirs[start + slot], candidate);
        if old == 0u {
            break;
        }
        candidate = min(old, candidate);
    }
}
