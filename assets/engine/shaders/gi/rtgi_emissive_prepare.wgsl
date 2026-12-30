#define BVH_SMALL_GROUP
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#if PTGI_LIGHT_TREE
#include "gi/ptgi_light_tree_common.wgsl"
#endif

#if RTGI_WORLD_PACKET
const WORLD_PACKET = true;
#else
const WORLD_PACKET = false;
#endif
#if RTGI_CACHE_RAYS
const CACHE_RAYS = true;
#else
const CACHE_RAYS = false;
#endif
#if RTGI_WORLD_UPPER
const WORLD_UPPER = true;
#else
const WORLD_UPPER = false;
#endif
#if PTGI_PRIMARY
const PTGI_COSINE_PRIMARY = true;
#include "gi/ptgi_guiding.wgsl"
#else
const PTGI_COSINE_PRIMARY = false;
#endif
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<uniform> batch: RTGIBatch;
@group(1) @binding(2) var<storage, read_write> ray_work: array<RTGIRayWork>;
@group(1) @binding(3) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(4) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(5) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(6) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(7) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(8) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(9) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(10) var<storage, read> emitters: EmissiveLightsBuffer;
@group(1) @binding(11) var motion_texture: texture_2d<f32>;
@group(1) @binding(12) var prev_normal_texture: texture_2d<f32>;
@group(1) @binding(13) var history_texture: texture_2d<f32>;

struct EmitterChoice {
    index: u32,
    weight: f32,
    second_index: u32,
    second_weight: f32,
    hit_density: f32,
    hit_support: f32,
    hit_local: f32,
    total: f32,
    local_unoccluded: vec3<f32>,
};

#if RTGI_WORLD_SHARED_EMITTERS
// C0 packets contain 16 rays with identical receiver position and normal.
// Build the exact ordered distribution once per packet; overflow uses the
// original independent selector, never a truncated or approximate PDF.
const SHARED_EMITTER_CAP = 64u;
const SHARED_PACKET_RAYS = 16u;
struct SharedEmitterCandidate {
    index: u32,
    ordinal: u32,
    weight: f32,
    prefix: f32,
    support: f32,
    solid_angle: f32,
    local_fraction: f32,
};
var<workgroup> shared_candidates: array<SharedEmitterCandidate, 256>;
var<workgroup> shared_count: array<u32, 4>;
var<workgroup> shared_total: array<f32, 4>;
#endif

#if PTGI_PRIMARY_SHARED
#include "gi/ptgi_light_tree_common.wgsl"
#include "gi/ptgi_primary_proposal_common.wgsl"
fn ptgi_proposal_read(offset: u32) -> u32 {
    let word = ptgi_proposal_base(arrayLength(&ray_work)) + offset;
    let record = ray_work[word >> 3u];
    return select(record.a[word & 3u], record.b[word & 3u], (word & 4u) != 0u);
}
fn ptgi_proposal_write(offset: u32, value: u32) {
    let word = ptgi_proposal_base(arrayLength(&ray_work)) + offset;
    if ((word & 4u) == 0u) { ray_work[word >> 3u].a[word & 3u] = value; }
    else { ray_work[word >> 3u].b[word & 3u] = value; }
}
fn ptgi_packet_count_get(slot: u32) -> u32 { return ptgi_proposal_read(ptgi_proposal_header(slot)); }
fn ptgi_packet_count_set(slot: u32, value: u32) { ptgi_proposal_write(ptgi_proposal_header(slot), value); }
fn ptgi_packet_store(slot: u32, offset: u32, index: u32, prefix: f32) {
    let base = ptgi_proposal_cdf(slot, offset);
    ptgi_proposal_write(base, index);
    ptgi_proposal_write(base + 1u, bitcast<u32>(prefix));
}
#endif

struct EmitterTriangle {
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    solid_angle: f32,
};

// Compute the spherical excess from the three unit directions (Van Oosterom
// and Strackee); only nearby, non-degenerate triangles take this path.
fn rtgi_emitter_triangle(light: EmissiveLight, origin: vec3<f32>, angular: bool) -> EmitterTriangle {
    let transform = compact_transforms[light.triangle.x];
    let v0 = transform_local_point_from_instance(transform, vertex_position(vertex_buffer[light.triangle.y])) - origin;
    let v1 = transform_local_point_from_instance(transform, vertex_position(vertex_buffer[light.triangle.z])) - origin;
    let v2 = transform_local_point_from_instance(transform, vertex_position(vertex_buffer[light.triangle.w])) - origin;
    if !angular {return EmitterTriangle(v0,v1,v2,0.0);}
    let a = safe_normalize(v0);
    let b = safe_normalize(v1);
    let c = safe_normalize(v2);
    let area = 2.0 * atan2(abs(dot(a, cross(b, c))), 1.0 + dot(a, b) + dot(b, c) + dot(c, a));
    let ab = length(cross(a, b));
    let ac = length(cross(a, c));
    let sin_alpha = abs(dot(a, cross(b, c))) / max(ab * ac, 1e-12);
    let valid = area > 0.01 && area < 6.0 && ab > 0.001 && ac > 0.001 && sin_alpha > 0.0001;
    return EmitterTriangle(v0, v1, v2, select(0.0, area, valid));
}

// Arvo's spherical-triangle construction. Uniform subtriangle area fixes
// the first arc, then a uniform cosine selects the second arc.
struct SphericalEmitterSampler {
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    ca: f32,
    sa: f32,
    alpha: f32,
};

fn rtgi_prepare_spherical_sampler(tri: EmitterTriangle) -> SphericalEmitterSampler {
    let a = safe_normalize(tri.v0);
    let b = safe_normalize(tri.v1);
    let c = safe_normalize(tri.v2);
    let ab = safe_normalize(cross(a, b));
    let ac = safe_normalize(cross(a, c));
    let ca = clamp(dot(ab, ac), -1.0, 1.0);
    let sa = max(length(cross(ab, ac)), 1e-6);
    return SphericalEmitterSampler(a, b, c, ca, sa, atan2(sa, ca));
}

fn rtgi_spherical_bary(tri: EmitterTriangle, angular: SphericalEmitterSampler, uv: vec2<f32>) -> vec2<f32> {
    let a = angular.a;
    let b = angular.b;
    let c = angular.c;
    let ca = angular.ca;
    let sa = angular.sa;
    let phi = uv.x * tri.solid_angle - angular.alpha;
    let cos_phi = cos(phi);
    let sin_phi = sin(phi);
    let u = cos_phi - ca;
    let v = sin_phi + sa * dot(a, b);
    let q = clamp(((v * cos_phi - u * sin_phi) * ca - v) / ((v * sin_phi + u * cos_phi) * sa), -1.0, 1.0);
    let edge = q * a + sqrt(max(1.0 - q * q, 0.0)) * safe_normalize(c - dot(a, c) * a);
    let z = 1.0 - uv.y * (1.0 - dot(edge, b));
    let direction = z * b + sqrt(max(1.0 - z * z, 0.0)) * safe_normalize(edge - dot(edge, b) * b);
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let s1 = cross(direction, e2);
    let det = dot(s1, e1);
    let bary = clamp(vec2<f32>(dot(-tri.v0, s1), dot(direction, cross(-tri.v0, e1))) / det, vec2<f32>(0.0), vec2<f32>(1.0));
    return bary / max(1.0, bary.x + bary.y);
}

fn rtgi_near_emitter(light: EmissiveLight, origin: vec3<f32>) -> bool {
    let delta = light.position_radius.xyz - origin;
    return dot(delta, delta) < 16.0 * light.position_radius.w * light.position_radius.w;
}

// Integrate the cosine over the visible hemisphere portion of a spherical
// triangle. A planar triangle crosses the horizon at at most two edge points.
fn rtgi_projected_solid_angle(tri: EmitterTriangle, normal: vec3<f32>) -> f32 {
    let vertices = array<vec3<f32>, 3>(tri.v0, tri.v1, tri.v2);
    var clipped: array<vec3<f32>, 4>;
    var count = 0u;
    for (var i = 0u; i < 3u; i++) {
        let a = vertices[i];
        let b = vertices[(i + 1u) % 3u];
        let da = dot(normal, a);
        let db = dot(normal, b);
        if da > 0.0 {
            clipped[count] = safe_normalize(a);
            count               += 1u;
        }
        let crosses_horizon = (da > 0.0) != (db > 0.0);
        if crosses_horizon {
            clipped[count] = safe_normalize(mix(a, b, da / (da - db)));
            count               += 1u;
        }
    }
    if count < 3u { return 0.0; }
    var projected = 0.0;
    for (var i = 0u; i < count; i++) {
        let a = clipped[i];
        let b = clipped[(i + 1u) % count];
        let axis = cross(a, b);
        let sine = length(axis);
        if sine > 1e-7 {
            projected               += atan2(sine, dot(a, b)) * dot(axis, normal) / sine;
        }
    }
    return abs(projected) * 0.5;
}

// Transfer only high-frequency near-field emitter transport to the receiver.
// Fade in physical space so the split cannot follow camera LOD boundaries.
fn rtgi_local_fraction(tri: EmitterTriangle, light: EmissiveLight, projected: f32) -> f32 {
    if tri.solid_angle <= 0.0 { return 0.0; }
    let plane_distance = abs(dot(tri.v0, light.normal_area.xyz));
    let farthest = max(dot(tri.v0,tri.v0),max(dot(tri.v1,tri.v1),dot(tri.v2,tri.v2)));
    if farthest > params.max_ray_length * params.max_ray_length { return 0.0; }
    // High-frequency transport is defined by its apparent projected solid
    // angle, not the emitter's absolute triangle area. Thin fixture rims
    // can subtend large angles on an adjacent surface.
    return (1.0 - smoothstep(0.25,1.0,plane_distance)) * smoothstep(0.008,0.035,projected);
}

// Spend a second visibility ray on strong emitters and receivers without stable support.
fn rtgi_extra_sample(pixel: vec2<i32>, normal: vec3<f32>, importance: f32) -> bool {
    if importance > 0.5 {
        return true;
    }
    if importance <= 0.05 {
        return false;
    }
    let motion = textureLoad(motion_texture, pixel, 0).xy;
    let prev_uv = coord_to_uv(pixel, params.resolution) + motion * vec2<f32>(-0.5, 0.5);
    if any(prev_uv < vec2<f32>(0.0)) || any(prev_uv >= vec2<f32>(1.0)) {
        return true;
    }
    let prev = uv_to_coord(prev_uv, params.resolution);
    return textureLoad(history_texture, prev, 0).w < 0.15 || dot(normal, textureLoad(prev_normal_texture, prev, 0).xyz) < 0.94;
}

// Integrate the local visible fraction using fixed spherical quadrature.
// The pattern depends on the triangle, never on a screen pixel or frame.
fn rtgi_local_visibility(tri: EmitterTriangle, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    let sampler = rtgi_prepare_spherical_sampler(tri);
    var total = 0.0;
    var visible = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let uv = (vec2<f32>(f32(j & 3u),f32(j >> 2u)) + 0.5) * 0.25;
        let bary = rtgi_spherical_bary(tri,sampler,uv);
        let delta = tri.v0 + (tri.v1 - tri.v0) * bary.x + (tri.v2 - tri.v0) * bary.y;
        let distance = length(delta);
        if distance <= 1e-5 || distance > params.max_ray_length {continue;}
        let dir = delta / distance;
        let cosine = max(dot(normal,dir),0.0);
        if cosine <= 0.0 {continue;}
        total += cosine;
        var ray = rtgi_ray(position,dir,distance * 0.9999);
        if !trace_ray_any(&ray) {visible += cosine;}
    }
    return visible / max(total,1e-8);
}

fn rtgi_emitter_row(cell: vec3<i32>, width: f32) -> u32 {
    let base = arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - RTGI_EMITTER_GRIDS - RTGI_EMITTER_ROW_RECORDS - RTGI_EMITTER_MEMBERSHIP_RECORDS;
    let word = rtgi_emitter_row_index(cell,width);
    let rec = ray_work[base + (word >> 3u)];
    return select(rec.a[word & 3u],rec.b[word & 3u],(word & 4u) != 0u);
}

// PTGI has no merged far-source field. Extend the exact complementary
// emitter proposal and evaluate the hit density with that same support.
fn rtgi_proposal_radius(width: f32, cache: bool, light_count: u32) -> i32 {
    if PTGI_COSINE_PRIMARY {
        if width == RTGI_EMITTER_CELL_SIZE {
            return 3;
        }
#if PTGI_PRIMARY
        let bounds = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - 1u];
        if ptgi_broad_full_reach(bounds.b.w) {
            return ptgi_broad_reach_radius(params.max_ray_length, bitcast<f32>(bounds.a.w));
        }
#endif
        return select(2, 3, light_count <= 4096u);
    }
    return rtgi_emitter_search_radius(width, cache);
}
// Evaluate both proposals against this receiver's entire candidate distribution.
// Clip traversal to occupied bounds and retain stable RNG indices for both grids.
// The relative density of the primary hit must not depend on which triangle won.
fn rtgi_select_emitter_impl(position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>, exact_geometry: bool, evaluate_local: bool, local_only: bool, primary_only: bool, record_group: u32) -> EmitterChoice {
    var choice = EmitterChoice(INVALID_IDX, 0.0, INVALID_IDX, 0.0, 0.0, 0.0, 0.0, 0.0, vec3<f32>(0.0));
    let buckets = arrayLength(&ray_work) - RTGI_EMITTER_RECORDS;
    var maybe_hit = true;
#if PTGI_PRIMARY
    maybe_hit = rtgi_maybe_emissive(traced.a);
#endif
    for (var layer = 0u; layer < RTGI_EMITTER_GRIDS; layer++) {
        let bounds = ray_work[buckets - RTGI_EMITTER_GRIDS + layer];
        let lower = bitcast<vec3<i32>>((~bounds.a.xyz) ^ vec3<u32>(RTGI_CELL_SIGN));
        let upper = bitcast<vec3<i32>>(bounds.b.xyz ^ vec3<u32>(RTGI_CELL_SIGN));
        let width = select(RTGI_EMITTER_CELL_SIZE, RTGI_LARGE_EMITTER_CELL_SIZE, layer != 0u);
        var light_count = 0u;
#if PTGI_PRIMARY
        light_count = emitters.header.light_count;
#endif
        let search_radius = rtgi_proposal_radius(width, !exact_geometry, light_count);
        let support_width = width * f32(search_radius);
        var full_reach = false;
#if PTGI_PRIMARY
        full_reach = layer == 1u && ptgi_broad_full_reach(bounds.b.w);
#endif
        let grid = vec3<i32>(floor(position / width));
        let base = grid - search_radius;
        let first = max(base, lower);
        let last = min(grid + search_radius, upper);
        if any(first > last) {
            continue;
        }
        let extent = last - first;
        for (var z = 0; z <= extent.z; z++) {
            for (var y = 0; y <= extent.y; y++) {
                // Iterate occupied X cells in the exact original order.
                // A signed shift handles negative world rows on block boundaries.
                let row_y = first.y + y;
                let row_z = first.z + z;
                var row_block = first.x >> 5u;
                var remaining = rtgi_emitter_row(vec3<i32>(first.x,row_y,row_z),width) & (0xffffffffu << (bitcast<u32>(first.x) & 31u));
                loop {
                    if remaining == 0u {
                        row_block += 1;
                        if row_block > (last.x >> 5u) {break;}
                        remaining = rtgi_emitter_row(vec3<i32>(row_block * 32,row_y,row_z),width);
                        continue;
                    }
                    let set_bit = firstTrailingBit(remaining);
                    remaining &= remaining - 1u;
                    let candidate_x = row_block * 32 + i32(set_bit);
                    if candidate_x > last.x {break;}
                        let cell = vec3<i32>(candidate_x,row_y,row_z);
                        if !exact_geometry && !rtgi_emitter_cell_in_hemisphere(cell, width, position, normal) {
                            continue;
                        }
                        let delta_cell = cell - grid;
                        let i = rtgi_emitter_cell_sequence(layer, delta_cell, search_radius) + select(0u, 512u, PTGI_COSINE_PRIMARY && layer == 1u && any(abs(delta_cell) > vec3<i32>(1)));
                        let key = rtgi_emitter_key(cell, width);
                        let tag = rtgi_emitter_exact_tag(cell, width, key);
                        var bucket = INVALID_IDX;
                        let home = rtgi_emitter_home(key);
                        let heads = rtgi_emitter_heads(arrayLength(&ray_work));
                        let head_record = ray_work[heads + (home >> 3u)];
                        var link = select(head_record.a[home & 3u], head_record.b[home & 3u], (home & 4u) != 0u);
                        // Every admitted cell has a collision-free descriptor
                        // and belongs to precisely one home chain.
                        while link != 0u {
                            let candidate = (link - 1u) * 2u;
                            let cell_meta = ray_work[buckets + candidate + 1u].b;
                            if cell_meta.x == tag {
                                var same = (tag & 0x80000000u) != 0u;
                                if !same {
                                    let first = emitters.lights[ray_work[buckets + candidate].a.x & 65535u];
                                    same = rtgi_emitter_same_cell(first.position_radius.xyz, first.normal_area.w, cell, width);
                                }
                                if same {
                                    bucket = candidate;
                                    break;
                                }
                            }
                            link = cell_meta.w;
                        }
                        if bucket == INVALID_IDX { continue; }
                        let max_radius = bitcast<f32>(ray_work[buckets + bucket + 1u].b.y);
                        let cell_bounds = rtgi_centroid_bounds(cell,width,ray_work[buckets + bucket + 1u].b.z);
                        let lo = cell_bounds[0];
                        let hi = cell_bounds[1];
                        let closest = clamp(position,lo,hi) - position;
                        let farthest = max(abs(lo-position),abs(hi-position));
                        let fully_supported = max(max(farthest.x,farthest.y),farthest.z) < 0.8999 * support_width;
                    // Reject the whole bucket only if no centroid can be
                    // supported, or no triangle can face the receiver.
                        if max(max(abs(closest.x),abs(closest.y)),abs(closest.z)) > support_width + 0.0001 {continue;}
                        let far_corner = select(lo,hi,normal >= vec3<f32>(0.0));
                        var packet_margin = 0.0;
#if PTGI_PRIMARY_SHARED
                        if record_group != INVALID_IDX { packet_margin = bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(record_group) + 27u)) + 0.2 * length(far_corner - position); }
#endif
                        if dot(normal,far_corner - position) + select(0.0, max_radius, exact_geometry) + packet_margin < -0.0001 {continue;}
                        if local_only && dot(closest,closest) > 16.0 * max_radius * max_radius + 0.0001 {continue;}
                        var keys = ray_work[buckets + bucket].a;
                        if keys.x == 0u {
                            continue;
                        }
                        for (var j = 0u; j < RTGI_EMITTER_SLOTS; j++) {
                            if j == 4u {
                                keys = ray_work[buckets + bucket].b;
                            } else if j == RTGI_EMITTER_RECORD_WORDS {
                                keys = ray_work[buckets + bucket + 1u].a;
                            }
                            let slot = keys[j & 3u];
                            if slot == 0u {
                                break;
                            }
                            if !rtgi_emitter_slot_may_face(slot,position,cell,width) {continue;}
                            let index = slot & 0xffffu;
                            let light = emitters.lights[index];
                            if local_only && !rtgi_near_emitter(light,position) {continue;}
                            let center = light.position_radius.xyz;
                            let delta = center - position;
#if PTGI_PRIMARY_SHARED
                            var packet_near = false;
                            if record_group != INVALID_IDX {
                                let radius = bitcast<f32>(ptgi_proposal_read(ptgi_proposal_header(record_group) + 27u));
                                let near_radius = 4.0 * light.position_radius.w + radius;
                                packet_near = dot(delta, delta) < near_radius * near_radius && abs(dot(delta, light.normal_area.xyz)) < 1.0 + radius;
                            }
#endif
                        // The receiver-local transfer vanishes at one metre of
                        // emitter plane separation. Reject before triangle projection.
                            if local_only && abs(dot(delta,light.normal_area.xyz)) > 1.0001 {continue;}
                            let receiver_facing = dot(normal, delta);
                            if dot(light.normal_area.xyz, delta) >= 0.0 || receiver_facing + select(0.0, light.position_radius.w, exact_geometry) <= 0.0 {
                                continue;
                            }
                            // Exact cell descriptors guarantee membership.
                            var support = 1.0;
                            if !fully_supported && !full_reach { support = rtgi_emitter_support(delta, support_width); }
                            if support == 0.0 { continue; }
                            let raw_distance_sq = dot(delta, delta);
#if PTGI_PRIMARY
                            let reach = params.max_ray_length + light.position_radius.w;
                            if raw_distance_sq > reach * reach { continue; }
#endif
                            let near = raw_distance_sq < 16.0 * light.position_radius.w * light.position_radius.w;
                            var projected = 0.0;
                            var triangle = EmitterTriangle(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
                            if exact_geometry && (near || receiver_facing <= light.position_radius.w) {
                                triangle = rtgi_emitter_triangle(light, position, near);
                                projected = rtgi_projected_solid_angle(triangle, normal);
                            } else {
                                let distance_sq = max(raw_distance_sq, 1e-6);
                                let direction = delta * inverseSqrt(distance_sq);
                                let projected_area = emissive_projected_area(light, direction, distance_sq);
                                projected = min(projected_area, PI) * max(dot(normal, direction), 0.0);
                            }
                            let weight = support * luminance(light.radiance_weight.rgb) * projected;
                            choice.total                     += weight;
#if RTGI_WORLD_SHARED_EMITTERS
                            if record_group != INVALID_IDX {
                                if weight != 0.0 {
                                    let offset = shared_count[record_group];
                                    if offset < SHARED_EMITTER_CAP {
                                        var solid_angle = 0.0;
                                        var local_fraction = 0.0;
                                        if near {
                                            solid_angle = triangle.solid_angle;
                                            local_fraction = rtgi_local_fraction(triangle, light, projected);
                                        }
                                        shared_candidates[record_group * SHARED_EMITTER_CAP + offset] =
                                            SharedEmitterCandidate(index, i * RTGI_EMITTER_SLOTS + j, weight, choice.total, support, solid_angle, local_fraction);
                                    }
                                    shared_count[record_group] = min(offset + 1u, SHARED_EMITTER_CAP + 1u);
                                }
                                continue;
                            }
#endif
#if PTGI_PRIMARY_SHARED
                            if record_group != INVALID_IDX {
                                if weight > 0.0 {
                                    let offset = ptgi_packet_count_get(record_group);
                                    if offset >= PTGI_PROPOSAL_CAP {
                                        ptgi_packet_count_set(record_group, PTGI_PROPOSAL_CAP + 1u);
                                        return choice;
                                    }
                                    ptgi_packet_store(record_group, offset, index, choice.total);
                                    ptgi_packet_count_set(record_group, offset + 1u);
                                    // Near-field candidates retain receiver-local quadrature.
                                    if packet_near {
                                        let header = ptgi_proposal_header(record_group);
                                        let n = ptgi_proposal_read(header + 10u);
                                        if n >= PTGI_PROPOSAL_NEAR_CAP {
                                            ptgi_packet_count_set(record_group, PTGI_PROPOSAL_CAP + 2u);
                                            return choice;
                                        }
                                        ptgi_proposal_write(header + 11u + n, offset);
                                        ptgi_proposal_write(header + 10u, n + 1u);
                                    }
                                }
                                continue;
                            }
#endif
                            if evaluate_local && near {
                                let lf = rtgi_local_fraction(triangle,light,projected);
                                if lf > 0.0 {
                                    let visibility = rtgi_local_visibility(triangle,position,normal);
                                    choice.local_unoccluded   += rtgi_local_unoccluded(light.radiance_weight.rgb, projected, support, lf * visibility);
                                }
                            }
                            if local_only {continue;}
                            if maybe_hit && all(traced.a == light.triangle) {
                                let facing = -dot(primary, light.normal_area.xyz);
                                if facing > 0.0 {
                                    let distance = bitcast<f32>(traced.b.w);
                                    var density = rtgi_triangle_pdf(distance * distance, facing, light.normal_area.w);
                                    if exact_geometry && near {
                                        if triangle.solid_angle > 0.0 {
                                            density = 1.0 / triangle.solid_angle;
                                        }
                                    }
                                    choice.hit_density = weight * density;
                                    choice.hit_support = support;
                                    if exact_geometry && near { choice.hit_local = rtgi_local_fraction(triangle,light,projected); }
                                }
                            }
                            if primary_only || weight == 0.0 { continue; }
                            let draw = uint_to_normalized_float(hash(seed + i * RTGI_EMITTER_SLOTS + j));
                            if draw * choice.total < weight {
                                choice.index = index;
                                choice.weight = weight;
                            }
                            if fract(draw + 0.5) * choice.total < weight {
                                choice.second_index = index;
                                choice.second_weight = weight;
                            }
                        }
                    }
            }
        }
    }
    return choice;
}

fn rtgi_select_emitter(position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>, exact_geometry: bool, evaluate_local: bool, local_only: bool, primary_only: bool) -> EmitterChoice {
    return rtgi_select_emitter_impl(position, normal, seed, traced, primary, exact_geometry, evaluate_local, local_only, primary_only, INVALID_IDX);
}

#if RTGI_WORLD_SHARED_EMITTERS
fn rtgi_shared_emitter(group: u32, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    var choice = EmitterChoice(INVALID_IDX, 0.0, INVALID_IDX, 0.0, 0.0, 0.0, 0.0, shared_total[group], vec3<f32>(0.0));
    let primary_emissive = rtgi_maybe_emissive(traced.a);
    for (var i = 0u; i < shared_count[group]; i++) {
        let candidate = shared_candidates[group * SHARED_EMITTER_CAP + i];
        if primary_emissive {
          let light = emitters.lights[candidate.index];
          if all(traced.a == light.triangle) {
            let facing = -dot(primary, light.normal_area.xyz);
            if facing > 0.0 {
                let distance = bitcast<f32>(traced.b.w);
                var density = rtgi_triangle_pdf(distance * distance, facing, light.normal_area.w);
                if candidate.solid_angle > 0.0 { density = 1.0 / candidate.solid_angle; }
                choice.hit_density = candidate.weight * density;
                choice.hit_support = candidate.support;
                choice.hit_local = candidate.local_fraction;
            }
          }
        }
        // Preserve each ray's original reservoir decisions, including
        // cumulative FP32 weight, candidate order and independent RNG lanes.
        let draw = uint_to_normalized_float(hash(seed + candidate.ordinal));
        if draw * candidate.prefix < candidate.weight {
            choice.index = candidate.index;
            choice.weight = candidate.weight;
        }
        if fract(draw + 0.5) * candidate.prefix < candidate.weight {
            choice.second_index = candidate.index;
            choice.second_weight = candidate.weight;
        }
    }
    return choice;
}

fn rtgi_select_shared_or_fallback(group: u32, position: vec3<f32>, normal: vec3<f32>, seed: u32, traced: RTGIRayWork, primary: vec3<f32>) -> EmitterChoice {
    if shared_count[group] <= SHARED_EMITTER_CAP {
        return rtgi_shared_emitter(group, seed, traced, primary);
    }
    return rtgi_select_emitter(position, normal, seed, traced, primary, true, false, false, false);
}
#endif

fn rtgi_membership_bit(bit: u32) -> bool {
    let base = arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - RTGI_EMITTER_GRIDS - RTGI_EMITTER_MEMBERSHIP_RECORDS;
    let word = bit >> 5u;
    let rec = ray_work[base + (word >> 3u)];
    let w = select(rec.a[word & 3u],rec.b[word & 3u],(word & 4u) != 0u);
    return (w & (1u << (bit & 31u))) != 0u;
}
fn rtgi_maybe_emissive(tri: vec4<u32>) -> bool {
    if tri.x >= RTGI_WORLD_INTERVAL_SKIP {return false;}
    let h = rtgi_emitter_triangle_hash(tri);
    return rtgi_membership_bit(h & RTGI_EMITTER_MEMBERSHIP_MASK) && rtgi_membership_bit(hash(h ^ 0x9e3779b9u) & RTGI_EMITTER_MEMBERSHIP_MASK);
}

#if PTGI_PRIMARY_SHARED
#include "gi/ptgi_primary_proposal_sample.wgsl"
#endif
#if PTGI_LIGHT_TREE
#include "gi/ptgi_light_tree_sample.wgsl"
#endif

#if RTGI_FAR_DIRECT
fn rtgi_far_list_word(word:u32) -> u32 {
    let base = rtgi_far_list_base(arrayLength(&ray_work));
    let record=ray_work[base+(word>>3u)];
    return select(record.a[word&3u],record.b[word&3u],(word&4u)!=0u);
}
fn rtgi_far_primary_suppression(traced:RTGIRayWork,origin:vec3<f32>) -> f32 {
    let count = rtgi_far_list_word(0u);
    if count == 0u || count>RTGI_FAR_LIST_CAP || !rtgi_maybe_emissive(traced.a) {return 0.0;}
    for (var j=0u;j<count;j++) {
        let light = emitters.lights[rtgi_far_list_word(j+1u)];
        if any(light.triangle!=traced.a) {continue;}
        let support=rtgi_far_support(light.position_radius.xyz-origin,params.max_ray_length);
        if support<=0.0 {return 0.0;}
        let base=rtgi_far_vertex_base(arrayLength(&ray_work))+j*2u;
        let v0=bitcast<vec3<f32>>(ray_work[base].a.xyz)-origin;
        let v1=bitcast<vec3<f32>>(ray_work[base].b.xyz)-origin;
        let v2=bitcast<vec3<f32>>(ray_work[base+1u].a.xyz)-origin;
        return support*rtgi_far_reach(v0,v1,v2,params.max_ray_length);
    }
    return 0.0;
}
#endif

#if PTGI_PROPOSAL_BUILD
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < PTGI_PROPOSAL_SLOTS { ptgi_build_proposal(gid.x); }
}
#else
@compute @workgroup_size(BVH_TRAVERSAL_WORKGROUP_SIZE, 1, 1)
fn cs(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
#if RTGI_WORLD_SHARED_EMITTERS
    // Dispatch the original dense C0 slots, not the permuted compact queue.
    // Prepare initializes padded lanes to INACTIVE, including the last group.
    let group = lane / SHARED_PACKET_RAYS;
    if lane % SHARED_PACKET_RAYS == 0u {
        shared_count[group] = 0u;
        shared_total[group] = 0.0;
        if gid.x < batch.size && emitters.header.light_count > 0u && ray_work[gid.x].a.x != RTGI_INACTIVE {
            let receiver = ray_work[batch.size + gid.x];
            let origin = bitcast<vec3<f32>>(receiver.a.xyz);
            let normal = surface_cache_normal(receiver.a.w);
            let choice = rtgi_select_emitter_impl(origin, normal, 0u, ray_work[gid.x], normal, true, false, false, true, group);
            shared_total[group] = choice.total;
        }
    }
    workgroupBarrier();
#endif
    if gid.x >= batch.size { return; }
    var local_index = gid.x;
#if RTGI_WORLD_SHARED_EMITTERS
    if ray_work[local_index].a.x == RTGI_INACTIVE { return; }
#else
    if WORLD_PACKET {local_index = ray_work[2u * batch.size + gid.x].b.z;if local_index == INVALID_IDX {return;}}
#endif
    let output_index = batch.size + local_index;
    bvh_stack_lane = lane;
    let receiver = ray_work[output_index];
    var result = RTGIRayWork(vec4<u32>(INVALID_IDX), vec4<u32>(0u, receiver.b.y, 0u, bitcast<u32>(1.0)));
    let index = batch.start + local_index;
    let pixel = src_ray_pixel(index, params.resolution.x);
    let traced = ray_work[local_index];
    let cache = CACHE_RAYS;
    let world = WORLD_PACKET;
#if PTGI_PRIMARY
    let proposal = ptgi_guide_decode(ray_work[2u * batch.size + local_index].a.x);
    let ratio = select(1.0, bitcast<f32>(ray_work[2u * batch.size + local_index].a.y), traced.a.x != RTGI_INACTIVE);
    ray_work[2u * batch.size + local_index].a.w = bitcast<u32>(1.0 / max(ratio, 1e-5));
#endif
    if emitters.header.light_count == 0u || traced.a.x == RTGI_INACTIVE || (traced.a.x == RTGI_WORLD_INTERVAL_SKIP && WORLD_UPPER) {
        ray_work[output_index] = result;
        return;
    }
    let origin = bitcast<vec3<f32>>(receiver.a.xyz);
    let normal = surface_cache_normal(receiver.a.w);
    let primary = surface_cache_normal(receiver.b.x);
    let sequence = receiver.b.w;
    let upper = WORLD_UPPER;
    let deferred = traced.a.x == RTGI_WORLD_DEFERRED;
    var far_suppression=0.0;
#if RTGI_FAR_DIRECT
    if !deferred {
        far_suppression=rtgi_far_primary_suppression(traced,origin);
    }
#endif
    if upper && !rtgi_maybe_emissive(traced.a) {ray_work[output_index] = result;return;}
    if !cache && !world && deferred {
        #if PTGI_LIGHT_TREE
        let local = ptgi_tree_local(origin,normal);
#else
        let local = rtgi_select_emitter(origin,normal,0u,traced,normal,true,true,true,false).local_unoccluded;
#endif
        if any(local != vec3<f32>(0.0)) {
            ray_work[2u * batch.size + local_index] = RTGIRayWork(vec4<u32>(bitcast<vec3<u32>>(local),0u),vec4<u32>(0u));
            result.b.z = 0x80000000u;
        }
        ray_work[output_index] = result;return;
    }
    let emitter_seed = hash(sequence ^ 0xa73349b9u);
    var choice: EmitterChoice;
#if PTGI_PRIMARY_SHARED
    let packet = ray_work[2u * batch.size + local_index].a.z - 1u;
    let shared_used = ptgi_packet_valid(packet, receiver.a);
    if shared_used {
        choice = ptgi_packet_select(packet, origin, normal, emitter_seed, traced, primary);
    } else {
        choice = rtgi_select_emitter(origin, normal, emitter_seed, traced, primary, true, true, false, false);
    }
#else
#if PTGI_LIGHT_TREE
    choice = ptgi_tree_select(origin,normal,emitter_seed,traced,primary);
#else
#if RTGI_WORLD_SHARED_EMITTERS
    choice = rtgi_select_shared_or_fallback(group, origin, normal, emitter_seed, traced, primary);
#else
    choice = rtgi_select_emitter(origin,normal,emitter_seed,traced,primary,!cache,!cache && !world,false,upper);
#endif
#endif
#endif
    #if PTGI_LIGHT_TREE
    // A deliberately null proposal can still have a primary-hit MIS or
    // deterministic local transfer; do not discard either.
    #else
    if choice.index == INVALID_IDX && !upper {
        result.b.w = bitcast<u32>(1.0-far_suppression);
        ray_work[output_index] = result;
        return;
    }
    #endif
    var samples = 1u;
    if !cache && ((PTGI_COSINE_PRIMARY && choice.total > 0.5) || (!PTGI_COSINE_PRIMARY && ((world && choice.total > 0.05) || (!world && rtgi_extra_sample(pixel, normal, choice.total))))) {
        samples = 2u;
    }
    let hit_pdf = choice.hit_density / choice.total;
    var primary_pdf = select(uniform_hemisphere_pdf(), cosine_hemisphere_pdf(normal, primary), cache || PTGI_COSINE_PRIMARY);
#if PTGI_PRIMARY
    primary_pdf *= ratio;
#endif
    if hit_pdf > 0.0 {
        result.b.w = bitcast<u32>(mix(1.0, rtgi_primary_weight(hit_pdf, primary_pdf, samples) * (1.0 - choice.hit_local), choice.hit_support));
    }
    result.b.w = bitcast<u32>(max(0.0,bitcast<f32>(result.b.w)-far_suppression));
    if upper {ray_work[output_index] = result;return;}
    var total = 0.0;
    var selected_frac = 0.0;
    var local_base = choice.local_unoccluded;
    var selected_proxy = vec3<f32>(0.0);
    for (var i = 0u; i < samples; i++) {
        let selected_index = select(choice.index, choice.second_index, i != 0u);
        if selected_index == INVALID_IDX { continue; }
        let light = emitters.lights[selected_index];
        let probability = select(choice.weight, choice.second_weight, i != 0u) / choice.total;
        let v0 = vertex_position(vertex_buffer[light.triangle.y]);
        let v1 = vertex_position(vertex_buffer[light.triangle.z]);
        let v2 = vertex_position(vertex_buffer[light.triangle.w]);
        let transform = compact_transforms[light.triangle.x];
        let uv = src_r2(hash(sequence ^ 0xd2511f53u) + i * 0x80000000u);
        let point = sqrt(uv.x) * vec2<f32>(1.0 - uv.y, uv.y);
        let center = light.position_radius.xyz - origin;
        let near = rtgi_near_emitter(light, origin);
        let strata = select(1u, 4u, near);
        var triangle = EmitterTriangle(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
        if near && !cache {
            triangle = rtgi_emitter_triangle(light, origin, true);
        }
        var projected = 0.0;
        if triangle.solid_angle > 0.0 { projected = rtgi_projected_solid_angle(triangle,normal); }
        var local_fraction = rtgi_local_fraction(triangle,light,projected);
#if PTGI_PRIMARY_SHARED
        if shared_used && local_fraction > 0.0 && !ptgi_proposal_local_member(packet, selected_index) { local_fraction = 0.0; }
#endif
        var sample_local_ratio = 0.0;
        var spherical_sampler: SphericalEmitterSampler;
        if triangle.solid_angle > 0.0 {
            spherical_sampler = rtgi_prepare_spherical_sampler(triangle);
        }
        var bary = vec2<f32>(0.0);
        var selected_delta = vec3<f32>(0.0);
        var weight = 0.0;
        // For nearby spherical triangles, the uniform primary PDF and the
        // light PDF are constant. Conditioning samples on cosine therefore
        // makes the unoccluded MIS contribution deterministic.
        var cosine_accepted = false;
        if !PTGI_COSINE_PRIMARY && local_fraction > 0.0 && triangle.solid_angle > 0.0 {
            let average_cosine = clamp(projected / triangle.solid_angle, 0.0, 1.0);
            let farthest = max(dot(triangle.v0, triangle.v0), max(dot(triangle.v1, triangle.v1), dot(triangle.v2, triangle.v2)));
            if average_cosine >= 0.25 && farthest <= params.max_ray_length * params.max_ray_length {
                for (var attempt = 0u; attempt < 4u; attempt++) {
                    let seed = hash(sequence ^ (0xb29533bdu + i * 0x9e3779b9u + attempt * 0x7f4a7c15u));
                    let trial_uv = vec2<f32>(uint_to_normalized_float(hash(seed ^ 0xcf1bbcdcu)),uint_to_normalized_float(hash(seed ^ 0x3e42fba9u)));
                    let candidate = rtgi_spherical_bary(triangle, spherical_sampler, clamp(trial_uv, vec2<f32>(1e-5), vec2<f32>(0.99999)));
                    let delta = triangle.v0 + (triangle.v1 - triangle.v0) * candidate.x + (triangle.v2 - triangle.v0) * candidate.y;
                    let direction = safe_normalize(delta);
                    let cosine = max(dot(normal, direction), 0.0);
                    if uint_to_normalized_float(hash(seed ^ 0x62e2ac3fu)) < cosine {
                        cosine_accepted = true;
                        if dot(delta, delta) > 1e-8 && -dot(direction, light.normal_area.xyz) > 0.0 {
                            bary = candidate;
                            selected_delta = delta;
                            let pdf = probability / triangle.solid_angle;
                            let cosine_pdf = average_cosine / PI;
                            let spatial_score = (1.0 - local_fraction) * rtgi_guided_weight(pdf, uniform_hemisphere_pdf(), cosine_pdf, samples);
                            let local_score = 0.0;
                            weight = f32(strata) * (spatial_score + local_score);
                            sample_local_ratio = local_score / max(spatial_score + local_score,1e-12);
                        }
                        break;
                    }
                }
            }
        }
        // A failed rejection trial falls back to the independent original
        // stratified estimator. Both branches estimate the same integral.
        if !cosine_accepted {
            for (var j = 0u; j < strata; j++) {
                var candidate = select(point, rtgi_triangle_stratum(point, j), strata > 1u);
                if triangle.solid_angle > 0.0 {
                    let stratum = (uv + vec2<f32>(f32(j & 1u), f32(j >> 1u))) * 0.5;
                    candidate = rtgi_spherical_bary(triangle, spherical_sampler, clamp(stratum, vec2<f32>(1e-5), vec2<f32>(0.99999)));
                }
                let local = v0 + (v1 - v0) * candidate.x + (v2 - v0) * candidate.y;
                let delta = transform_local_point_from_instance(transform, local) - origin;
                let distance_sq = dot(delta, delta);
                if distance_sq <= 1e-8 || distance_sq > params.max_ray_length * params.max_ray_length {
                    continue;
                }
                let direction = delta * inverseSqrt(distance_sq);
                let cosine_pdf = cosine_hemisphere_pdf(normal, direction);
                let light_cosine = -dot(direction, light.normal_area.xyz);
                if cosine_pdf <= 0.0 || light_cosine <= 0.0 {
                    continue;
                }
                let pdf = probability * select(rtgi_triangle_pdf(distance_sq, light_cosine, light.normal_area.w), 1.0 / max(triangle.solid_angle, 1e-6), triangle.solid_angle > 0.0);
                var competing_pdf = select(uniform_hemisphere_pdf(), cosine_pdf, cache || PTGI_COSINE_PRIMARY);
#if PTGI_PRIMARY
                competing_pdf *= ptgi_guide_ratio(normal, direction, proposal);
#endif
                let spatial_score = (1.0 - local_fraction) * rtgi_guided_weight(pdf, competing_pdf, cosine_pdf, samples);
                let local_score = 0.0;
                let score = spatial_score + local_score;
                weight                                     += score;
                if uint_to_normalized_float(hash(sequence ^ (0x7f4a7c15u + i * 4u + j))) * weight < score {
                    bary = candidate;
                    selected_delta = delta;
                    sample_local_ratio = local_score / max(score,1e-12);
                }
            }
        }
        if weight <= 0.0 {
            continue;
        }
        #if PTGI_LIGHT_TREE
        weight /= f32(strata);
#else
        let width = rtgi_emitter_width(light.normal_area.w);
        let support_width = width * f32(rtgi_proposal_radius(width, cache, emitters.header.light_count));
        var support = rtgi_emitter_support(center, support_width);
#if PTGI_PRIMARY
        let broad_bounds = ray_work[arrayLength(&ray_work) - RTGI_EMITTER_RECORDS - 1u];
        if width == RTGI_LARGE_EMITTER_CELL_SIZE && ptgi_broad_full_reach(broad_bounds.b.w) { support = 1.0; }
#endif
        weight *= support / f32(strata);
#endif
        var ray = rtgi_ray(origin, normalize(selected_delta), length(selected_delta) * 0.9999);
        if !trace_ray_any(&ray) {
            total                                               += weight;
            if result.a.x == INVALID_IDX || uint_to_normalized_float(hash(sequence ^ 0x6284d7a1u)) * total < weight {
                result.a = light.triangle;
                result.b.x = pack2x16unorm(bary);
                selected_frac = sample_local_ratio;
                selected_proxy = light.radiance_weight.rgb;
            }
        } else {
            local_base         -= rtgi_local_blocked(light.radiance_weight.rgb, weight, sample_local_ratio);
        }
    }
    let has_local = !cache && (any(local_base != vec3<f32>(0.0)) || selected_frac > 0.0);
    if has_local {
        var compensation = 0u;
#if PTGI_PRIMARY
        compensation = bitcast<u32>(1.0 / max(ratio, 1e-5));
#endif
        ray_work[2u * batch.size + local_index] = RTGIRayWork(vec4<u32>(bitcast<vec3<u32>>(local_base), compensation), vec4<u32>(bitcast<vec3<u32>>(selected_proxy), bitcast<u32>(selected_frac)));
    }
    result.b.z = bitcast<u32>(total) | select(0u, 0x80000000u, has_local);
    ray_work[output_index] = result;
}

#endif
