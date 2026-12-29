#define BVH_TINY_GROUP
#define BVH_ANY_WITNESS
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/src_far_probe_common.wgsl"
#include "gi/src_world_packet_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage, read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage, read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(3) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(4) var<storage, read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(5) var<storage, read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(6) var<storage, read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(7) var<storage, read> index_buffer: array<u32>;
@group(1) @binding(8) var<storage, read> entity_index_lookup: array<u32>;
@group(1) @binding(9) var<storage, read> emitters: EmissiveLightsBuffer;
#if RTGI_FAR_ANCHOR
@group(1) @binding(10) var anchor_metadata: texture_2d<u32>;
@group(1) @binding(11) var probe_indices: texture_2d<u32>;
@group(1) @binding(12) var probe_witnesses: texture_2d<u32>;
@group(1) @binding(13) var output_texture: texture_storage_2d<rgba16float,write>;
#else
@group(1) @binding(10) var depth_texture: texture_2d<f32>;
@group(1) @binding(11) var normal_texture: texture_2d<f32>;
@group(1) @binding(12) var motion_texture: texture_2d<f32>;
@group(1) @binding(13) var albedo_texture: texture_2d<f32>;
#if RTGI_FAR_FALLBACK
@group(1) @binding(14) var fallback_queue: texture_2d<u32>;
@group(1) @binding(15) var<uniform> fallback_args: vec4<u32>;
@group(1) @binding(16) var output_texture: texture_storage_2d<rgba16float,write>;
@group(1) @binding(17) var probe_indices: texture_2d<u32>;
@group(1) @binding(18) var probe_witnesses: texture_2d<u32>;
#else
@group(1) @binding(14) var output_texture: texture_storage_2d<rgba16float,write>;
@group(1) @binding(15) var probe_indices: texture_2d<u32>;
@group(1) @binding(16) var probe_witnesses: texture_2d<u32>;
@group(1) @binding(17) var c0_indices: texture_2d<u32>;
@group(1) @binding(18) var c0_direct: texture_2d<f32>;
#endif

#endif

const FAR_RATE = 4u;
struct EmitterTriangle {
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    v3: vec3<f32>,
    quad: bool
};
fn rtgi_emitter_triangle(slot: u32, origin: vec3<f32>) -> EmitterTriangle {
    let base = rtgi_far_vertex_base(arrayLength(&ray_work)) + slot * 2u;
    return EmitterTriangle(bitcast<vec3<f32>>(ray_work[base].a.xyz) - origin,bitcast<vec3<f32>>(ray_work[base].b.xyz) - origin,bitcast<vec3<f32>>(ray_work[base + 1u].a.xyz) - origin,vec3<f32>(0.0),false);
}
fn far_vertex(tri: EmitterTriangle, i: u32) -> vec3<f32> {
    switch i {case 0u:{return tri.v0;}case 1u:{return tri.v1;}case 2u:{return tri.v2;}default:{return tri.v3;}}
}
fn rtgi_projected_solid_angle(tri: EmitterTriangle, normal: vec3<f32>) -> f32 {
    far_polygon_begin(tri,normal);
    return far_integral(normal);
}
// Symmetric positive seven - point triangle quadrature. The weighted rule
// integrates the emitter's projected density as well as its visibility.
const FAR_BARY = array<vec2<f32>,7>(
    vec2<f32>(0.333333333,0.333333333),
    vec2<f32>(0.059715872,0.470142064),
    vec2<f32>(0.470142064,0.059715872),
    vec2<f32>(0.470142064,0.470142064),
    vec2<f32>(0.797426985,0.101286507),
    vec2<f32>(0.101286507,0.797426985),
    vec2<f32>(0.101286507,0.101286507),
);
const FAR_WEIGHT = array<f32,7>(0.225,0.132394153,0.132394153,0.132394153,0.125939181,0.125939181,0.125939181);
// The visible part of a spherical emitter can be integrated analytically
// from a bounded set of actual opaque occluder witnesses. Polygons remain
// in receiver - relative emitter - plane coordinates until integration.
const FAR_POLY_CAP = 16u;
var<private> far_polygon: array<vec3<f32>,16>;
var<private> far_polygon_next: array<vec3<f32>,16>;
var<private> far_polygon_count: u32;
fn far_clip(n: vec3<f32>, d: f32) {
    var count = 0u;
    for (var i = 0u; i < far_polygon_count; i++) {
        let a = far_polygon[i];
        let b = far_polygon[(i + 1u) % far_polygon_count];
        let da = dot(n,a) - d;
        let db = dot(n,b) - d;
        if da >= 0.0 && count < FAR_POLY_CAP {far_polygon_next[count] = a;count++;}
        let crosses = (da >= 0.0) != (db >= 0.0);
        if crosses && count < FAR_POLY_CAP {far_polygon_next[count] = mix(a,b,da / (da - db));count++;}
    }
    for (var i = 0u; i < count; i++) {far_polygon[i] = far_polygon_next[i];}
    far_polygon_count = count;
}
fn far_polygon_begin(tri: EmitterTriangle, normal: vec3<f32>) {
    far_polygon[0] = tri.v0;far_polygon[1] = tri.v1;far_polygon[2] = tri.v2;far_polygon[3] = tri.v3;far_polygon_count = 3u;if tri.quad {far_polygon_count = 4u;}
    far_clip(normal,0.0);
}
fn far_integral(normal: vec3<f32>) -> f32 {
    if far_polygon_count < 3u {return 0.0;}
    var total = 0.0;
    for (var i = 0u; i < far_polygon_count; i++) {
        let a = safe_normalize(far_polygon[i]);
        let b = safe_normalize(far_polygon[(i + 1u) % far_polygon_count]);
        let axis = cross(a,b);
        let sine = length(axis);
        if sine > 1e-7 {total       += atan2(sine,dot(a,b)) * dot(axis,normal) / sine;}
    }
    return abs(total) * 0.5;
}
fn far_blocker_clip(witness: vec4<u32>, position: vec3<f32>) {
    let transform = compact_transforms[witness.x];
    let a = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.y])) - position;
    let b = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.z])) - position;
    let c = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.w])) - position;
    let ab = cross(a,b);
    let bc = cross(b,c);
    let ca = cross(c,a);
    let det = dot(ab,c);
    if abs(det) < 1e-12 {far_polygon_count = 0u;return;}
    let orient = select(-1.0,1.0,det > 0.0);
    far_clip(ab * orient,0.0);
    far_clip(bc * orient,0.0);
    far_clip(ca * orient,0.0);
    let pn = cross(b - a,c - a);
    let plane = pn * select(-1.0,1.0,dot(pn,a) > 0.0);
    far_clip(plane,dot(plane,a));
}
#include "gi/src_far_opaque_geometry.wgsl"
fn far_witness_hit(ray: ptr<function,Ray>, witness: vec4<u32>) -> bool {
    if witness.x == INVALID_IDX {return false;}
    var local_ray = bvh_build_local_ray(ray,witness.x);
    return intersect_triangle_any(&local_ray,vertex_position(vertex_buffer[witness.y]),vertex_position(vertex_buffer[witness.z]),vertex_position(vertex_buffer[witness.w]));
}
fn far_witness_covers(tri: EmitterTriangle, position: vec3<f32>, witness: vec4<u32>) -> bool {
    let count = select(3u,4u,tri.quad);
    for (var i = 0u; i < count; i++) {
        let v = far_vertex(tri,i);
        let dist = length(v);
        if dist <= 1e-5 {return false;}
        var ray = rtgi_ray(position,v / dist,dist * 0.9999);
        if !far_witness_hit(&ray,witness) {return false;}
    }
    return true;
}
// Integrate the exposed boundary of the union of measured opaque angular
// footprints. Each edge is clipped by the other convex blocker halfspaces;
// this avoids exponential polygon fragmentation and any sampled/analytic
// switch when the number of blockers exceeds two.
const ANGULAR_WITNESS_CAP = 16u;
const PROBE_POOL_CAP = 8u;
var<private> probe_ids: array<u32,12>;
var<private> probe_headers: array<vec4<u32>,12>;
var<private> source_slot: u32;
var<private> source_partner: u32;
var<private> probe_origin: vec3<f32>;
var<private> probe_pool_count: u32;
var<private> probe_cell: vec2<i32>;
var<private> angular_witnesses: array<vec4<u32>,ANGULAR_WITNESS_CAP>;
var<private> angular_count: u32;
var<private> angular_prepared: u32;
var<private> angular_planes: array<vec4<f32>,ANGULAR_WITNESS_CAP * 4u>;
var<private> angular_intervals: array<vec2<f32>,ANGULAR_WITNESS_CAP>;
var<private> angular_source_planes: array<vec3<f32>,8>;
var<private> angular_source_count: u32;
var<private> angular_active: u32;
fn angular_plane(n: vec3<f32>, d: f32) -> vec4<f32> {let scale = 1.0 / max(length(n),1e-20);return vec4<f32>(n * scale,d * scale);}
fn angular_prepare(witness: vec4<u32>, position: vec3<f32>, index: u32) -> bool {
    let transform = compact_transforms[witness.x];
    let a = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.y])) - position;
    let b = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.z])) - position;
    let c = transform_local_point_from_instance(transform,vertex_position(vertex_buffer[witness.w])) - position;
    return angular_prepare_geometry(a,b,c,index);
}
fn angular_prepare_geometry(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, index: u32) -> bool {
    let ab = cross(a,b - a);let bc = cross(b,c - b);let ca = cross(c,a - c);
    let pn = cross(b - a,c - a);let det = dot(pn,a);
    if abs(det) < 1e-12 {return false;}
    let orient = select(-1.0,1.0,det > 0.0);
    let plane = pn * orient;
    let plane_distance = dot(plane,a) / max(length(plane),1e-20);
    if plane_distance <= 0.00011 {return false;}
    let base = index * 4u;
    angular_planes[base] = angular_plane(ab * orient,0.0);
    angular_planes[base + 1u] = angular_plane(bc * orient,0.0);
    angular_planes[base + 2u] = angular_plane(ca * orient,0.0);
    angular_planes[base + 3u] = angular_plane(plane,dot(plane,a) / 0.9999);
    return true;
}

fn angular_blocker_polygon(tri: EmitterTriangle, normal: vec3<f32>, index: u32) {
    far_polygon_begin(tri,normal);
    for (var k = 0u; k < 4u; k++) {let p = angular_planes[index * 4u + k];far_clip(p.xyz,p.w);}
}
fn angular_segment_integral(a: vec3<f32>, b: vec3<f32>, normal: vec3<f32>) -> f32 {
    let u = safe_normalize(a);let v = safe_normalize(b);let axis = cross(u,v);let sine = length(axis);
    if sine <= 1e-7 {return 0.0;}return atan2(sine,dot(u,v)) * dot(axis,normal) / sine;
}
// Work in a dimensionless, emitter-relative 2D coordinate system. The
// old world-angle edge tests become ill-conditioned for grazing silhouettes:
// a nearly parallel blocker plane can make almost the entire source edge
// look coincident, double counting its boundary.
var<private> angular_uv_origin: vec3<f32>;
var<private> angular_uv_x: vec3<f32>;
var<private> angular_uv_y: vec3<f32>;
var<private> angular_uv_v3: vec2<f32>;
var<private> angular_uv_quad: bool;
var<private> angular_uv_planes: array<vec3<f32>,ANGULAR_WITNESS_CAP * 4u>;
const ANGULAR_UV_EPS = 0.000004;
fn angular_to_world(uv: vec3<f32>) -> vec3<f32> {
    return angular_uv_origin + angular_uv_x * uv.x + angular_uv_y * uv.y;
}
fn angular_to_uv_plane(plane: vec4<f32>) -> vec3<f32> {
    let n = vec2<f32>(dot(plane.xyz,angular_uv_x),dot(plane.xyz,angular_uv_y));
    let d = plane.w - dot(plane.xyz,angular_uv_origin);
    let scale = length(n);
    if scale < 1e-7 {
        return vec3<f32>(0.0,0.0,select(-1.0,1.0,d > 0.0));
    }
    return vec3<f32>(n,d) / scale;
}
fn angular_uv_clip(p: vec3<f32>) {
    far_clip(vec3<f32>(p.xy,0.0),p.z);
}
fn angular_uv_begin() {
    far_polygon[0] = vec3<f32>(0.0);
    far_polygon[1] = vec3<f32>(1.0,0.0,0.0);
    far_polygon[2] = vec3<f32>(0.0,1.0,0.0);
    far_polygon[3] = vec3<f32>(angular_uv_v3,0.0);
    far_polygon_count = select(3u,4u,angular_uv_quad);
}
fn angular_uv_polygon(index: u32, normal: vec3<f32>) {
    angular_uv_begin();
    angular_uv_clip(angular_to_uv_plane(vec4<f32>(normal,0.0)));
    for (var k = 0u; k < 4u; k++) {
        angular_uv_clip(angular_uv_planes[index * 4u + k]);
    }
}
fn angular_uv_integral(normal: vec3<f32>) -> f32 {
    var total = 0.0;
    for (var i = 0u; i < far_polygon_count; i++) {
        let a = angular_to_world(far_polygon[i]);
        let b = angular_to_world(far_polygon[(i + 1u) % far_polygon_count]);
        total += angular_segment_integral(a,b,normal);
    }
    return abs(total) * 0.5;
}
fn angular_segment_covered(a: vec3<f32>, b: vec3<f32>, inward: vec3<f32>, owner: u32, other: u32, source_edge: bool) -> vec2<f32> {
    if source_edge && other > owner {return vec2<f32>(1.0,0.0);}
    var lo = 0.0;var hi = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let p = angular_uv_planes[other * 4u + k];
        let da = dot(p.xy,a.xy) - p.z;let db = dot(p.xy,b.xy) - p.z;
        if abs(da) <= ANGULAR_UV_EPS && abs(db) <= ANGULAR_UV_EPS {
            if dot(p.xy,inward.xy) > 0.0 && other > owner {return vec2<f32>(1.0,0.0);}
            continue;
        }
        if max(da,db) < 0.0 {return vec2<f32>(1.0,0.0);}
        if min(da,db) >= 0.0 {continue;}
        let t = clamp(da / (da - db),0.0,1.0);
        if da < 0.0 {lo = max(lo,t);} else {hi = min(hi,t);}
        if hi <= lo {return vec2<f32>(1.0,0.0);}
    }
    return vec2<f32>(lo,hi);
}
fn angular_exposed_edge(a: vec3<f32>, b: vec3<f32>, center: vec3<f32>, normal: vec3<f32>, owner: u32) -> f32 {
    let inward = center - (a + b) * 0.5;
    var source_edge = false;
    for (var j = 0u; j < angular_source_count; j++) {
        let p = angular_source_planes[j];
        if abs(dot(p.xy,a.xy) - p.z) <= ANGULAR_UV_EPS && abs(dot(p.xy,b.xy) - p.z) <= ANGULAR_UV_EPS {source_edge = true;break;}
    }
    var count = 0u;
    for (var j = 0u; j < angular_count; j++) {
        if j == owner || (angular_active & (1u << j)) == 0u {continue;}
        let interval = angular_segment_covered(a,b,inward,owner,j,source_edge);
        if interval.y <= interval.x {continue;}
        var k = count;
        while k > 0u && angular_intervals[k - 1u].x > interval.x {angular_intervals[k] = angular_intervals[k - 1u];k--;}
        angular_intervals[k] = interval;count++;
    }
    var cursor = 0.0;var total = 0.0;
    for (var j = 0u; j < count; j++) {
        let interval = angular_intervals[j];
        if interval.x > cursor {total += angular_segment_integral(angular_to_world(mix(a,b,cursor)),angular_to_world(mix(a,b,interval.x)),normal);}
        cursor = max(cursor,interval.y);
        if cursor >= 1.0 {break;}
    }
    if cursor < 1.0 {total += angular_segment_integral(angular_to_world(mix(a,b,cursor)),angular_to_world(b),normal);}
    return total;
}
fn angular_union_prepared(tri: EmitterTriangle, normal: vec3<f32>, prepared: u32) -> f32 {
    angular_uv_origin = tri.v0;angular_uv_x = tri.v1 - tri.v0;angular_uv_y = tri.v2 - tri.v0;angular_uv_quad = tri.quad;
    let xx = dot(angular_uv_x,angular_uv_x);let yy = dot(angular_uv_y,angular_uv_y);let xy = dot(angular_uv_x,angular_uv_y);
    let det = xx * yy - xy * xy;
    if det <= 1e-12 {return 0.0;}
    let d = tri.v3 - tri.v0;let dx = dot(d,angular_uv_x);let dy = dot(d,angular_uv_y);
    angular_uv_v3 = vec2<f32>(yy * dx - xy * dy,xx * dy - xy * dx) / det;
    angular_uv_begin();angular_uv_clip(angular_to_uv_plane(vec4<f32>(normal,0.0)));
    angular_source_count = far_polygon_count;
    for (var i = 0u; i < angular_source_count; i++) {
        let a = far_polygon[i].xy;let b = far_polygon[(i + 1u) % angular_source_count].xy;
        let edge = b - a;let n = vec2<f32>(-edge.y,edge.x) / max(length(edge),1e-12);
        angular_source_planes[i] = vec3<f32>(n,dot(n,a));
    }
    let n = countOneBits(prepared);
    if n == 0u {return 0.0;}
    angular_active = 0u;
    for (var i = 0u; i < angular_count; i++) {
        let valid = (prepared & (1u << i)) != 0u;
        if !valid {continue;}
        for (var k = 0u; k < 4u; k++) {angular_uv_planes[i * 4u + k] = angular_to_uv_plane(angular_planes[i * 4u + k]);}
        angular_uv_polygon(i,normal);
        if far_polygon_count >= 3u && angular_uv_integral(normal) > 1e-9 {angular_active |= 1u << i;}
    }
    var total = 0.0;
    for (var j = 0u; j < angular_count; j++) {
        let valid = (angular_active & (1u << j)) != 0u;
        if !valid {continue;}
        angular_uv_polygon(j,normal);
        var center = vec3<f32>(0.0);for (var k = 0u; k < far_polygon_count; k++) {center += far_polygon[k];}center /= f32(far_polygon_count);
        for (var k = 0u; k < far_polygon_count; k++) {total += angular_exposed_edge(far_polygon[k],far_polygon[(k + 1u) % far_polygon_count],center,normal,j);}
    }
    return abs(total) * 0.5;
}

fn angular_union_integral(tri: EmitterTriangle, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    var prepared = 0u;
    for (var j = 0u; j < angular_count; j++) {if angular_prepare(angular_witnesses[j],position,j) {prepared     |= 1u << j;}}
    return angular_union_prepared(tri,normal,prepared);
}
// The blocker planes are the actual measured triangle, represented in angular
// coordinates. A strictly interior direction before the finite endpoint is
// already proven opaque. A near - boundary case falls back to normal traversal.
fn angular_proves_hit(delta: vec3<f32>, distance: f32, index: u32) -> bool {
    let base = index * 4u;
    let epsilon = max(1e-6,distance * 2e-7);
    if min(dot(angular_planes[base].xyz,delta),min(dot(angular_planes[base + 1u].xyz,delta),dot(angular_planes[base + 2u].xyz,delta))) <= epsilon {return false;}
    let p = angular_planes[base + 3u];let d = dot(p.xyz,delta);
    if d <= p.w + epsilon {return false;}
    return (p.w * 0.9999) * distance / d > 0.00011;
}

// Reproject each shared actual triangle into the receiver's own angular
// coordinate frame once. Subsequent source cones reuse the same planes.
fn src_far_gather(pixel: vec2<i32>, position: vec3<f32>) {
    probe_pool_count = 0u;probe_origin = position;
    let size = textureDimensions(probe_indices);let coord = clamp(pixel,vec2<i32>(0),vec2<i32>(i32(size.x / 3u) - 1,i32(size.y) - 1));
    for (var level = 0u; level < 3u; level++) {
        let p = textureLoad(probe_indices,vec2<i32>(coord.x * 3 + i32(level),coord.y),0);
        for (var tap = 0u; tap < 4u; tap++) {
            let index = level * 4u + tap;probe_ids[index] = p[tap];
            probe_headers[index] = vec4<u32>(0u);
            if p[tap] != INVALID_IDX {probe_headers[index] = textureLoad(probe_witnesses,src_far_witness_coord(p[tap],0u),0);probe_pool_count = max(probe_pool_count,probe_headers[index].x);}
        }
    }
}
// Candidate identity is source-conditioned before the finite receiver pool
// is filled. Native ray hits are unconditioned and remain valid candidates.
fn src_far_seed(tri: EmitterTriangle) {
    angular_count = 0u;angular_prepared = 0u;
    for (var slot = 0u; slot < probe_pool_count && angular_count < PROBE_POOL_CAP; slot++) {
        for (var i = 0u; i < 12u && angular_count < PROBE_POOL_CAP; i++) {
            let h = probe_headers[i];
            if slot >= h.x {continue;}
            let tag = (h[1u + (slot >> 2u)] >> ((slot & 3u) * 8u)) & 255u;
            if tag != 255u && tag != source_slot && tag != source_partner {continue;}
            let witness = textureLoad(probe_witnesses,src_far_witness_coord(probe_ids[i],slot + 1u),0);
            var duplicate = false;
            for (var j = 0u; j < angular_count; j++) {if all(angular_witnesses[j] == witness) {duplicate = true;break;}}
            if duplicate || !angular_prepare(witness,probe_origin,angular_count) {continue;}
            var overlaps = true;
            for (var k = 0u; k < 4u; k++) {
                let p = angular_planes[angular_count * 4u + k];
                let d = max(max(dot(p.xyz,tri.v0),dot(p.xyz,tri.v1)),max(dot(p.xyz,tri.v2),select(dot(p.xyz,tri.v2),dot(p.xyz,tri.v3),tri.quad)));
                if d <= p.w {overlaps = false;break;}
            }
            if overlaps {
                angular_witnesses[angular_count] = witness;angular_prepared |= 1u << angular_count;
                let covered = src_far_single_covers(tri,angular_count);
                angular_count++;
                if covered {return;}
            }
        }
    }
}
fn src_far_single_covers(tri: EmitterTriangle, index: u32) -> bool {
    let count = select(3u,4u,tri.quad);
    for (var i = 0u; i < count; i++) {let v = far_vertex(tri,i);if !angular_proves_hit(v,length(v),index) {return false;}}
    return true;
}
fn angular_blocked(tri: EmitterTriangle, normal: vec3<f32>) -> f32 {
    let n = countOneBits(angular_prepared);
    if n == 0u {return 0.0;}
    if n <= 2u {
        let first = firstTrailingBit(angular_prepared);
        angular_blocker_polygon(tri,normal,first);var total = far_integral(normal);
        if n == 2u {
            let second = firstTrailingBit(angular_prepared & ~(1u << first));
            angular_blocker_polygon(tri,normal,second);total     += far_integral(normal);
            for (var k = 0u; k < 4u; k++) {let p = angular_planes[first * 4u + k];far_clip(p.xyz,p.w);}
            total     -= far_integral(normal);
        }
        return total;
    }
    return angular_union_prepared(tri,normal,angular_prepared);
}
fn rtgi_far_visibility(tri: EmitterTriangle, position: vec3<f32>, normal: vec3<f32>, light_normal: vec3<f32>, integral: f32) -> f32 {
    var total = 0.0;var visible = 0.0;
    src_far_seed(tri);
    for (var j = 0u; j < angular_count; j++) {
        let prepared = (angular_prepared & (1u << j)) != 0u;
        if prepared && src_far_single_covers(tri,j) {return 0.0;}
    }
    let initial_mask = angular_prepared;
    let initial_blocked = angular_blocked(tri,normal);
    if initial_blocked >= integral - 1e-8 {return 0.0;}
    let samples = select(7u,9u,tri.quad);
    for (var i = 0u; i < samples; i++) {
        var delta: vec3<f32>;
        var weight_area = 0.0;
        if tri.quad {
            let nodes = array<f32,3>(0.1127016654,0.5,0.8872983346);
            let weights = array<f32,3>(0.2777777778,0.4444444444,0.2777777778);
            let sample_index = i;
            let u = nodes[sample_index % 3u];let v = nodes[sample_index / 3u];
            delta = mix(mix(tri.v0,tri.v1,u),mix(tri.v3,tri.v2,u),v);
            let du = mix(tri.v1 - tri.v0,tri.v2 - tri.v3,v);
            let dv = mix(tri.v3 - tri.v0,tri.v2 - tri.v1,u);
            weight_area = weights[sample_index % 3u] * weights[sample_index / 3u] * length(cross(du,dv));
        } else {
            let bary = FAR_BARY[i];
            delta = tri.v0 + (tri.v1 - tri.v0) * bary.x + (tri.v2 - tri.v0) * bary.y;
            weight_area = FAR_WEIGHT[i];
        }
        let distance = length(delta);
        if distance <= 1e-5 || distance > params.max_ray_length {continue;}
        let direction = delta / distance;
        let weight = weight_area * max(dot(normal,direction),0.0) * max(-dot(light_normal,direction),0.0) / (distance * distance);
        if weight <= 0.0 {continue;}
        var ray = rtgi_ray(position,direction,distance * 0.9999);
        total       += weight;
        var covered = false;
        for (var j = 0u; j < angular_count; j++) {let prepared = (angular_prepared & (1u << j)) != 0u;if prepared && angular_proves_hit(delta,distance,j) {covered = true;break;}}
        if covered {continue;}
        if !trace_ray_any(&ray) {visible     += weight;continue;}
        let hit_witness = vec4<u32>(bvh_any_witness_entity,bvh_any_witness_vertices);
        if angular_prepared == 0u && far_witness_covers(tri,position,hit_witness) {return 0.0;}
        let neighbor = src_far_neighbor(hit_witness.x,bvh_any_witness_mesh,bvh_any_witness_triangle,hit_witness.yzw);
        let observed = array<vec4<u32>,2>(hit_witness,neighbor);
        for (var side = 0u; side < 2u; side++) {
            let witness = observed[side];
            if witness.x == INVALID_IDX {continue;}
            var duplicate = false;
            for (var j = 0u; j < angular_count; j++) {if all(witness == angular_witnesses[j]) {duplicate = true;if angular_prepare(witness,position,j) {angular_prepared     |= 1u << j;}break;}}
            if !duplicate && angular_count < ANGULAR_WITNESS_CAP {
                angular_witnesses[angular_count] = witness;
                if angular_prepare(witness,position,angular_count) {angular_prepared     |= 1u << angular_count;}
                angular_count++;
            }
        }
    }
    let sampled = visible / max(total,1e-12);
    if angular_prepared == 0u {return sampled;}
    if integral <= 1e-8 {return sampled;}
    var blocked = initial_blocked;
    if angular_prepared != initial_mask {blocked = angular_blocked(tri,normal);}
    return clamp(1.0 - blocked / integral,0.0,1.0);
}

fn rtgi_far_list_word(word: u32) -> u32 {
    let base = rtgi_far_list_base(arrayLength(&ray_work));
    let record = ray_work[base + (word >> 3u)];
    return select(record.a[word & 3u],record.b[word & 3u],(word & 4u) != 0u);
}

struct FarReceiver {
    position: vec3<f32>,
    normal: vec3<f32>,
    geometric: vec3<f32>,
    correction: f32,
    lod_error: f32,
    valid: bool,
    planar: bool,
};
#if RTGI_FAR_ANCHOR
fn far_anchor(coord: vec2<i32>) -> FarReceiver {
    let packed = textureLoad(anchor_metadata,coord,0);
    if packed.w == INVALID_IDX {return FarReceiver(vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),0.0,0.0,false,false);}
    let normal = src_world_normal(packed.w);let point = bitcast<vec3<f32>>(packed.xyz);
    if packed.w >= 0x80000000u {return FarReceiver(point,normal,normal,0.0,0.0,true,true);}
    let tolerance = SRC_BASE_SPACING * 0.55;
    var ray = rtgi_ray(point + normal * tolerance,-normal,tolerance * 2.0);
    let hit = trace_ray_closest(&ray);
    if hit.has_hit == 0u || hit.tri_indices.w == 0u {return FarReceiver(vec3<f32>(0.0),normal,normal,0.0,0.0,false,false);}
    let a = vertex_position(vertex_buffer[hit.tri_indices.x]);let b = vertex_position(vertex_buffer[hit.tri_indices.y]);let c = vertex_position(vertex_buffer[hit.tri_indices.z]);
    let transform = compact_transforms[entity_index_lookup[hit.prim_store]];let actual = safe_normalize(transform_local_direction_from_instance(transform,cross(b - a,c - a)));
    let position = transform_local_point_from_instance(transform,a + (b - a) * hit.barycentrics.x + (c - a) * hit.barycentrics.y);
    let valid = dot(actual,normal) > 0.999 && abs(dot(position - point,normal)) <= tolerance;
    return FarReceiver(position,normal,normal,0.0,0.0,valid,true);
}
#else
fn far_receiver(pixel: vec2<i32>, size: vec2<u32>) -> FarReceiver {
    let depth = textureLoad(depth_texture,pixel,0).r;
    let n = textureLoad(normal_texture,pixel,0);
    if depth >= 1.0 || n.w <= 0.0 || dot(n.xyz,n.xyz) <= 1e-8 {return FarReceiver(vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),0.0,0.0,false,false);}
    let correction = textureLoad(motion_texture,pixel,0).z;
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,correction,u32(frame_info.view_index));
    let normal = safe_normalize(n.xyz);
    let receiver = src_receiver(pixel,size,normal,depth,position,depth_texture,motion_texture);
    return FarReceiver(position,normal,receiver.normal,correction,max(-textureLoad(albedo_texture,pixel,0).a,0.0),true,receiver.planar);
}
#endif
fn far_evaluate(receiver: FarReceiver, count: u32) -> vec3<f32> {
    var position = receiver.position;
    var geometric = receiver.geometric;
    // A depth stencil is ambiguous on bevels and silhouettes. Verify the
    // actual nearby BVH surface from the receiver's camera direction instead.
    let components = abs(receiver.normal);
    let slope = min(components.x,min(components.y,components.z)) <= 0.0001 && max(components.x,max(components.y,components.z)) < 0.999;
    if !receiver.planar && !slope {
        let view = view_buffer[u32(frame_info.view_index)];
        let direction = safe_normalize(position - view.view_position.xyz);
        let start = position - direction * 0.025;
        var check = rtgi_ray(start,direction,0.05);
        let hit = trace_ray_closest(&check);
        if hit.has_hit != 0u && hit.tri_indices.w != 0u {
            let tr = compact_transforms[entity_index_lookup[hit.prim_store]];
            let a = transform_local_point_from_instance(tr,vertex_position(vertex_buffer[hit.tri_indices.x]));
            let b = transform_local_point_from_instance(tr,vertex_position(vertex_buffer[hit.tri_indices.y]));
            let c = transform_local_point_from_instance(tr,vertex_position(vertex_buffer[hit.tri_indices.z]));
            let n = safe_normalize(cross(b - a,c - a));
            if dot(n,receiver.normal) > 0.25 {
                position = start + direction * hit.t_hit;
                geometric = n;
            }
        }
    }
    let origin = rtgi_origin(position,geometric,receiver.correction) + geometric * receiver.lod_error;
    let normal = receiver.normal;
    src_far_gather(probe_cell,origin);
    var energy = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        source_slot = i;source_partner = INVALID_IDX;
        let light = emitters.lights[rtgi_far_list_word(i + 1u)];
        let delta = light.position_radius.xyz - origin;
        let support = rtgi_far_support(delta,params.max_ray_length);
        if support <= 0.0 || dot(light.normal_area.xyz,delta) >= 0.0 {continue;}
        var tri = rtgi_emitter_triangle(i,origin);
        let reach = rtgi_far_reach(tri.v0,tri.v1,tri.v2,params.max_ray_length);
        if reach <= 0.0 {continue;}
        let record = rtgi_far_pair_base(arrayLength(&ray_work)) + i;
        let link = ray_work[record].a.x;
        if link > 0u && support >= 1.0 && reach >= 1.0 {
            let partner = link - 1u;
            let back = ray_work[rtgi_far_pair_base(arrayLength(&ray_work)) + partner].a.x;
            if back == i + 1u {
                let other = emitters.lights[rtgi_far_list_word(partner + 1u)];
                let other_tri = rtgi_emitter_triangle(partner,origin);
                if rtgi_far_support(other.position_radius.xyz - origin,params.max_ray_length) >= 1.0 && rtgi_far_reach(other_tri.v0,other_tri.v1,other_tri.v2,params.max_ray_length) >= 1.0 {
                    if rtgi_far_list_word(i + 1u) > rtgi_far_list_word(partner + 1u) {continue;}
                    source_partner = partner;
                    let map = ray_work[record].a.y;
                    tri = EmitterTriangle(far_vertex(tri,map & 3u),far_vertex(tri,(map >> 2u) & 3u),far_vertex(other_tri,(map >> 6u) & 3u),far_vertex(tri,(map >> 4u) & 3u),true);
                }
            }
        }
        let projected = rtgi_projected_solid_angle(tri,normal);
        if projected <= 0.0 {continue;}
        let visible = rtgi_far_visibility(tri,origin,normal,light.normal_area.xyz,projected);
        energy       += light.radiance_weight.rgb * (projected / PI) * support * reach * visible;
    }
    return energy;
}
#if RTGI_FAR_ANCHOR
@compute @workgroup_size(8,4)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if any(id.xy >= vec2<u32>(256u)) {return;}
    let count = rtgi_far_list_word(0u);let coord = vec2<i32>(id.xy);
    if count == 0u || count > RTGI_FAR_LIST_CAP {textureStore(output_texture,coord,vec4<f32>(0.0));return;}
    bvh_stack_lane = lane;let receiver = far_anchor(coord);
    if !receiver.valid {textureStore(output_texture,coord,vec4<f32>(0.0));return;}
    probe_cell = coord;textureStore(output_texture,coord,vec4<f32>(far_evaluate(receiver,count),1.0));
}
#else
fn far_sample_pixel(index: vec2<i32>, size: vec2<u32>) -> vec2<i32> {
    return min(index * i32(FAR_RATE) + i32(FAR_RATE / 2u),vec2<i32>(size) - 1);
}

#if RTGI_FAR_FALLBACK
@compute @workgroup_size(32)
#else
@compute @workgroup_size(8,4)
#endif
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let count = rtgi_far_list_word(0u);
    if count == 0u || count > RTGI_FAR_LIST_CAP {return;}
    let size = params.resolution;
    bvh_stack_lane = lane;
#if RTGI_FAR_FALLBACK
    let rank = id.x + id.y * (32768u * 32u);
    if rank >= fallback_args.x {return;}
    let address = textureLoad(fallback_queue,vec2<i32>(i32(rank % size.x),i32(rank / size.x)),0).x;
    let pixel = vec2<i32>(i32(address % size.x),i32(address / size.x));let out_pixel = pixel;
    probe_cell = vec2<i32>(pixel / i32(FAR_RATE));
#else
    let dims=textureDimensions(output_texture);if any(id.xy>=dims){return;}
    let pixel=far_sample_pixel(vec2<i32>(id.xy),size);let out_pixel=vec2<i32>(id.xy);
    probe_cell=out_pixel;
#endif
    let receiver=far_receiver(pixel,size);
    if !receiver.valid{textureStore(output_texture,out_pixel,vec4<f32>(0.0));return;}
#if RTGI_FAR_FALLBACK
#else
    // The direct source field belongs to stable C0 probe addresses. Only
    // use same-plane compatible support; irregular geometry keeps the local
    // visibility path rather than bleeding across a missing probe.
    if receiver.planar && dot(receiver.normal,receiver.geometric)>0.999 && receiver.lod_error<=0.001 {
        let ids=textureLoad(c0_indices,vec2<i32>(i32(id.x * 2u),i32(id.y)),0);
        let weights=bitcast<vec4<f32>>(textureLoad(c0_indices,vec2<i32>(i32(id.x * 2u + 1u),i32(id.y)),0));
        var sum = vec3<f32>(0.0);var support = 0.0;
        for(var j = 0u;j<4u;j++){
            if ids[j]==INVALID_IDX{continue;}
            let value=textureLoad(c0_direct,vec2<i32>(i32(ids[j] % 256u),i32(ids[j] / 256u)),0);
            if value.w<=0.0{continue;}
            sum+=value.rgb*weights[j];support+=weights[j];
        }
        if support>=0.75 {textureStore(output_texture,vec2<i32>(id.xy),vec4<f32>(sum/support,1.0));return;}
    }
#endif
    textureStore(output_texture,out_pixel,vec4<f32>(far_evaluate(receiver,count),1.0));
}

#endif
