#define BVH_SMALL_GROUP
#define BVH_ANY_WITNESS
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/rtgi_emissive_common.wgsl"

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
@group(1) @binding(10) var depth_texture: texture_2d<f32>;
@group(1) @binding(11) var normal_texture: texture_2d<f32>;
@group(1) @binding(12) var motion_texture: texture_2d<f32>;
@group(1) @binding(13) var albedo_texture: texture_2d<f32>;
#if RTGI_FAR_RESOLVE
@group(1) @binding(14) var coarse_texture: texture_2d<f32>;
@group(1) @binding(15) var output_texture: texture_storage_2d<rgba16float,write>;
#else
@group(1) @binding(14) var output_texture: texture_storage_2d<rgba16float,write>;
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
// Symmetric positive seven-point triangle quadrature. The weighted rule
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
// in receiver-relative emitter-plane coordinates until integration.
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
        if sine > 1e-7 {total += atan2(sine,dot(a,b)) * dot(axis,normal) / sine;}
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
fn rtgi_far_visibility(tri: EmitterTriangle, position: vec3<f32>, normal: vec3<f32>, light_normal: vec3<f32>) -> f32 {
    var total = 0.0;
    var visible = 0.0;
    var witness0 = vec4<u32>(INVALID_IDX);
    var witness1 = vec4<u32>(INVALID_IDX);
    var overflow = false;
    let samples = select(7u,9u,tri.quad);
    for (var i = 0u; i < samples; i++) {
        var delta: vec3<f32>;
        var weight_area = 0.0;
        if tri.quad {
            let nodes = array<f32,3>(0.1127016654,0.5,0.8872983346);
            let weights = array<f32,3>(0.2777777778,0.4444444444,0.2777777778);
            let u = nodes[i % 3u];let v = nodes[i / 3u];
            delta = mix(mix(tri.v0,tri.v1,u),mix(tri.v3,tri.v2,u),v);
            let du = mix(tri.v1 - tri.v0,tri.v2 - tri.v3,v);
            let dv = mix(tri.v3 - tri.v0,tri.v2 - tri.v1,u);
            weight_area = weights[i % 3u] * weights[i / 3u] * length(cross(du,dv));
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
        total += weight;
        if far_witness_hit(&ray,witness0) || far_witness_hit(&ray,witness1) {continue;}
        if !trace_ray_any(&ray) {visible += weight;continue;}
        let witness = vec4<u32>(bvh_any_witness_entity,bvh_any_witness_vertices);
        if witness0.x == INVALID_IDX {if far_witness_covers(tri,position,witness) {return 0.0;} witness0 = witness;} else if all(witness0 == witness) || all(witness1 == witness) {} else if witness1.x == INVALID_IDX {witness1 = witness;} else {overflow = true;}
    }
    let sampled = visible / max(total,1e-12);
    if witness0.x == INVALID_IDX || overflow {return sampled;}
    let integral = rtgi_projected_solid_angle(tri,normal);
    if integral <= 1e-8 {return sampled;}
    far_polygon_begin(tri,normal);
    far_blocker_clip(witness0,position);
    var blocked = far_integral(normal);
    if witness1.x != INVALID_IDX {
        far_polygon_begin(tri,normal);
        far_blocker_clip(witness1,position);
        blocked += far_integral(normal);
        far_blocker_clip(witness0,position);
        blocked -= far_integral(normal);
    }
    if blocked <= 1e-8 && sampled < 1.0 {return sampled;}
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
    var energy = vec3<f32>(0.0);
    for (var i = 0u; i < count; i++) {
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
                    if rtgi_far_list_word(i+1u) > rtgi_far_list_word(partner+1u) {continue;}
                    let map = ray_work[record].a.y;
                    tri = EmitterTriangle(far_vertex(tri,map & 3u),far_vertex(tri,(map >> 2u) & 3u),far_vertex(other_tri,(map >> 6u) & 3u),far_vertex(tri,(map >> 4u) & 3u),true);
                }
            }
        }
        let projected = rtgi_projected_solid_angle(tri,normal);
        if projected <= 0.0 {continue;}
        let visible = rtgi_far_visibility(tri,origin,normal,light.normal_area.xyz);
        energy += light.radiance_weight.rgb * (projected / PI) * support * reach * visible;
    }
    return energy;
}
fn far_sample_pixel(index: vec2<i32>, size: vec2<u32>) -> vec2<i32> {
    return min(index * i32(FAR_RATE) + i32(FAR_RATE / 2u),vec2<i32>(size) - 1);
}
#if RTGI_FAR_RESOLVE
fn far_reconstruct(pixel: vec2<i32>, size: vec2<u32>, receiver: FarReceiver, count: u32) -> vec3<f32> {
    let coords = (vec2<f32>(pixel) - f32(FAR_RATE / 2u)) / f32(FAR_RATE);
    let base = vec2<i32>(floor(coords));
    let f = fract(coords);
    let dimensions = vec2<i32>(textureDimensions(coarse_texture));
    var energy = vec3<f32>(0.0);
    var total = 0.0;
    let camera = view_buffer[u32(frame_info.view_index)].view_position.xyz;
    let tolerance = max(0.005,0.002 * length(receiver.position - camera));
    for (var i = 0u; i < 4u; i++) {
        let offset = vec2<i32>(i32(i & 1u),i32(i >> 1u));
        let index = clamp(base + offset,vec2<i32>(0),dimensions - 1);
        let sample = textureLoad(coarse_texture,index,0);
        if sample.w <= 0.0 {continue;}
        let p = far_sample_pixel(index,size);
        let n = textureLoad(normal_texture,p,0);
        if dot(safe_normalize(n.xyz),receiver.normal) < 0.98 {continue;}
        let depth = textureLoad(depth_texture,p,0).r;
        let other = visibility_reconstruct_corrected_position(coord_to_uv(p,size),depth,textureLoad(motion_texture,p,0).z,u32(frame_info.view_index));
        let delta = other - receiver.position;
        if abs(dot(delta,receiver.geometric)) > tolerance {continue;}
        let w = vec2<f32>(1.0) - abs(vec2<f32>(offset) - f);
        energy += sample.rgb * w.x * w.y;
        total += w.x * w.y;
    }
    // Low-support reconstruction is not a valid geometric estimate at silhouettes.
    let components = abs(receiver.normal);
    let slope = min(components.x,min(components.y,components.z)) <= 0.0001 && max(components.x,max(components.y,components.z)) < 0.999;
    if total >= 0.5 && (receiver.planar || slope || total >= 0.95) {return energy / total;}
    return far_evaluate(receiver,count);
}
#endif
@compute @workgroup_size(8,8)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let dims = textureDimensions(output_texture);
    if any(id.xy >= dims) {return;}
    let count = rtgi_far_list_word(0u);
    if count == 0u || count > RTGI_FAR_LIST_CAP {textureStore(output_texture,vec2<i32>(id.xy),vec4<f32>(0.0));return;}
    bvh_stack_lane = lane;
    let size = params.resolution;
#if RTGI_FAR_RESOLVE
    let pixel = vec2<i32>(id.xy);
#else
    let pixel=far_sample_pixel(vec2<i32>(id.xy),size);
#endif
    let receiver=far_receiver(pixel,size);
    if !receiver.valid {textureStore(output_texture,vec2<i32>(id.xy),vec4<f32>(0.0));return;}
#if RTGI_FAR_RESOLVE
    let energy=far_reconstruct(pixel,size,receiver,count);
#else
    let energy=far_evaluate(receiver,count);
#endif
    textureStore(output_texture,vec2<i32>(id.xy),vec4<f32>(energy,1.0));
}
