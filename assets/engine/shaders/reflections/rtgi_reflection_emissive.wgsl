#define BVH_TINY_GROUP
#define BVH_ANY_WITNESS
#include "common.wgsl"
#include "acceleration_common.wgsl"
#include "acceleration/bvh_ray_traversal.wgsl"
#include "gi/rtgi_ray.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "gi/src_far_probe_common.wgsl"
#include "reflections/ssr_common.wgsl"

@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read> tlas_bvh2_bounds: array<AABB>;
@group(1) @binding(3) var<uniform> tlas_bvh_info: BVHInfo;
@group(1) @binding(4) var<storage,read> blas_bvh2_nodes: array<AABB>;
@group(1) @binding(5) var<storage,read> blas_directory: array<MeshDirectoryEntry>;
@group(1) @binding(6) var<storage,read> compact_transforms: array<RayInstanceTransform>;
@group(1) @binding(7) var<storage,read> index_buffer: array<u32>;
@group(1) @binding(8) var<storage,read> entity_index_lookup: array<u32>;
@group(1) @binding(9) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(10) var depth_texture: texture_2d<f32>;
@group(1) @binding(11) var normal_texture: texture_2d<f32>;
@group(1) @binding(12) var motion_texture: texture_2d<f32>;
@group(1) @binding(13) var albedo_texture: texture_2d<f32>;
@group(1) @binding(14) var smra_texture: texture_2d<f32>;
#if REFLECTION_EMISSIVE_COARSE
@group(1) @binding(15) var output_texture: texture_storage_2d<rgba32uint,write>;
@group(1) @binding(16) var rc_indices: texture_2d<u32>;
@group(1) @binding(17) var rc_witnesses: texture_2d<u32>;
#else
@group(1) @binding(15) var reflection_texture: texture_2d<f32>;
@group(1) @binding(16) var coarse_texture: texture_2d<u32>;
@group(1) @binding(17) var output_texture: texture_storage_2d<rgba16float,write>;
#endif

#include "reflections/rtgi_reflection_emissive_common.wgsl"

const SOURCE_STRATA = 4u;
const SOURCE_RATE = 12u;
const SOURCE_ALL = 65535u;

struct ReflectionSource {
    corners: array<vec3<f32>,4>,
    light: EmissiveLight,
    quad: bool,
    owner: bool,
    support: f32,
};

fn reflection_list_word(word: u32) -> u32 {
    let record = ray_work[rtgi_far_list_base(arrayLength(&ray_work)) + (word >> 3u)];
    return select(record.a[word & 3u],record.b[word & 3u],(word & 4u) != 0u);
}

fn reflection_source_owner(slot: u32, partner: u32) -> bool {
    if partner == INVALID_IDX {return true;}
    let base = rtgi_far_pair_base(arrayLength(&ray_work));
    return rtgi_far_identity_before(ray_work[base + slot].b,ray_work[base + partner].b);
}

fn reflection_source(slot: u32, position: vec3<f32>, light: EmissiveLight, partner: u32, roughness: f32) -> ReflectionSource {
    let vertices = reflection_far_vertices(slot,position);
    if partner == INVALID_IDX {
        return ReflectionSource(array<vec3<f32>,4>(vertices[0],vertices[1],vertices[2],vec3<f32>(0.0)),light,false,true,reflection_far_weight(vertices,roughness,params.max_ray_length));
    }
    let base = rtgi_far_pair_base(arrayLength(&ray_work));
    let pair = ray_work[base + slot];
    let owner = rtgi_far_identity_before(light.triangle,ray_work[base + partner].b);
    let other = reflection_far_vertices(partner,position);
    let map = pair.a.y;
    return ReflectionSource(array<vec3<f32>,4>(vertices[map & 3u],vertices[(map >> 2u) & 3u],other[(map >> 6u) & 3u],vertices[(map >> 4u) & 3u]),light,true,owner,min(reflection_far_weight_range(vertices,roughness,params.max_ray_length,REFLECTION_SOURCE_MIN_ROUGHNESS,0.16),reflection_far_weight_range(other,roughness,params.max_ray_length,REFLECTION_SOURCE_MIN_ROUGHNESS,0.16)));
}

// Bound GGX radiance by the nearest point of its half-vector cone, the
// emitter's conservative bounding sphere, and its actual surface area.
fn reflection_source_bound(source: ReflectionSource, normal: vec3<f32>, view: vec3<f32>, roughness: f32) -> f32 {
    let c = source.corners;
    var center = (c[0] + c[1] + c[2]) / 3.0;
    if source.quad {center = (c[0] + c[1] + c[2] + c[3]) * 0.25;}
    let d = length(center);
    var radius = max(max(length(c[0] - center),length(c[1] - center)),length(c[2] - center));
    if source.quad {radius = max(radius,length(c[3] - center));}
    if d <= radius + 1e-5 {return 1e10;}
    let cone_cos = sqrt(max(0.0,1.0 - (radius / d) * (radius / d)));
    let cone_chord = sqrt(max(0.0,2.0 * (1.0 - cone_cos)));
    let mirror = reflect(-view,normal);
    let separation = max(0.0,length(center / d - mirror) - cone_chord);
    let nh = saturate(1.0 - separation * separation * 0.125);
    let alpha = alpha_from_roughness(roughness);
    let D = d_ggx(nh,alpha);
    let nv = max(dot(normal,view),0.0);
    let smith = sqrt(nv * nv * (1.0 - alpha * alpha) + alpha * alpha);
    var area = source.light.normal_area.w;
    if source.quad {area = 0.5 * (length(cross(c[1] - c[0],c[2] - c[0])) + length(cross(c[2] - c[0],c[3] - c[0])));}
    let power = max(max(source.light.radiance_weight.r,source.light.radiance_weight.g),source.light.radiance_weight.b);
    // prepare_surface caps compensation at 1/ggx_albedo, which is >= 0.3.
    return power * area * (D * (0.5 / 0.3)) / max(smith * (d - radius) * (d - radius),1e-8);
}

// A source's bounding cone limits both the closest half-vector and maximum
// incident Fresnel/visibility. This bounds the discarded *integrated* energy,
// not the peak sample radiance, so distant tails do not cause fireflies.
fn reflection_material_bound(source: ReflectionSource, normal: vec3<f32>, view: vec3<f32>, surface: PbrSurface) -> f32 {
    let c = source.corners;
    var center = (c[0] + c[1] + c[2]) / 3.0;
    if source.quad {center = (c[0] + c[1] + c[2] + c[3]) * 0.25;}
    let d = length(center);
    var radius = max(length(c[0] - center),max(length(c[1] - center),length(c[2] - center)));
    if source.quad {radius = max(radius,length(c[3] - center));}
    if d <= radius + 1e-5 {return 1e10;}
    let u = center / d;
    let sine = clamp(radius / d,0.0,1.0);
    let cosine = sqrt(max(0.0,1.0 - sine * sine));
    let mirror = reflect(-view,normal);
    let separation = max(0.0,length(u - mirror) - sqrt(max(0.0,2.0 * (1.0 - cosine))));
    let nh = saturate(1.0 - separation * separation * 0.125);
    let vn = clamp(dot(view,u),-1.0,1.0);
    let min_vl = select(vn * cosine - sqrt(max(0.0,1.0 - vn * vn)) * sine,-1.0,vn <= -cosine);
    let min_lh = sqrt(max(0.0,0.5 * (1.0 + min_vl)));
    let cn = clamp(dot(normal,u),-1.0,1.0);
    let nl = saturate(select(cn * cosine + sqrt(max(0.0,1.0 - cn * cn)) * sine,1.0,cn >= cosine));
    let a2 = surface.alpha * surface.alpha;
    let smith_light = sqrt(nl * nl * (1.0 - a2) + a2);
    let visibility = 0.5 * nl / max(nl * surface.smith_view + surface.nv * smith_light,1e-8);
    let peak = f_schlick_vec3(surface.f0,1.0,min_lh) * surface.compensation * source.light.radiance_weight.rgb;
    var area = source.light.normal_area.w;
    if source.quad {area = 0.5 * (length(cross(c[1] - c[0],c[2] - c[0])) + length(cross(c[2] - c[0],c[3] - c[0])));}
    return max(max(peak.r,peak.g),peak.b) * d_ggx(nh,surface.alpha) * visibility * area / max((d - radius) * (d - radius),1e-8);
}

fn reflection_source_point(source: ReflectionSource, sample: u32) -> vec4<f32> {
    let x = sample & 3u;
    let y = sample >> 2u;
    let rows = array<u32,4>(0xa50eu,0x0f78u,0xbc27u,0x1e59u);
    let code = (rows[y] >> (x * 4u)) & 15u;
    let sub = vec2<u32>(code & 3u,code >> 2u);
    let uv = (vec2<f32>(f32(x),f32(y)) + (vec2<f32>(sub) + 0.5) * 0.25) / f32(SOURCE_STRATA);
    return reflection_source_uv(source,uv);
}

fn reflection_source_uv(source: ReflectionSource, uv: vec2<f32>) -> vec4<f32> {
    if source.quad {
        let c = source.corners;
        let delta = mix(mix(c[0],c[1],uv.x),mix(c[3],c[2],uv.x),uv.y);
        let area = length(cross(mix(c[1] - c[0],c[2] - c[3],uv.y),mix(c[3] - c[0],c[2] - c[1],uv.x)));
        return vec4<f32>(delta,area);
    }
    let su = sqrt(uv.x);
    let c = source.corners;
    return vec4<f32>(c[0] * (1.0 - su) + c[1] * (su * (1.0 - uv.y)) + c[2] * (su * uv.y),source.light.normal_area.w);
}

var<private> blocker: mat3x3<f32>;
var<private> blocker_valid: bool;

fn reflection_blocker_proves_hit(delta: vec3<f32>) -> bool {
    if !blocker_valid {return false;}
    let n = cross(blocker[1] - blocker[0],blocker[2] - blocker[0]);
    let denom = dot(n,delta);
    if abs(denom) <= 1e-10 {return false;}
    let t = dot(n,blocker[0]) / denom;
    if t <= 0.00001 || t >= 0.9998 {return false;}
    let p = delta * t;
    let margin = dot(n,n) * 0.00001;
    return min(dot(cross(blocker[1] - blocker[0],p - blocker[0]),n),
        min(dot(cross(blocker[2] - blocker[1],p - blocker[1]),n),
        dot(cross(blocker[0] - blocker[2],p - blocker[2]),n))) > margin;
}

// Conservative reuse of an actual BVH witness: only skip a traversal if the
// same opaque triangle strictly intersects the new segment before the emitter.
fn reflection_visible(position: vec3<f32>, delta: vec3<f32>) -> bool {
    if reflection_blocker_proves_hit(delta) {return false;}
    let distance = length(delta);
    var ray = rtgi_ray(position,delta / max(distance,1e-5),distance * 0.9999);
    if !trace_ray_any(&ray) {return true;}
    let transform = compact_transforms[bvh_any_witness_entity];
    let ids = bvh_any_witness_vertices;
    blocker = mat3x3<f32>(
        transform_local_point_from_instance(transform,vertex_position(vertex_buffer[ids.x])) - position,
        transform_local_point_from_instance(transform,vertex_position(vertex_buffer[ids.y])) - position,
        transform_local_point_from_instance(transform,vertex_position(vertex_buffer[ids.z])) - position
    );
    blocker_valid = true;
    return false;
}

fn reflection_source_coord(cell: vec2<i32>, size: vec2<u32>) -> vec2<i32> {
    return min(cell * i32(SOURCE_RATE) + i32(SOURCE_RATE / 2u),vec2<i32>(size) - 1);
}

struct ReflectionReceiver {
    position: vec3<f32>,
    origin: vec3<f32>,
    normal: vec3<f32>,
    geometric: vec3<f32>,
    planar: bool,
    valid: bool,
};

fn reflection_receiver(pixel: vec2<i32>, size: vec2<u32>) -> ReflectionReceiver {
    let depth = textureLoad(depth_texture,pixel,0).r;
    let n = textureLoad(normal_texture,pixel,0).xyz;
    if depth >= 1.0 || dot(n,n) <= 1e-5 {return ReflectionReceiver();}
    let view_index = u32(frame_info.view_index);
    let correction = textureLoad(motion_texture,pixel,0).z;
    let position = visibility_reconstruct_corrected_position(coord_to_uv(pixel,size),depth,correction,view_index);
    let normal = safe_normalize(n);
    let albedo = textureLoad(albedo_texture,pixel,0);
    let geo = src_receiver(pixel,size,normal,depth,position,depth_texture,motion_texture);
    let origin = rtgi_origin(position,geo.normal,correction) + geo.normal * max(-albedo.a,0.0);
    return ReflectionReceiver(position,origin,normal,geo.normal,geo.planar,true);
}

#if REFLECTION_EMISSIVE_COARSE
var<workgroup> tile_receiver: ReflectionReceiver;
var<workgroup> tile_demand: u32;
var<workgroup> tile_valid: atomic<u32>;
var<workgroup> tile_max_roughness: f32;
var<workgroup> tile_sources: array<ReflectionSource,2>;
var<workgroup> tile_enabled: array<u32,2>;
var<workgroup> tile_masks: array<atomic<u32>,16>;
var<workgroup> tile_rc_bases: array<vec2<i32>,4>;
var<workgroup> tile_rc_headers: array<vec4<u32>,4>;
var<workgroup> tile_rc_count: u32;
var<workgroup> tile_witnesses: array<vec4<u32>,4>;

fn tile_seed_gather(pixel: vec2<i32>) {
    tile_rc_count = 0u;
    let dims = textureDimensions(rc_indices);
    let cell = clamp(pixel / 4,vec2<i32>(0),vec2<i32>(dims / vec2<u32>(3u,1u)) - 1);
    let ids = textureLoad(rc_indices,vec2<i32>(cell.x * 3 + 2,cell.y),0);
    for (var k = 0u; k < 4u; k++) {
        if ids[k] == INVALID_IDX {continue;}
        let coord = src_far_witness_coord(ids[k],0u);
        let h = textureLoad(rc_witnesses,coord,0);
        if h.x == 0u {continue;}
        tile_rc_bases[tile_rc_count] = coord;tile_rc_headers[tile_rc_count] = h;tile_rc_count++;
    }
}
// Explicit byte decoding avoids cross-byte carry or signed multiplication
// assumptions. The bounded probe header stores at most twelve witnesses.
fn reflection_source_tag_mask(header: vec4<u32>, slot: u32, partner: u32) -> u32 {
    var mask = 0u;
    for (var i = 0u; i < min(header.x, SRC_FAR_PROBE_WITNESSES); i++) {
        let tag = (header[1u + (i >> 2u)] >> ((i & 3u) * 8u)) & 255u;
        if tag == slot || tag == partner || tag == 255u {
            mask   |= 1u << i;
        }
    }
    return mask;
}

// Same-frame upper SRC observations carry exact opaque triangle identities.
// Reuse a bounded pair of hints; a miss is never evidence of clear visibility.
fn tile_seed_source(slot: u32, which: u32) {
    tile_witnesses[which * 2u] = vec4<u32>(INVALID_IDX);
    tile_witnesses[which * 2u + 1u] = vec4<u32>(INVALID_IDX);
    let partner = reflection_far_partner(slot);
    var found = 0u;var previous = vec4<u32>(INVALID_IDX);
    for (var k = 0u; k < tile_rc_count && found < 2u; k++) {
        let h = tile_rc_headers[k];
        var pending = reflection_source_tag_mask(h,slot,partner);
        while pending != 0u && found < 2u {
            let j = firstTrailingBit(pending);pending     &= pending - 1u;
            let witness = textureLoad(rc_witnesses,tile_rc_bases[k] + vec2<i32>(i32(j + 1u),0),0);
            if all(witness == previous) {continue;}
            tile_witnesses[which * 2u + found] = witness;previous = witness;found++;
        }
    }
}
fn tile_seed_occluded(ray: ptr<function,Ray>, which: u32) -> bool {
    for (var k = 0u; k < 2u; k++) {
        let witness = tile_witnesses[which * 2u + k];
        if witness.x == INVALID_IDX {continue;}
        var local = bvh_build_local_ray(ray,witness.x);
        // Deliberately the same local-space determinant and endpoint tests as
        // the ordinary BLAS kernel, including nonuniform instance scaling.
        if intersect_triangle_any(&local,vertex_position(vertex_buffer[witness.y]),vertex_position(vertex_buffer[witness.z]),vertex_position(vertex_buffer[witness.w])) {return true;}
    }
    return false;
}
@compute @workgroup_size(32)
fn cs(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(depth_texture);
    let dims = textureDimensions(output_texture);
    let count = reflection_far_count();
    if id.x * 7u >= dims.x || id.y >= dims.y || count == 0u {return;}
    bvh_stack_lane = lane;
    let cell = vec2<i32>(id.xy);
    let pixel = reflection_source_coord(cell,size);
    if lane < 16u {atomicStore(&tile_masks[lane],0u);}
    if lane == 0u {
        atomicStore(&tile_valid,0u);
        var max_roughness = 0.0;
        let receiver = reflection_receiver(pixel,size);
        tile_receiver = receiver;
        var demanded = count > 30u;
        if !demanded {
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    let tap = clamp(pixel + vec2<i32>(x,y) * i32(SOURCE_RATE / 2u),vec2<i32>(0),vec2<i32>(size) - 1);
                    let material = textureLoad(smra_texture,tap,0);
                    let eligible = material.g > REFLECTION_SOURCE_MIN_ROUGHNESS && material.g < 0.7 && max(material.r,material.b) > 0.001;
                    demanded = demanded || eligible;
                    if eligible {max_roughness = max(max_roughness,material.g);}
                }
            }
        }
        tile_demand = u32(receiver.valid && demanded);
        tile_max_roughness = max_roughness;
        if tile_demand != 0u {tile_seed_gather(pixel);}
    }
    workgroupBarrier();
    let demanded = workgroupUniformLoad(&tile_demand);
    if demanded != 0u {
        let receiver = tile_receiver;
        let source_lane = lane >> 4u;
        let j = lane & 15u;
        for (var base = 0u; base < count; base     += 2u) {
            let i = base + source_lane;
            if j == 0u {
                tile_enabled[source_lane] = 0u;
                if i < count {
                    let partner = reflection_far_partner(i);
                    if reflection_source_owner(i,partner) {
                        let light = emitters.lights[reflection_list_word(i + 1u)];
                        let facing = dot(light.normal_area.xyz,light.position_radius.xyz - receiver.origin);
                        if facing >= 5.0 {atomicOr(&tile_valid,1u << i);}
                        if facing < 0.0 {
                            let source = reflection_source(i,receiver.origin,light,partner,0.699);
                            tile_sources[source_lane] = source;
                            let c = source.corners;let n = receiver.geometric;
                            let above = !receiver.planar || max(max(dot(n,c[0]),dot(n,c[1])),max(dot(n,c[2]),dot(n,c[3]))) >= 0.0;
                            let view = safe_normalize(view_buffer[u32(frame_info.view_index)].view_position.xyz - receiver.position);
                            let r = tile_max_roughness;
                            let small = r > 0.0 && r < 0.22 && reflection_source_bound(source,receiver.normal,view,r) < 0.00025;
                            tile_enabled[source_lane] = u32(above && !small && source.support > 0.0);
                            if tile_enabled[source_lane] != 0u {
                                atomicOr(&tile_valid,1u << i);
                                tile_seed_source(i,source_lane);
                            }
                        }
                    }
                }
            }
            workgroupBarrier();
            if tile_enabled[source_lane] != 0u {
                let source = tile_sources[source_lane];
                let delta = reflection_source_point(source,j).xyz;
                let distance = length(delta);
                var ray = rtgi_ray(receiver.origin,delta / max(distance,1e-5),distance * 0.9999);
                if !tile_seed_occluded(&ray,source_lane) && !trace_ray_any(&ray) {atomicOr(&tile_masks[i >> 1u],1u << (j + (i & 1u) * 16u));}
            }
            workgroupBarrier();
        }
    }
    if lane == 4u {
        var visible_sources = 0u;
        for (var i = 0u; i < count; i++) {
            let mask = (atomicLoad(&tile_masks[i >> 1u]) >> ((i & 1u) * 16u)) & SOURCE_ALL;
            if mask != 0u {visible_sources     |= 1u << i;}
        }
        textureStore(output_texture,vec2<i32>(cell.x * 7 + 4,cell.y),vec4<u32>(atomicLoad(&tile_valid),visible_sources,0u,0u));
    }
    if lane == 5u {
        textureStore(output_texture,vec2<i32>(cell.x * 7 + 5,cell.y),vec4<u32>(bitcast<vec3<u32>>(tile_receiver.position),u32(tile_receiver.valid)));
        textureStore(output_texture,vec2<i32>(cell.x * 7 + 6,cell.y),bitcast<vec4<u32>>(textureLoad(normal_texture,pixel,0)));
    }
    if lane < 4u {
        let i = lane * 4u;
        textureStore(output_texture,vec2<i32>(cell.x * 7 + i32(lane),cell.y),vec4<u32>(atomicLoad(&tile_masks[i]),atomicLoad(&tile_masks[i + 1u]),atomicLoad(&tile_masks[i + 2u]),atomicLoad(&tile_masks[i + 3u])));
    }
}

#else
fn reflection_brdf_weight(source: ReflectionSource, point: vec4<f32>, receiver: ReflectionReceiver, surface: PbrSurface, view: vec3<f32>) -> vec3<f32> {
    let distance_sq = dot(point.xyz,point.xyz);
    let direction = point.xyz * inverseSqrt(max(distance_sq,1e-8));
    let facing = max(-dot(source.light.normal_area.xyz,direction),0.0);
    if facing <= 0.0 || dot(receiver.normal,direction) <= 0.0 || dot(receiver.geometric,direction) <= 0.0 {return vec3<f32>(0.0);}
    if surface.layers.anisotropy == 0.0 && surface.layers.sheen == 0.0 && surface.layers.coat == 0.0 {
        let nl = dot(receiver.normal,direction);
        if surface.nv <= 0.0 {return vec3<f32>(0.0);}
        let h = safe_normalize(direction + view);
        let nh = saturate(dot(receiver.normal,h));let lh = saturate(dot(direction,h));
        let a2 = surface.alpha * surface.alpha;
        let smith_light = sqrt(nl * nl * (1.0 - a2) + a2);
        let dv = d_ggx(nh,surface.alpha) * 0.5 / (nl * surface.smith_view + surface.nv * smith_light);
        return (dv * f_schlick_vec3(surface.f0,1.0,lh) * surface.compensation) * nl * (point.w * facing / max(distance_sq,1e-8));
    }
    return evaluate_lobes(surface,receiver.normal,view,direction).specular * (point.w * facing / max(distance_sq,1e-8));
}

// Stretch the GGX half-vector distribution into its cosine domain. The
// projected angular boundary then integrates probability mass, rather than
// hoping that a handful of area samples happen to hit a narrow specular lobe.
fn reflection_stretched_half(delta: vec3<f32>, normal: vec3<f32>, view: vec3<f32>, alpha: f32) -> vec3<f32> {
    let half_vector = safe_normalize(safe_normalize(delta) + view);
    return safe_normalize(half_vector + normal * ((alpha - 1.0) * dot(normal,half_vector)));
}

// For isotropic GGX, the NDF factor cancels exactly against the reflection
// PDF. Evaluate the remaining masking and Fresnel factor without a second
// NDF evaluation or dividing two tiny tail values.
fn reflection_lobe_throughput(surface: PbrSurface, normal: vec3<f32>, view: vec3<f32>, direction: vec3<f32>) -> vec3<f32> {
    let nl = dot(normal,direction);
    if nl <= 0.0 || surface.nv <= 0.0 {return vec3<f32>(0.0);}
    let h = safe_normalize(view + direction);
    let nh = saturate(dot(normal,h));
    let lh = saturate(dot(direction,h));
    let a2 = surface.alpha * surface.alpha;
    let smith_light = sqrt(nl * nl * (1.0 - a2) + a2);
    let denominator = max(nh * (nl * surface.smith_view + surface.nv * smith_light),1e-8);
    return f_schlick_vec3(surface.f0,1.0,lh) * surface.compensation * (2.0 * lh * nl / denominator);
}

fn reflection_edge_integral(a: vec3<f32>, b: vec3<f32>, n: vec3<f32>) -> f32 {
    let axis = cross(a,b);
    return dot(n,axis) * rtgi_spherical_edge_factor(dot(a,b),dot(axis,axis));
}
fn reflection_quad_above(c: array<vec3<f32>,4>, receiver: ReflectionReceiver, surface: PbrSurface, view: vec3<f32>) -> vec3<f32> {
    let n = receiver.normal;let alpha = surface.alpha;
    let a = reflection_stretched_half(c[0],n,view,alpha);
    let b = reflection_stretched_half(c[1],n,view,alpha);
    let d = reflection_stretched_half(c[2],n,view,alpha);
    let e = reflection_stretched_half(c[3],n,view,alpha);
    let ab = reflection_stretched_half(mix(c[0],c[1],0.5),n,view,alpha);
    let bd = reflection_stretched_half(mix(c[1],c[2],0.5),n,view,alpha);
    let de = reflection_stretched_half(mix(c[2],c[3],0.5),n,view,alpha);
    let ea = reflection_stretched_half(mix(c[3],c[0],0.5),n,view,alpha);
    let projected = reflection_edge_integral(a,ab,n) + reflection_edge_integral(ab,b,n) + reflection_edge_integral(b,bd,n) + reflection_edge_integral(bd,d,n) + reflection_edge_integral(d,de,n) + reflection_edge_integral(de,e,n) + reflection_edge_integral(e,ea,n) + reflection_edge_integral(ea,a,n);
    let mass = saturate(abs(projected) * (0.5 / PI));
    if mass <= 1e-8 {return vec3<f32>(0.0);}
    let center = safe_normalize(c[0] + c[1] + c[2] + c[3]);
    return mass * mix(reflection_lobe_throughput(surface,n,view,center),reflection_lobe_throughput(surface,n,view,reflect(-view,n)),saturate(mass * 10.0));
}
fn reflection_quad_lobe(corners: array<vec3<f32>,4>, receiver: ReflectionReceiver, surface: PbrSurface, view: vec3<f32>) -> vec3<f32> {
    let c = corners;let n0 = receiver.normal;let n1 = receiver.geometric;
    if min(min(dot(n0,c[0]),dot(n0,c[1])),min(dot(n0,c[2]),dot(n0,c[3]))) >= 0.0 && min(min(dot(n1,c[0]),dot(n1,c[1])),min(dot(n1,c[2]),dot(n1,c[3]))) >= 0.0 {return reflection_quad_above(c,receiver,surface,view);}
    var polygon = array<vec3<f32>,8>(corners[0],corners[1],corners[2],corners[3],vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0));
    var count = 4u;
    // Clip the physical source polygon to both geometry and shading horizons.
    for (var k = 0u; k < 2u; k++) {
        let n = select(receiver.normal,receiver.geometric,k != 0u);
        var fully_above = true;
        for (var j = 0u; j < count; j++) {fully_above = fully_above && dot(n,polygon[j]) >= 0.0;}
        if fully_above {continue;}
        if count == 0u {return vec3<f32>(0.0);}
        var clipped: array<vec3<f32>,8>;
        var size = 0u;
        for (var j = 0u; j < count; j++) {
            let a = polygon[j];
            let b = polygon[(j + 1u) % count];
            let da = dot(n,a);let db = dot(n,b);
            if da >= 0.0 && size < 8u {clipped[size] = a;size++;}
            let crosses = (da >= 0.0) != (db >= 0.0);
            if crosses && size < 8u {clipped[size] = mix(a,b,da / (da - db));size++;}
        }
        polygon = clipped;count = size;
    }
    if count < 3u {return vec3<f32>(0.0);}
    var projected = 0.0;
    var center = vec3<f32>(0.0);
    let n = receiver.normal;
    var a = reflection_stretched_half(polygon[0],n,view,surface.alpha);
    for (var j = 0u; j < count; j++) {
        let p = polygon[j];
        let q = polygon[(j + 1u) % count];
        center       += p;
        let mid = reflection_stretched_half(mix(p,q,0.5),n,view,surface.alpha);
        let b = reflection_stretched_half(q,n,view,surface.alpha);
        let c0 = cross(a,mid);let c1 = cross(mid,b);
        let l0 = dot(c0,c0);let l1 = dot(c1,c1);
        projected       += dot(n,c0) * rtgi_spherical_edge_factor(dot(a,mid),l0);
        projected       += dot(n,c1) * rtgi_spherical_edge_factor(dot(mid,b),l1);
        a = b;
    }
    let mass = saturate(abs(projected) * (0.5 / PI));
    if mass <= 1e-8 {return vec3<f32>(0.0);}
    let center_dir = safe_normalize(center);
    let mirror_dir = reflect(-view,n);
    let center_weight = reflection_lobe_throughput(surface,n,view,center_dir);
    let mirror_weight = reflection_lobe_throughput(surface,n,view,mirror_dir);
    return mass * mix(center_weight,mirror_weight,saturate(mass * 10.0));
}

fn reflection_quad_region(source: ReflectionSource, lo: vec2<f32>, hi: vec2<f32>) -> array<vec3<f32>,4> {
    return array<vec3<f32>,4>(
        reflection_source_uv(source,lo).xyz,
        reflection_source_uv(source,vec2<f32>(hi.x,lo.y)).xyz,
        reflection_source_uv(source,hi).xyz,
        reflection_source_uv(source,vec2<f32>(lo.x,hi.y)).xyz
    );
}



fn reflection_source_radiance(receiver: ReflectionReceiver, pixel: vec2<i32>, size: vec2<u32>, surface: PbrSurface, view: vec3<f32>, count: u32) -> vec3<f32> {
    let coarse_size = vec2<i32>(i32(textureDimensions(coarse_texture).x / 7u),i32(textureDimensions(coarse_texture).y));
    let grid = (vec2<f32>(pixel) - f32(SOURCE_RATE / 2u)) / f32(SOURCE_RATE);
    let base = vec2<i32>(floor(grid));
    var cells = array<vec2<i32>,4>();
    var weights = vec4<f32>(0.0);
    var valid_masks = vec4<u32>(0u);
    var common_valid = 0xffffffffu;
    var any_active = 0u;
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let corner = vec2<i32>(i32(i & 1u),i32(i >> 1u));
        let cell = clamp(base + corner,vec2<i32>(0),coarse_size - 1);
        let info = textureLoad(coarse_texture,vec2<i32>(cell.x * 7 + 4,cell.y),0);
        let valid = info.x;
        if valid == 0u {continue;}
        let tap_normal = bitcast<vec4<f32>>(textureLoad(coarse_texture,vec2<i32>(cell.x * 7 + 6,cell.y),0)).xyz;
        if dot(receiver.geometric,tap_normal) < 0.8 {continue;}
        let tap_point = textureLoad(coarse_texture,vec2<i32>(cell.x * 7 + 5,cell.y),0);
        if tap_point.w == 0u {continue;}
        let tap_position = bitcast<vec3<f32>>(tap_point.xyz);
        if abs(dot(receiver.geometric,tap_position - receiver.position)) > 0.01 || distance(tap_position,receiver.position) > 2.0 {continue;}
        let kernel = 1.0 - abs(fract(grid) - vec2<f32>(corner));
        cells[i] = cell;
        valid_masks[i] = valid;
        weights[i] = kernel.x * kernel.y;
        if weights[i] > 0.0 {common_valid       &= valid;any_active       |= info.y;}
        total       += weights[i];
    }
    let geometry_support = total >= 0.15;
    let possible_sources = select(0xffffffffu,~common_valid | any_active,geometry_support);
    var sum = vec3<f32>(0.0);
    var pending = possible_sources & (0xffffffffu >> (32u - count));
    while pending != 0u {
        let i = firstTrailingBit(pending);pending     &= pending - 1u;
        let partner = reflection_far_partner(i);
        if !reflection_source_owner(i,partner) {continue;}
        let light = emitters.lights[reflection_list_word(i + 1u)];
        if dot(light.normal_area.xyz,light.position_radius.xyz - receiver.origin) >= 0.0 {continue;}
        let source = reflection_source(i,receiver.origin,light,partner,surface.roughness);
        let support = source.support;
        if support <= 0.0 {continue;}
        if surface.layers.coat == 0.0 && surface.layers.sheen == 0.0 && surface.layers.anisotropy == 0.0 && reflection_material_bound(source,receiver.normal,view,surface) * support * (1.0 - smoothstep(0.5,0.7,surface.roughness)) < 0.001 / f32(max(count,1u)) {continue;}
        let source_weights_raw = weights * vec4<f32>((valid_masks & vec4<u32>(1u << i)) != vec4<u32>(0u));
        let source_total = dot(source_weights_raw,vec4<f32>(1.0));
        let source_weights = source_weights_raw / max(source_total,1e-6);
        let has_support = geometry_support && source_total >= 0.15;
        var masks = vec4<u32>(0u);
        if has_support {
            for (var k = 0u; k < 4u; k++) {
                if source_weights[k] <= 0.0 {continue;}
                let cell = cells[k];
                let data = textureLoad(coarse_texture,vec2<i32>(cell.x * 7 + i32(i >> 3u),cell.y),0);
                masks[k] = (data[(i >> 1u) & 3u] >> ((i & 1u) * 16u)) & SOURCE_ALL;
            }
            if all(masks == vec4<u32>(0u)) {continue;}
        }
        let layer = surface.layers;
        let analytic = source.quad && layer.anisotropy == 0.0 && layer.coat == 0.0 && layer.sheen == 0.0 && surface.roughness < 0.32;
        if analytic {
            if !has_support {
                var mask = 0u;
                for (var j = 0u; j < 16u; j++) {
                    if reflection_visible(receiver.origin,reflection_source_point(source,j).xyz) {mask       |= 1u << j;}
                }
                masks = vec4<u32>(mask);
            }
            let analytic_weights = select(vec4<f32>(1.0,0.0,0.0,0.0),source_weights,has_support);
            let coverage = dot(analytic_weights,vec4<f32>(countOneBits(masks))) / 16.0;
            var value = vec3<f32>(0.0);
            if coverage >= 0.99999 {
                value = reflection_quad_lobe(source.corners,receiver,surface,view);
            } else if coverage > 0.0 {
                let groups = array<u32,4>(0x33u,0xccu,0x3300u,0xcc00u);
                for (var j = 0u; j < 4u; j++) {
                    let visibility = dot(analytic_weights,vec4<f32>(countOneBits(masks & vec4<u32>(groups[j])))) * 0.25;
                    if visibility <= 0.0 {continue;}
                    let lo = vec2<f32>(f32(j & 1u),f32(j >> 1u)) * 0.5;
                    value       += reflection_quad_lobe(reflection_quad_region(source,lo,lo + 0.5),receiver,surface,view) * visibility;
                }
            }
            sum       += value * source.light.radiance_weight.rgb * support;
            continue;
        }

        let low_rate = smoothstep(0.30,0.36,surface.roughness) * f32(has_support);
        var integral = vec3<f32>(0.0);
        if low_rate < 1.0 {
            for (var j = 0u; j < 16u; j++) {
                let bit = 1u << j;
                let visibility = dot(source_weights,vec4<f32>((masks & vec4<u32>(bit)) != vec4<u32>(0u)));
                if has_support && visibility <= 0.0 {continue;}
                let point = reflection_source_point(source,j);
                let weight = reflection_brdf_weight(source,point,receiver,surface,view);
                if luminance(weight * source.light.radiance_weight.rgb * support) <= 1e-7 {continue;}
                if has_support {integral         += weight * visibility;} else if reflection_visible(receiver.origin,point.xyz) {integral         += weight;}
            }
            integral         *= (1.0 - low_rate) / 16.0;
        }
        if low_rate > 0.0 {
            let groups = array<u32,4>(0x33u,0xccu,0x3300u,0xcc00u);
            for (var j = 0u; j < 4u; j++) {
                let visibility = dot(source_weights,vec4<f32>(countOneBits(masks & vec4<u32>(groups[j])))) * 0.25;
                if visibility <= 0.0 {continue;}
                let uv = vec2<f32>(f32(j & 1u),f32(j >> 1u)) * 0.577350269 + 0.2113248654;
                let point = reflection_source_uv(source,uv);
                integral         += reflection_brdf_weight(source,point,receiver,surface,view) * (visibility * low_rate * 0.25);
            }
        }
        sum         += integral * source.light.radiance_weight.rgb * support;
    }
    return sum * (1.0 - smoothstep(0.5,0.7,surface.roughness));
}

@compute @workgroup_size(8,4)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let size = textureDimensions(output_texture);
    if any(id.xy >= size) {return;}
    let pixel = vec2<i32>(id.xy);
    let residual = textureLoad(reflection_texture,pixel,0);
    let count = reflection_far_count();
    let smra = textureLoad(smra_texture,pixel,0);
    let n = textureLoad(normal_texture,pixel,0);
    if count == 0u || smra.g <= REFLECTION_SOURCE_MIN_ROUGHNESS || ssr_strength(smra,n.xyz) == 0.0 || (smra.g <= 0.2 && layer_bits(n.w) != 0u) {
        textureStore(output_texture,pixel,residual);return;
    }

    bvh_stack_lane = lane;
    let receiver = reflection_receiver(pixel,size);
    if !receiver.valid || !ssr_far_receiver_supported(receiver.normal,receiver.planar) {textureStore(output_texture,pixel,residual);return;}
    blocker_valid = false;
    let view = safe_normalize(view_buffer[u32(frame_info.view_index)].view_position.xyz - receiver.position);
    let surface = prepare_surface(textureLoad(albedo_texture,pixel,0).rgb,smra,dot(receiver.normal,view),layer_bits(n.w));
    let direct = reflection_source_radiance(receiver,pixel,size,surface,view,count);
    textureStore(output_texture,pixel,vec4<f32>(residual.rgb + direct,residual.a));
}
#endif
