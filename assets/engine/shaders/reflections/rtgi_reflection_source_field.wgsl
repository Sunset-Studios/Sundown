#include "common.wgsl"
#include "gi/surface_cache_common.wgsl"
#include "gi/rtgi_emissive_common.wgsl"
#include "gi/src_common.wgsl"
#include "gi/src_receiver.wgsl"
#include "reflections/ssr_common.wgsl"
@group(1) @binding(0) var<uniform> params: SurfaceCacheParams;
@group(1) @binding(1) var<storage,read> ray_work: array<RTGIRayWork>;
@group(1) @binding(2) var<storage,read> emitters: EmissiveLightsBuffer;
@group(1) @binding(3) var depth_texture: texture_2d<f32>;
@group(1) @binding(4) var normal_texture: texture_2d<f32>;
@group(1) @binding(5) var motion_texture: texture_2d<f32>;
@group(1) @binding(6) var albedo_texture: texture_2d<f32>;
@group(1) @binding(7) var smra_texture: texture_2d<f32>;
@group(1) @binding(8) var reflection_texture: texture_2d<f32>;
@group(1) @binding(9) var<storage,read> hashmaps: array<SrcHashEntry>;
@group(1) @binding(10) var<storage,read> probes: array<SrcProbe>;
@group(1) @binding(11) var emitter_influence: texture_2d<u32>;
@group(1) @binding(12) var anchors: texture_2d<u32>;
@group(1) @binding(13) var source_field: texture_2d<u32>;
@group(1) @binding(14) var receiver_geometry: texture_2d<u32>;
@group(1) @binding(15) var<storage,read> chart_words: array<u32>;
@group(1) @binding(16) var output_texture: texture_storage_2d<rgba16float,write>;
#include "gi/src_lookup.wgsl"
#include "gi/src_emitter_refinement.wgsl"
#include "gi/src_source_common.wgsl"
#include "gi/rtgi_far_receiver_common.wgsl"
#include "gi/src_source_lookup.wgsl"
#include "reflections/rtgi_reflection_emissive_common.wgsl"
struct ReflectionSource {
    corners: array<vec3<f32>,4>,
    light: EmissiveLight,
    quad: bool,
    support: f32,
};

fn reflection_source(slot: u32, position: vec3<f32>, roughness: f32) -> ReflectionSource {
    let source = src_source_geometry(slot,position);
    let vertices = src_source_vertices(slot,position);
    var support = reflection_far_weight(vertices,roughness,params.max_ray_length);
    let quad = source.partner != INVALID_IDX;
    if quad {
        let other = src_source_vertices(source.partner,position);
        support = min(reflection_far_weight_range(vertices,roughness,params.max_ray_length,REFLECTION_SOURCE_MIN_ROUGHNESS,0.16),reflection_far_weight_range(other,roughness,params.max_ray_length,REFLECTION_SOURCE_MIN_ROUGHNESS,0.16));
    }
    return ReflectionSource(source.corners,source.light,quad,support);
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

fn reflection_source_uv(source: ReflectionSource, uv: vec2<f32>) -> vec4<f32> {
    return src_source_uv_point(SrcSource(source.corners,source.light,select(INVALID_IDX,0u,source.quad),true),uv);
}

fn reflection_source_point(source: ReflectionSource, sample: u32) -> vec4<f32> {
    return reflection_source_uv(source,src_source_uv(sample));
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
        center             += p;
        let mid = reflection_stretched_half(mix(p,q,0.5),n,view,surface.alpha);
        let b = reflection_stretched_half(q,n,view,surface.alpha);
        let c0 = cross(a,mid);let c1 = cross(mid,b);
        let l0 = dot(c0,c0);let l1 = dot(c1,c1);
        projected             += dot(n,c0) * rtgi_spherical_edge_factor(dot(a,mid),l0);
        projected             += dot(n,c1) * rtgi_spherical_edge_factor(dot(mid,b),l1);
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



fn reflection_source_radiance(receiver: ReflectionReceiver, surface: PbrSurface, view: vec3<f32>, count: u32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var rank = 0u; rank < src_source_owner_count(); rank++) {
        let i = src_source_owner_slot(rank);
        let light = emitters.lights[src_source_word(i + 1u)];
        if dot(light.normal_area.xyz,light.position_radius.xyz - receiver.origin) >= 0.0 {continue;}
        let source = reflection_source(i,receiver.origin,surface.roughness);
        let support = source.support;
        if support <= 0.0 {continue;}
        if surface.layers.coat == 0.0 && surface.layers.sheen == 0.0 && surface.layers.anisotropy == 0.0 && reflection_material_bound(source,receiver.normal,view,surface) * support * (1.0 - smoothstep(0.5,0.7,surface.roughness)) < 0.001 / f32(max(count,1u)) {continue;}
        let visible = source_resolve_visibility(rank);
        var quadrant = vec4<f32>(0.0);
        for (var j = 0u; j < 16u; j++) {
            let q = ((j & 3u) >> 1u) + ((j >> 3u) << 1u);quadrant[q]     += visible[j] * 0.25;
        }
        let coverage = dot(quadrant,vec4<f32>(0.25));
        if coverage <= 0.0 {continue;}
        let layer = surface.layers;
        let analytic = source.quad && layer.anisotropy == 0.0 && layer.coat == 0.0 && layer.sheen == 0.0 && surface.roughness < 0.32;
        if analytic {
            var value = vec3<f32>(0.0);
            if coverage >= 0.99999 {value = reflection_quad_lobe(source.corners,receiver,surface,view);} else {
                for (var j = 0u; j < 4u; j++) {
                    let v = quadrant[j];if v <= 0.0 {continue;}
                    let lo = vec2<f32>(f32(j & 1u),f32(j >> 1u)) * 0.5;
                    let finer = 1.0 - smoothstep(0.22,0.27,surface.roughness);
                    if finer > 0.0 && v < 0.99999 {
                        var detailed = vec3<f32>(0.0);
                        for (var sub = 0u; sub < 4u; sub++) {
                            let cell = vec2<u32>((j & 1u) * 2u + (sub & 1u),(j >> 1u) * 2u + (sub >> 1u));
                            let visibility = visible[cell.y * 4u + cell.x];
                            if visibility <= 0.0 {continue;}
                            let cell_lo = vec2<f32>(cell) * 0.25;
                            detailed     += reflection_quad_lobe(reflection_quad_region(source,cell_lo,cell_lo + 0.25),receiver,surface,view) * visibility;
                        }
                        value     += detailed * finer;
                        if finer < 1.0 {value     += reflection_quad_lobe(reflection_quad_region(source,lo,lo + 0.5),receiver,surface,view) * v * (1.0 - finer);}
                    } else {
                        value     += reflection_quad_lobe(reflection_quad_region(source,lo,lo + 0.5),receiver,surface,view) * v;
                    }
                }
            }
            sum     += value * source.light.radiance_weight.rgb * support;
            continue;
        }
        let low_rate = smoothstep(0.30,0.36,surface.roughness);
        var integral = vec3<f32>(0.0);
        if low_rate < 1.0 {
            for (var j = 0u; j < 16u; j++) {
                if visible[j] <= 0.0 {continue;}
                integral     += reflection_brdf_weight(source,reflection_source_point(source,j),receiver,surface,view) * visible[j];
            }
            integral     *= (1.0 - low_rate) / 16.0;
        }
        if low_rate > 0.0 {
            for (var j = 0u; j < 4u; j++) {
                if quadrant[j] <= 0.0 {continue;}
                let uv = vec2<f32>(f32(j & 1u),f32(j >> 1u)) * 0.577350269 + 0.2113248654;
                integral     += reflection_brdf_weight(source,reflection_source_uv(source,uv),receiver,surface,view) * quadrant[j] * low_rate * 0.25;
            }
        }
        sum     += integral * source.light.radiance_weight.rgb * support;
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

    let receiver = reflection_receiver(pixel,size);
    if !receiver.valid || !ssr_far_receiver_supported(receiver.normal,receiver.planar) {textureStore(output_texture,pixel,residual);return;}
    let view = safe_normalize(view_buffer[u32(frame_info.view_index)].view_position.xyz - receiver.position);
    let surface = prepare_surface(textureLoad(albedo_texture,pixel,0).rgb,smra,dot(receiver.normal,view),layer_bits(n.w));
    src_source_build_taps(pixel,size,far_receiver(pixel,size));
    let direct = reflection_source_radiance(receiver,surface,view,count);
    textureStore(output_texture,pixel,vec4<f32>(residual.rgb + direct,residual.a));
}
