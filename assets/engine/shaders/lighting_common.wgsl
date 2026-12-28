// ------------------------------------------------------------------------------------
// Data Structures
// ------------------------------------------------------------------------------------ 
struct Light {
    position: vec4<f32>,
    direction: vec4<f32>,
    color: vec4<f32>,
    light_type: f32,
    intensity: f32,
    radius: f32,
    attenuation: f32,
    outer_angle: f32,
    shadow_casting: f32,
    activated: f32,
    view_index: f32,
    shadow_index: f32,
    shadow_clipmaps: f32,
    is_primary_sun: f32,
    shadows_dirty: f32,
};

struct DenseLightsHeader {
    light_count: u32,
    shadow_casting_light_count: u32,
    _pad0: u32,
    _pad1: u32,
};

struct DenseLightsBuffer {
    header: DenseLightsHeader,
    lights: array<Light>,
};

struct DenseLightsHeaderA {
    light_count: atomic<u32>,
    shadow_casting_light_count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

struct DenseLightsBufferA {
    header: DenseLightsHeaderA,
    lights: array<Light>,
};

struct EmissiveLight {
    position_radius: vec4<f32>,      // xyz = world centroid, w = equivalent radius
    normal_area: vec4<f32>,          // xyz = world normal, w = triangle area
    radiance_weight: vec4<f32>,      // rgb = emissive radiance estimate, w = sampling weight (luminance * area)
    triangle: vec4<u32>,             // entity row and three global vertex indices
};

struct EmissiveLightsHeader {
    light_count: u32,
    _pad0: u32, // quantized total sampling weight (sum(w) * EMISSIVE_WEIGHT_QUANTIZATION)
    _pad1: u32, // quantized max sampling weight (max(w) * EMISSIVE_WEIGHT_QUANTIZATION)
    _pad2: u32, // conservative any-emissive-material flag for compaction
};

struct EmissiveLightsBuffer {
    header: EmissiveLightsHeader,
    lights: array<EmissiveLight>,
};

struct EmissiveLightsHeaderA {
    light_count: atomic<u32>,
    _pad0: atomic<u32>, // quantized total sampling weight
    _pad1: atomic<u32>, // quantized max sampling weight
    _pad2: u32, // conservative any-emissive-material flag for compaction
};

struct EmissiveLightsBufferA {
    header: EmissiveLightsHeaderA,
    lights: array<EmissiveLight>,
};

const EMISSIVE_WEIGHT_QUANTIZATION = 1024.0;
const EMISSIVE_WEIGHT_QUANTIZATION_INV = 1.0 / EMISSIVE_WEIGHT_QUANTIZATION;
const EMISSIVE_WEIGHTED_SAMPLE_ATTEMPTS: u32 = 4u;

fn emitted_radiance(albedo: vec3<f32>, emission: f32) -> vec3<f32> {
    return albedo * emission;
}

fn emissive_sampling_weight(radiance: vec3<f32>, area: f32) -> f32 {
    return luminance(radiance) * area;
}

fn emissive_projected_area(light: EmissiveLight, direction: vec3<f32>, distance_sq: f32) -> f32 {
    let facing = max(dot(light.normal_area.xyz, -direction), 0.0);
    return facing * light.normal_area.w / max(distance_sq, 1e-6);
}

// ------------------------------------------------------------------------------------
// Light Helpers
// ------------------------------------------------------------------------------------
const SLOPE_SCALE_BIAS: f32 = 0.00001;
fn get_light_dir(light: Light, fragment_pos: vec3<f32>) -> vec3<f32> {
    if light.light_type == 0.0 {
        return safe_normalize(light.position.xyz);
    }
    return safe_normalize(light.position.xyz - fragment_pos);
}

fn get_light_attenuation(light: Light, fragment_pos: vec3<f32>) -> f32 {
    if light.light_type == 0.0 {
        return 1.0;
    }
    let light_vec = light.position.xyz - fragment_pos;
    let distance_sq = dot(light_vec, light_vec);
    let attenuation = compute_distance_attenuation(distance_sq, light.radius);
    if light.light_type == 2.0 {
        let cos_theta = dot(-safe_normalize(light_vec), safe_normalize(light.direction.xyz));
        return attenuation * compute_spot_angle_attenuation(cos_theta, cos(light.direction.w), cos(light.outer_angle));
    }
    return attenuation;
}

// ------------------------------------------------------------------------------------
// Microfacet Distribution
// ------------------------------------------------------------------------------------
fn alpha_from_roughness(roughness: f32) -> f32 {
    let clamped = clamp(roughness, 0.02, 1.0);
    return clamped * clamped;
}

fn d_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let noh = saturate(n_dot_h);
    let a = noh * alpha;
    let k = alpha / max(1e-12, (1.0 - noh * noh) + a * a);
    return k * k * (1.0 / PI);
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let alpha = alpha_from_roughness(roughness);
    let alpha2 = alpha * alpha;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / ((1.0 - xi.y) + alpha2 * xi.y));
    let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

    let h = vec3<f32>(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        cos_theta
    );

    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);

    let sample_vec = tangent * h.x + bitangent * h.y + n * h.z;
    return normalize(sample_vec);
}

// ------------------------------------------------------------------------------------
// Visibility
// ------------------------------------------------------------------------------------
fn v_smith_ggx_height_correlated(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let a2 = roughness * roughness;
    let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / (ggx_v + ggx_l);
}

fn v_smith_ggx_height_correlated_fast(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return 0.5 / mix(2.0 * n_dot_l * n_dot_v, n_dot_l + n_dot_v, roughness);
}

// ------------------------------------------------------------------------------------
// Fresnel
// ------------------------------------------------------------------------------------
fn f_schlick_scalar(f0: f32, f90: f32, v_dot_h: f32) -> f32 {
    let one_minus_voh = 1.0 - v_dot_h;
    let one_minus_voh_2 = one_minus_voh * one_minus_voh;
    return f0 + (f90 - f0) * one_minus_voh_2 * one_minus_voh_2 * one_minus_voh;
}

fn f_schlick_vec3(f0: vec3<f32>, f90: f32, v_dot_h: f32) -> vec3<f32> {
    let one_minus_voh = 1.0 - v_dot_h;
    let one_minus_voh_2 = one_minus_voh * one_minus_voh;
    return f0 + (f90 - f0) * one_minus_voh_2 * one_minus_voh_2 * one_minus_voh;
}

fn f_schlick_roughness(n_dot_v: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);
}

// ------------------------------------------------------------------------------------
// Diffuse
// ------------------------------------------------------------------------------------
fn fd_lambert() -> f32 {
    return 1.0 / PI;
}

// ------------------------------------------------------------------------------------
// Clear Coat
// ------------------------------------------------------------------------------------
fn v_kelemen(l_dot_h: f32) -> f32 {
    return clamp(0.25 / (l_dot_h * l_dot_h), 0.0, 1.0);
}

// ------------------------------------------------------------------------------------
// Normal Mapping
// ------------------------------------------------------------------------------------
fn get_normal_from_normal_map(normal_map: texture_2d<f32>, uv: vec2<f32>, tbn_matrix: mat3x3<f32>) -> vec3<f32> {
    let tangent_normal = normalize(textureSample(normal_map, global_sampler, uv).xyz * 2.0 - 1.0);
    return tbn_matrix * tangent_normal;
}

// ------------------------------------------------------------------------------------
// Attenuation Helpers
// ------------------------------------------------------------------------------------
fn compute_distance_attenuation(distance_squared: f32, radius: f32) -> f32 {
    let ratio = distance_squared / max(radius * radius, 1e-8);
    let window = select(1.0, saturate(1.0 - ratio * ratio), radius > 0.0);
    return window * window / max(distance_squared, 0.01);
}

fn compute_spot_angle_attenuation(cos_theta: f32, cos_inner: f32, cos_outer: f32) -> f32 {
    // Smooth Hermite blend between inner and outer cone.
    let scale = 1.0 / max(cos_inner - cos_outer, 0.0001);
    let att = clamp((cos_theta - cos_outer) * scale, 0.0, 1.0);
    return att * att;
}

// ------------------------------------------------------------------------------------
// PDF Sampling 
// ------------------------------------------------------------------------------------
fn uniform_hemisphere_pdf() -> f32 {
    return 1.0 / (2.0 * PI);
}

fn cosine_hemisphere_pdf(normal: vec3<f32>, sample_dir: vec3<f32>) -> f32 {
    return max(dot(normal, sample_dir), 0.0) / PI;
}

fn ggx_pdf(normal: vec3<f32>, view_dir: vec3<f32>, sample_dir: vec3<f32>, roughness: f32) -> f32 {
    let n_dot_l = dot(normal, sample_dir);
    if n_dot_l <= 0.0 {
        return 0.0;
    }

    let h = safe_normalize(view_dir + sample_dir);
    let v_dot_h = dot(view_dir, h);
    if v_dot_h <= 0.0 {
        return 0.0;
    }

    let n_dot_h = saturate(dot(normal, h));
    let alpha = alpha_from_roughness(roughness);
    let d = d_ggx(n_dot_h, alpha);
    return d * n_dot_h / (4.0 * v_dot_h);
}

// https://www.pbr-book.org/3ed-2018/Monte_Carlo_Integration/2D_Sampling_with_Multidimensional_Transformations#UniformlySamplingaHemisphere
fn sample_uniform_hemisphere(normal: vec3<f32>, r1: f32, r2: f32) -> vec3<f32> {
    let cos_theta = sqrt(1.0 - r2);
    let phi = 2.0 * PI * r1;
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let x = sin_theta * cos(phi);
    let y = sin_theta * sin(phi);
    let z = cos_theta;
    return orthonormalize(normal) * vec3<f32>(x, y, z);
}

fn sample_ggx(n: vec3<f32>, roughness: f32, r1: f32, r2: f32) -> vec3<f32> {
    let alpha = alpha_from_roughness(roughness);
    let alpha2 = alpha * alpha;

    let phi = 2.0 * PI * r1;
    let cos_theta = sqrt((1.0 - r2) / ((1.0 - r2) + alpha2 * r2));
    let sin_theta = sqrt(1.0 - cos_theta * cos_theta);

    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = normalize(cross(n, tangent));

    let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

// ------------------------------------------------------------------------------------
// Lighting
// ------------------------------------------------------------------------------------

fn calculate_blinn_phong(
    light: Light,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    fragment_pos: vec3<f32>,
    albedo: vec3<f32>,
    shininess: f32,
    ambient: vec3<f32>,
    shadow_factor: f32,
) -> vec3<f32> {
    // Attenuation
    let attenuation = get_light_attenuation(light, fragment_pos);

    // Ambient
    let ambient_color = albedo * ambient;

    // Diffuse
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    let diffuse_color = light.color.rgb * albedo * n_dot_l;

    // Specular
    let halfway = safe_normalize(light_dir + view_dir);
    let n_dot_h = max(dot(normal, halfway), 0.0);
    let specular = pow(n_dot_h, shininess);
    let specular_color = light.color.rgb * specular;

    // Final color
    let final_color = ambient_color + (diffuse_color + specular_color) * light.intensity * attenuation * (1.0 - shadow_factor);

    return final_color;
}

// ------------------------------------------------------------------------------------
// BRDF (Physically Based, Energy Conserving, Clear Coat Layering, AO-correct)
// ------------------------------------------------------------------------------------
fn compute_specular_occlusion(ao: f32, n_dot_v: f32, roughness: f32) -> f32 {
    let exponent = exp2(-16.0 * roughness - 1.0);
    return clamp(pow(n_dot_v + ao, exponent) - 1.0 + ao, 0.0, 1.0);
}

// The 14-bit payload spans finite positive half values starting at 1 (ordinary lit surface).
struct MaterialLayers {
    coat: f32,
    coat_alpha: f32,
    anisotropy: f32,
    sheen: f32,
    transmission: f32,
    film_nm: f32,
};

fn layer_bits(tag: f32) -> u32 {
    return pack2x16float(vec2<f32>(max(tag, 1.0), 0.0)) - 0x3c00u;
}

fn decode_layers(bits: u32) -> MaterialLayers {
    let coat_r = max(0.089, f32((bits >> 3u) & 7u) / 7.0);
    return MaterialLayers(f32(bits & 7u) / 7.0, coat_r * coat_r,
        f32((bits >> 6u) & 3u) / 3.0, f32((bits >> 8u) & 3u) / 3.0,
        f32((bits >> 10u) & 3u) / 3.0, f32((bits >> 12u) & 3u) * 200.0);
}

struct PbrSurface {
    layers: MaterialLayers,
    diffuse: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    alpha: f32,
    nv: f32,
    smith_view: f32,
    compensation: vec3<f32>,
    reflected: vec3<f32>,
};

// Rational fit to the hemispherical integral of correlated GGX with unit Fresnel.
fn ggx_albedo(nv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let v2 = nv * nv;
    let av = alpha * nv;
    let loss = av * (alpha * (1.023 - 0.174 * alpha) + 0.024 * nv - 0.15 * av);
    let scale = a2 * (1.0 - 0.764 * alpha + 1.252 * nv) + v2 * (1.0 - 0.128 * nv - 1.13 * alpha) - 0.208 * av;
    return clamp(1.0 - loss / max(scale, 1e-8), 0.3, 1.0);
}

// Fade each derivative independently across creases and relative depth breaks.
fn specular_variance(delta: vec3<f32>, depth_delta: f32, depth_scale: f32) -> f32 {
    let squared = dot(delta, delta);
    let continuity = 1.0 - smoothstep(0.01 * depth_scale, 0.03 * depth_scale, abs(depth_delta));
    return squared * continuity * (1.0 - smoothstep(0.12, 0.4, squared));
}

// Only widen the direct GGX lobe. Keep the authored energy split for GI and SSR.
fn filter_direct_specular(surface: PbrSurface, variance: f32) -> PbrSurface {
    var s = surface;
    let alpha = max(s.alpha, 0.089 * 0.089);
    let a2 = saturate(alpha * alpha + min(0.3 * variance, 0.18));
    s.alpha = sqrt(a2);
    s.smith_view = sqrt(s.nv * s.nv * (1.0 - a2) + a2);
    return s;
}

fn prepare_surface(albedo: vec3<f32>, smra: vec4<f32>, nv: f32, bits: u32) -> PbrSurface {
    var s: PbrSurface;
    s.layers = decode_layers(bits);
    s.nv = saturate(nv);
    s.roughness = saturate(smra.g);
    s.alpha = alpha_from_roughness(s.roughness);
    let a2 = s.alpha * s.alpha;
    s.smith_view = sqrt(s.nv * s.nv * (1.0 - a2) + a2);
    let metallic = saturate(smra.b);
    s.diffuse = albedo * (1.0 - metallic);
    s.f0 = saturate(mix(vec3<f32>(0.16 * smra.r * smra.r), albedo, metallic));
    if s.layers.film_nm > 0.0 {
        let optical_path = 3.0 * s.layers.film_nm * sqrt(1.0 - (1.0 - s.nv * s.nv) / 2.25);
        let phase = 2.0 * PI * optical_path / vec3<f32>(650.0, 510.0, 475.0);
        s.f0 = saturate(s.f0 + 0.4 * sqrt(s.f0) * (1.0 - s.f0) * cos(phase));
    }
    let energy = ggx_albedo(s.nv, s.alpha);
    s.compensation = 1.0 + s.f0 * (1.0 / energy - 1.0);
    let fit = s.roughness * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let grazing = min(fit.x * fit.x, exp2(-9.28 * s.nv)) * fit.x + fit.y;
    let bias = saturate(1.04 * grazing + fit.w);
    s.reflected = saturate((s.f0 * energy + (1.0 - s.f0) * bias) * s.compensation);
    return s;
}

fn fd_burley(nv: f32, nl: f32, lh: f32, roughness: f32) -> f32 {
    let fd90 = 0.5 + 2.0 * roughness * lh * lh;
    return f_schlick_scalar(1.0, fd90, nl) * f_schlick_scalar(1.0, fd90, nv) / PI;
}

// Anisotropic GGX distribution and correlated masking in the same local frame.
fn anisotropic_dv(s: PbrSurface, normal: vec3<f32>, view: vec3<f32>, light: vec3<f32>, h: vec3<f32>, nl: f32) -> f32 {
    let basis = transpose(orthonormalize(normal));
    let aspect = sqrt(1.0 - 0.9 * s.layers.anisotropy);
    let axes = vec3<f32>(s.alpha / aspect, s.alpha * aspect, 1.0);
    let scaled_h = (basis * h) / axes;
    let denom = dot(scaled_h, scaled_h);
    let d = 1.0 / (PI * axes.x * axes.y * denom * denom);
    let visibility = 0.5 / (nl * length((basis * view) * axes) + s.nv * length((basis * light) * axes));
    return d * visibility;
}

struct SurfaceLobes {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
};

// Includes the projected cosine. Thin transmission uses back lighting, not refraction.
fn evaluate_lobes(s: PbrSurface, normal: vec3<f32>, view: vec3<f32>, light: vec3<f32>) -> SurfaceLobes {
    if s.nv <= 0.0 { return SurfaceLobes(); }
    let nl = dot(normal, light);
    if nl <= 0.0 {
        return SurfaceLobes(s.diffuse * (1.0 - s.reflected) * s.layers.transmission * (-nl / PI), vec3<f32>(0.0));
    }
    let h = safe_normalize(light + view);
    let nh = saturate(dot(normal, h));
    let lh = saturate(dot(light, h));
    let f = f_schlick_vec3(s.f0, 1.0, lh);
    var dv: f32;
    if s.layers.anisotropy > 0.0 {
        dv = anisotropic_dv(s, normal, view, light, h, nl);
    } else {
        let a2 = s.alpha * s.alpha;
        let smith_light = sqrt(nl * nl * (1.0 - a2) + a2);
        dv = d_ggx(nh, s.alpha) * 0.5 / (nl * s.smith_view + s.nv * smith_light);
    }
    var diffuse = s.diffuse * (1.0 - s.layers.transmission) * (1.0 - f) * fd_burley(s.nv, nl, lh, s.roughness);
    var specular = dv * f * s.compensation;
    if s.layers.sheen > 0.0 {
        let inv_r = 1.0 / max(s.roughness, 0.1);
        let charlie = (2.0 + inv_r) * pow(max(1.0 - nh * nh, 0.0), 0.5 * inv_r) / (2.0 * PI);
        let visibility = 0.25 / (nl + s.nv - nl * s.nv);
        diffuse = diffuse * 1.0 - 0.25 * s.layers.sheen;
        specular = specular * (1.0 - 0.25 * s.layers.sheen) + s.diffuse * s.layers.sheen * charlie * visibility;
    }
    if s.layers.coat > 0.0 {
        let fc = s.layers.coat * f_schlick_scalar(0.04, 1.0, lh);
        let coat = d_ggx(nh, s.layers.coat_alpha) * v_smith_ggx_height_correlated(s.nv, nl, s.layers.coat_alpha);
        diffuse = diffuse * 1.0 - fc;
        specular = specular * (1.0 - fc) + fc * coat;
    }
    return SurfaceLobes(diffuse * nl, specular * nl);
}

fn evaluate_surface(s: PbrSurface, normal: vec3<f32>, view: vec3<f32>, light: vec3<f32>) -> vec3<f32> {
    let lobes = evaluate_lobes(s, normal, view, light);
    return lobes.diffuse + lobes.specular;
}

// Sample the reflected GGX and cosine lobes, reserving part of the cosine proposal for back lighting.
fn sample_surface(s: PbrSurface, n: vec3<f32>, view: vec3<f32>, xi: vec3<f32>) -> vec4<f32> {
    let spec_prob = clamp(luminance(s.reflected) + 0.04 * s.layers.coat, 0.02, 0.98);
    let back_prob = (1.0 - spec_prob) * s.layers.transmission;
    var direction: vec3<f32>;
    if xi.z < spec_prob {
        let h = sample_ggx(n, s.roughness, xi.x, xi.y);
        direction = reflect(-view, h);
        if dot(direction, n) <= 0.0 {
            return vec4<f32>(n, 0.0);
        }
    } else {
        direction = sample_uniform_hemisphere(n, xi.x, xi.y);
        if xi.z < spec_prob + back_prob {
            return vec4<f32>(-direction, back_prob * cosine_hemisphere_pdf(n, direction));
        }
    }
    let pdf = spec_prob * ggx_pdf(n, view, direction, s.roughness) + (1.0 - spec_prob - back_prob) * cosine_hemisphere_pdf(n, direction);
    return vec4<f32>(direction, pdf);
}
