// World-space Split Radiance Cascades constants, layouts, and math helpers.

const SRC_MAX_PROBES_0: u32 = 65536u;
const SRC_MAX_PROBES_1: u32 = 16384u;
const SRC_MAX_PROBES_2: u32 = 4096u;
const SRC_MAX_PROBES_3: u32 = 2048u;
const SRC_GUIDED_OFFSET = SRC_MAX_PROBES_0 * 16u;

const SRC_PROBE_OFFSET_0: u32 = 0u;
const SRC_PROBE_OFFSET_1: u32 = 65536u;
const SRC_PROBE_OFFSET_2: u32 = 81920u;
const SRC_PROBE_OFFSET_3: u32 = 86016u;

const SRC_HASH_SIZE_0: u32 = 262144u;
const SRC_HASH_SIZE_1: u32 = 65536u;
const SRC_HASH_SIZE_2: u32 = 16384u;
const SRC_HASH_SIZE_3: u32 = 8192u;

const SRC_HASH_OFFSET_0: u32 = 0u;
const SRC_HASH_OFFSET_1: u32 = 262144u;
const SRC_HASH_OFFSET_2: u32 = 327680u;
const SRC_HASH_OFFSET_3: u32 = 344064u;

const SRC_HASH_PROBES: u32 = 32u;
const SRC_BASE_SPACING: f32 = 0.075;
const SRC_LOD0_DIST: f32 = 6.0;
const SRC_T0_RATIO: f32 = 1.6;
const SRC_MAX_LOD: u32 = 15u;
const SRC_LOD_MASK: u32 = 0xfu;
const SRC_FACE_LOD_MASK = 0x7fu;
const SRC_LAYER_BIT = 0x80u;
const SRC_LAYER_ALIGNMENT = 0.99999;
const SRC_RADIANCE_SCALE: f32 = 1024.0;
const SRC_RADIANCE_INV_SCALE: f32 = 1.0 / SRC_RADIANCE_SCALE;
const SRC_MAX_SLOT_SAMPLES: u32 = 2048u;
// Largest half-float below the fixed-point overflow boundary at full occupancy.
const SRC_MAX_RADIANCE: f32 = 2047.0;
const SRC_ATLAS_COLS: u32 = 256u;
const SRC_ATLAS_WIDTH: f32 = 2048.0;
const SRC_ATLAS_HEIGHT: f32 = 2048.0;

struct SrcStageParams {
    level: u32,
    dirs: u32,
    _pad0: u32,
    _pad1: u32,
};

struct SrcHashEntryAtomic {
    tag: atomic<u32>,
    probe_index: atomic<u32>,
};

struct SrcHashEntry {
    tag: u32,
    probe_index: u32,
};

struct SrcProbe {
    grid: vec3<i32>,
    lod: u32,
};

struct SrcCounterAtomic {
    probe_count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    thread_dispatch_x: atomic<u32>,
    thread_dispatch_y: u32,
    thread_dispatch_z: u32,
    _pad3: u32,
    probe_dispatch_x: atomic<u32>,
    probe_dispatch_y: u32,
    probe_dispatch_z: u32,
    _pad4: u32,
};

struct SrcCounter {
    probe_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    thread_dispatch_x: u32,
    thread_dispatch_y: u32,
    thread_dispatch_z: u32,
    _pad3: u32,
    probe_dispatch_x: u32,
    probe_dispatch_y: u32,
    probe_dispatch_z: u32,
    _pad4: u32,
};

struct SrcSlotAtomic {
    r: atomic<u32>,
    g: atomic<u32>,
    b: atomic<u32>,
    beta_count: atomic<u32>,
};

struct SrcLod {
    base: u32,
    blend: f32,
};

struct SrcReceiver {
    normal: vec3<f32>,
    planar: bool,
};

// Sparse trilinear gather: a child center lies one quarter parent cell from its parent.
const SRC_PARENT_TAPS = 8u;

fn src_parent_offset(grid: vec3<i32>, lane: u32) -> vec3<i32> {
    let side = (grid & vec3<i32>(1)) * 2 - vec3<i32>(1);
    return side * vec3<i32>(i32(lane & 1u), i32((lane >> 1u) & 1u), i32(lane >> 2u));
}

fn src_parent_weight(offset: vec3<i32>) -> f32 {
    let weights = vec3<i32>(3) - 2 * abs(offset);
    return f32(weights.x * weights.y * weights.z);
}

// Visit opposite corners of each tile together, alternating diagonals every frame.
fn src_sample_pixel(x: u32, y: u32, frame: u32) -> vec2<i32> {
    let phase = frame ^ y ^ hash(x + (y >> 1u) * 0x9e3779b9u);
    return vec2<i32>(i32(x * 2u + (phase & 1u)), i32(y));
}

fn src_ray_pixel(index: u32, width: u32) -> vec2<i32> {
    let stride = (width + 1u) >> 1u;
    return src_sample_pixel(index % stride, index / stride, u32(frame_info.frame_index));
}

fn src_max_probes(level: u32) -> u32 {
    if level == 0u {
        return SRC_MAX_PROBES_0;
    }
    if level == 1u {
        return SRC_MAX_PROBES_1;
    }
    if level == 2u {
        return SRC_MAX_PROBES_2;
    }
    return SRC_MAX_PROBES_3;
}

fn src_probe_offset(level: u32) -> u32 {
    if level == 0u {
        return SRC_PROBE_OFFSET_0;
    }
    if level == 1u {
        return SRC_PROBE_OFFSET_1;
    }
    if level == 2u {
        return SRC_PROBE_OFFSET_2;
    }
    return SRC_PROBE_OFFSET_3;
}

fn src_hash_size(level: u32) -> u32 {
    if level == 0u {
        return SRC_HASH_SIZE_0;
    }
    if level == 1u {
        return SRC_HASH_SIZE_1;
    }
    if level == 2u {
        return SRC_HASH_SIZE_2;
    }
    return SRC_HASH_SIZE_3;
}

fn src_hash_offset(level: u32) -> u32 {
    if level == 0u {
        return SRC_HASH_OFFSET_0;
    }
    if level == 1u {
        return SRC_HASH_OFFSET_1;
    }
    if level == 2u {
        return SRC_HASH_OFFSET_2;
    }
    return SRC_HASH_OFFSET_3;
}

fn src_spacing(level: u32, lod: u32) -> f32 {
    return SRC_BASE_SPACING * exp2(f32(level + lod));
}

// Perspective pixel width at the receiver's axial depth and projected surface cosine.
fn src_pixel_footprint(relative: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let view = view_buffer[u32(frame_info.view_index)];
    let depth = abs(dot(relative, view.view_direction.xyz));
    let span = 2.0 * depth / (frame_info.resolution.y * abs(view.projection_matrix[1].y));
    let incidence = abs(dot(normal, relative)) / max(depth, 1e-5);
    return vec2<f32>(span, max(incidence, 0.025));
}

// Keep layered creases on the same footprint as their planar interiors.
// Otherwise the last pixel row pools only its own sparse checkerboard rays.
fn src_select_lod(position: vec3<f32>, receiver: SrcReceiver) -> SrcLod {
    let view = view_buffer[u32(frame_info.view_index)];
    let relative = position - view.view_position.xyz;
    let delta = abs(relative);
    let dist = max(delta.x, max(delta.y, delta.z));
    var ratio = dist / SRC_LOD0_DIST;
    let magnitude = abs(receiver.normal);
    let layered = max(magnitude.x, max(magnitude.y, magnitude.z)) >= SRC_LAYER_ALIGNMENT;
    if abs(view.projection_matrix[3][3]) < 0.5 && (receiver.planar || layered) {
        let footprint = src_pixel_footprint(relative, receiver.normal);
        let pixel_span = mix(8.0, 6.0, smoothstep(0.25, 0.6, footprint.y));
        let min_spacing = pixel_span * footprint.x * inverseSqrt(footprint.y);
        ratio = max(ratio, min(min_spacing / SRC_BASE_SPACING, ratio * 4.0));
    }
    var lod = 0u;
    if ratio >= 1.0 {
        lod = min(u32(floor(log2(ratio))) + 1u, SRC_MAX_LOD);
    }
    let upper = exp2(f32(lod));
    let blend = select(0.0, saturate((ratio - 0.9 * upper) / (0.1 * upper)), lod < SRC_MAX_LOD);
    return SrcLod(lod, blend);
}

// Very rough conductors reflect a broad lobe that the irradiance atlas can
// approximate. Fade in as SSR cuts out at roughness 0.7. For unit F0, the
// single-scatter GGX integral at normal incidence reaches 1 - ln(2) at alpha 1.
fn src_indirect_weight(metallic: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.0, 1.0);
    let broad_reflection = smoothstep(0.5, 0.7, r) * (1.0 - 0.69314718 * r * r);
    return mix(1.0, broad_reflection, clamp(metallic, 0.0, 1.0));
}

// Keep visibility and radiance on the same receiving face through every merge.
fn src_receiver_key(lod: u32, normal: vec3<f32>) -> u32 {
    let magnitude = abs(normal);
    let axis = select(select(2u, 1u, magnitude.y >= magnitude.z), 0u, magnitude.x >= max(magnitude.y, magnitude.z));
    let face = 2u * axis + u32(normal[axis] < 0.0);
    return lod | (face << 4u);
}

// Split parallel planar layers inside C0 without subdividing the tangent grid.
// Slopes keep the face key so adjacent samples on a slope can still interpolate.
fn src_layer_key(lod: u32, normal: vec3<f32>, position: vec3<f32>) -> u32 {
    let key = src_receiver_key(lod, normal);
    let axis = key >> 5u;
    if abs(normal[axis]) < SRC_LAYER_ALIGNMENT {
        return key;
    }
    let layer = i32(round(position[axis] * (8.0 / src_spacing(0u, lod))));
    return key | SRC_LAYER_BIT | (bitcast<u32>(layer) << 8u);
}

// A planar layer owns one normal slice. Quantizing it before flooring keeps
// reconstruction error on a grid boundary from splitting every ray pool.
fn src_grid_position(position: vec3<f32>, spacing: f32, key: u32) -> vec3<f32> {
    var grid = position / spacing;
    let layered = (key & SRC_LAYER_BIT) != 0u;
    if layered {
        let axis = (key & SRC_FACE_LOD_MASK) >> 5u;
        grid[axis] = floor(round(grid[axis] * 8.0) * 0.125) + 0.5;
    }
    return grid;
}

fn src_probe_key_hash(grid: vec3<i32>, lod: u32) -> vec2<u32> {
    let gx = bitcast<u32>(grid.x);
    let gy = bitcast<u32>(grid.y);
    let gz = bitcast<u32>(grid.z);
    let h0 = hash(gx ^ hash(gy ^ hash(gz ^ hash(lod * 0x9e3779b9u + 0x7f4a7c15u))));
    let h1 = hash((gx * 0x27d4eb2du) ^ (gy * 0x165667b1u) ^ (gz * 0xd3a2646cu) ^ (lod * 0x85ebca6bu));
    return vec2<u32>(h0, h1 | 1u);
}

// Equal-area spherical decode for uniform R2 ray generation.
fn src_decode_sphere(uv: vec2<f32>) -> vec3<f32> {
    let phi = uv.x * (2.0 * PI);
    let y = 2.0 * uv.y - 1.0;
    let r = sqrt(max(0.0, 1.0 - y * y));
    return vec3<f32>(r * cos(phi), y, r * sin(phi));
}

fn src_morton_expand(v_in: u32) -> u32 {
    var v = v_in & 0x3fu;
    v = (v | (v << 4u)) & 0x0f0fu;
    v = (v | (v << 2u)) & 0x3333u;
    v = (v | (v << 1u)) & 0x5555u;
    return v;
}

// Maps an octahedral [0, 1]^2 coordinate to a Morton-ordered cascade bin (4x4 .. 32x32).
fn src_dir_index(oct_uv: vec2<f32>, level: u32) -> u32 {
    let dim = 4u << level;
    let ix = min(u32(oct_uv.x * f32(dim)), dim - 1u);
    let iy = min(u32(oct_uv.y * f32(dim)), dim - 1u);
    return src_morton_expand(ix) | (src_morton_expand(iy) << 1u);
}

// Returns the [0, 1]^2 octahedral center of base-cascade direction bin d in 0..15.
fn src_c0_oct_uv(d: u32) -> vec2<f32> {
    let ix = (d & 1u) | ((d >> 1u) & 2u);
    let iy = ((d >> 1u) & 1u) | ((d >> 2u) & 2u);
    return (vec2<f32>(f32(ix), f32(iy)) + 0.5) * 0.25;
}

// Jacobian weight proportional to solid angle for an octahedral texel center.
fn src_oct_solid_angle(oct_uv: vec2<f32>) -> f32 {
    let f = oct_uv * 2.0 - 1.0;
    let z = 1.0 - abs(f.x) - abs(f.y);
    let xy = select(abs(f), vec2<f32>(1.0) - abs(f.yx), z < 0.0);
    let r2 = dot(xy, xy) + z * z;
    return 1.0 / (r2 * sqrt(r2));
}

// Interleaves 16-bit pixel coordinates so every aligned 2^k screen tile is a contiguous R2 range.
fn src_morton_2d_u16(x_in: u32, y_in: u32) -> u32 {
    var x = x_in & 0xffffu;
    var y = y_in & 0xffffu;
    x = (x | (x << 8u)) & 0x00ff00ffu;
    x = (x | (x << 4u)) & 0x0f0f0f0fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    y = (y | (y << 8u)) & 0x00ff00ffu;
    y = (y | (y << 4u)) & 0x0f0f0f0fu;
    y = (y | (y << 2u)) & 0x33333333u;
    y = (y | (y << 1u)) & 0x55555555u;
    return x | (y << 1u);
}

// Fixed-point R2 low-discrepancy sequence (Roberts 2018).
fn src_r2(index: u32) -> vec2<f32> {
    let x = index * 3242174889u + 2147483648u;
    let y = index * 2447445413u + 2147483648u;
    return vec2<f32>(f32(x), f32(y)) * (1.0 / 4294967296.0);
}

// Two steps advance R2 by (0.7543, 0.5708) mod 1, close to a single R2 step.
const SRC_FRAME_STRIDE = 7685310u;

// Keep Morton ordering within a probe, but scramble the phase between probes.
fn src_world_ray_index(position: vec3<f32>, normal: vec3<f32>, ds0: f32) -> u32 {
    let an = abs(normal);
    var p2: vec2<f32>;
    var depth_coord: f32;
    var axis: u32;
    if an.y >= an.x && an.y >= an.z {
        p2 = position.xz;
        depth_coord = position.y;
        axis = 0u;
    } else if an.x >= an.z {
        p2 = position.yz;
        depth_coord = position.x;
        axis = 1u;
    } else {
        p2 = position.xy;
        depth_coord = position.z;
        axis = 2u;
    }
    let sub = vec2<u32>(bitcast<vec2<u32>>(vec2<i32>(floor(p2 * (32.0 / ds0)))));
    let layer = bitcast<u32>(i32(round(depth_coord / (8.0 * ds0))));
    let morton = src_morton_2d_u16(sub.x, sub.y);
    let phase = hash((morton >> 10u) ^ hash(layer ^ (axis * 0x9e3779b9u)));
    return (morton & 1023u) + phase + u32(frame_info.frame_index) * SRC_FRAME_STRIDE;
}

// Hold one in four primary directions by world seed. The direction stays
// stable, but each ray still traces the current geometry every frame. The
// original animated index remains available to the independent light samplers.
fn src_primary_ray_index(animated_index: u32, frame: u32) -> u32 {
    let world_index = animated_index - frame * SRC_FRAME_STRIDE;
    let held = (hash(world_index ^ 0xc2b2ae35u) & 3u) == 0u;
    return select(animated_index, world_index, held);
}

// Deterministic outward world-space ray direction locked to the receiver's world surface.
fn src_world_ray_dir(position: vec3<f32>, normal: vec3<f32>, ds0: f32) -> vec3<f32> {
    let index = src_world_ray_index(position, normal, ds0);
    let primary_index = src_primary_ray_index(index, u32(frame_info.frame_index));
    var dir = src_decode_sphere(src_r2(primary_index));
    if dot(dir, normal) < 0.0 {
        dir = -dir;
    }
    return dir;
}
