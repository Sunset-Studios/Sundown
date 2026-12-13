// World-space Split Radiance Cascades constants, layouts, and math helpers.

const SRC_MAX_PROBES_0: u32 = 65536u;
const SRC_MAX_PROBES_1: u32 = 16384u;
const SRC_MAX_PROBES_2: u32 = 4096u;
const SRC_MAX_PROBES_3: u32 = 2048u;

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
const SRC_T0_RATIO: f32 = 1.13;
const SRC_MAX_LOD: u32 = 15u;
const SRC_RADIANCE_SCALE: f32 = 1024.0;
const SRC_RADIANCE_INV_SCALE: f32 = 1.0 / 1024.0;
const SRC_MAX_SLOT_SAMPLES: u32 = 2048u;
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

// Three parent taps per axis preserve the child center at +/- 1/4 of a parent cell.
const SRC_PARENT_TAPS = 27u;

fn src_parent_offset(lane: u32) -> vec3<i32> {
    return vec3<i32>(i32(lane % 3u), i32(lane / 3u % 3u), i32(lane / 9u)) - vec3<i32>(1);
}

fn src_parent_weight(grid: vec3<i32>, offset: vec3<i32>) -> f32 {
    let side = (grid & vec3<i32>(1)) * 2 - vec3<i32>(1);
    let weights = vec3<i32>(4) - 2 * abs(offset) + side * offset;
    return f32(weights.x * weights.y * weights.z);
}

// Trace and deposit the same checkerboard half; the last lane may be outside an odd width.
fn src_sample_pixel(x: u32, y: u32, frame: u32) -> vec2<i32> {
    return vec2<i32>(i32(x * 2u + ((y ^ frame) & 1u)), i32(y));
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

// Selects camera-distance LOD using Chebyshev distance to align shells with the probe grid.
fn src_select_lod(position: vec3<f32>) -> SrcLod {
    let cam = view_buffer[u32(frame_info.view_index)].view_position.xyz;
    let delta = abs(position - cam);
    let dist = max(delta.x, max(delta.y, delta.z));
    let ratio = dist / SRC_LOD0_DIST;
    var lod = 0u;
    if ratio >= 1.0 {
        lod = min(u32(floor(log2(ratio))) + 1u, SRC_MAX_LOD);
    }
    let upper = exp2(f32(lod));
    let blend = select(0.0, saturate((ratio - 0.9 * upper) / (0.1 * upper)), lod < SRC_MAX_LOD);
    return SrcLod(lod, blend);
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

// Reconstructs the triangle geometric normal from neighboring depth samples to avoid normal-map jitter.
fn src_geometric_normal(
    pixel: vec2<i32>,
    size: vec2<u32>,
    shading_normal: vec3<f32>,
    depth: f32,
    depth_tex: texture_2d<f32>,
) -> vec3<f32> {
    let view_idx = u32(frame_info.view_index);
    let px_l = max(pixel.x - 1, 0);
    let px_r = min(pixel.x + 1, i32(size.x) - 1);
    let py_u = max(pixel.y - 1, 0);
    let py_d = min(pixel.y + 1, i32(size.y) - 1);
    let dl = textureLoad(depth_tex, vec2<i32>(px_l, pixel.y), 0).r;
    let dr = textureLoad(depth_tex, vec2<i32>(px_r, pixel.y), 0).r;
    let du = textureLoad(depth_tex, vec2<i32>(pixel.x, py_u), 0).r;
    let dd = textureLoad(depth_tex, vec2<i32>(pixel.x, py_d), 0).r;
    let use_l = abs(dl - depth) < abs(dr - depth);
    let use_u = abs(du - depth) < abs(dd - depth);
    let dh = select(dr, dl, use_l);
    let dv = select(dd, du, use_u);
    if dh >= 1.0 || dv >= 1.0 {
        return shading_normal;
    }
    let p_c = reconstruct_world_position(coord_to_uv(pixel, size), depth, view_idx);
    let p_h = reconstruct_world_position(
        coord_to_uv(vec2<i32>(select(px_r, px_l, use_l), pixel.y), size),
        dh,
        view_idx
    );
    let p_v = reconstruct_world_position(
        coord_to_uv(vec2<i32>(pixel.x, select(py_d, py_u, use_u)), size),
        dv,
        view_idx
    );
    let gn = cross(p_h - p_c, p_v - p_c);
    let len2 = dot(gn, gn);
    if len2 <= 1e-12 {
        return shading_normal;
    }
    var n = gn * inverseSqrt(len2);
    if dot(n, shading_normal) < 0.0 {
        n = -n;
    }
    return n;
}

// Projects the unjittered pixel-center ray onto the receiver plane so TAA jitter does not shift ray hashes.
fn src_unjittered_position(pixel: vec2<i32>, size: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, ds0: f32) -> vec3<f32> {
    let view = view_buffer[u32(frame_info.view_index)];
    if abs(view.projection_matrix[3][3]) >= 0.5 {
        return position;
    }
    let jitter_ndc = -vec2<f32>(view.projection_matrix[2][0], view.projection_matrix[2][1]);
    let uv = coord_to_uv(pixel, size);
    let clip = vec4<f32>(uv.x * 2.0 - 1.0 + jitter_ndc.x, (1.0 - uv.y) * 2.0 - 1.0 + jitter_ndc.y, 0.5, 1.0);
    let world_pt = view.inverse_view_projection_matrix * clip;
    let ray_dir = world_pt.xyz / world_pt.w - view.view_position.xyz;
    let denom = dot(ray_dir, normal);
    if abs(denom) < 1e-4 {
        return position;
    }
    let t = dot(position - view.view_position.xyz, normal) / denom;
    let projected = view.view_position.xyz + ray_dir * t;
    if t <= 0.0 || length(projected - position) > ds0 {
        return position;
    }
    return projected;
}

// World-locked tri-planar Morton index so ray directions stay stationary under camera motion.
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
    let layer = bitcast<u32>(i32(floor(depth_coord / (8.0 * ds0))));
    return src_morton_2d_u16(sub.x, sub.y) + hash(layer ^ (axis * 0x9e3779b9u));
}

// Deterministic outward world-space ray direction locked to the receiver's world surface.
fn src_world_ray_dir(position: vec3<f32>, normal: vec3<f32>, ds0: f32) -> vec3<f32> {
    let index = src_world_ray_index(position, normal, ds0);
    var dir = src_decode_sphere(src_r2(index));
    if dot(dir, normal) < 0.0 {
        dir = -dir;
    }
    return dir;
}
