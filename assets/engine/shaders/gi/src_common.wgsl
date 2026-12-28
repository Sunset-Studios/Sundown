// World-space Split Radiance Cascades constants, layouts, and math helpers.

const SRC_MAX_PROBES_0: u32 = 65536u;
const SRC_ANGULAR_TICKET_FLAG = 0x80000000u;
const SRC_STRATIFIED_TICKET_FLAG = 0x40000000u;
const SRC_STRATIFIED_NO_SLOT = 0xfffffffeu;
// At >= 19.2 m C0 spacing the sparse far-field angular support benefits from nested tickets. Preserve the measured mid/near lattice.
const SRC_DISTANT_TICKET_LOD = 8u;
const SRC_MAX_PROBES_1: u32 = 16384u;
const SRC_MAX_PROBES_2: u32 = 4096u;
const SRC_MAX_PROBES_3: u32 = 2048u;
const SRC_GUIDED_OFFSET = SRC_MAX_PROBES_0 * 32u;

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
// Keep the projected C0 spacing at shell boundaries constant as the ray budget changes.
const SRC_LOD0_DIST_1080P: f32 = 6.0;
const SRC_T0_RATIO: f32 = 1.6;
const SRC_MAX_LOD: u32 = 15u;
// Negative values select normal camera shells; use 0..15 for single-shell captures.
const SRC_FORCE_LOD = -1;
const SRC_WORLD_PLANAR_LOD = 1u;
// 0: fixed world-owned probes; 1: world-owned fine/native distant; 2+: native/coarser capacity fallback.
const SRC_CAPACITY_MAX_MODE:u32 = 12u;
var<private> src_world_mode:u32 = 0u;
struct SrcCapacityControl {
    mode: u32, enabled: u32, _pad0:u32, _pad1:u32,
    screen_x:u32, screen_y:u32, screen_z:u32, _pad2:u32,
    clear_x:u32, clear_y:u32, clear_z:u32, _pad3:u32,
};
const SRC_UNIT_RADIANCE = false;
// Benchmark only: 1 = primary only, 2 = guided MIS term, 3 = single bounce
// with MIS, 4 = single bounce without emission, 5 = unfiltered primary reference.
// 6 = residual MIS-weighted primary emission, 7 = combined MIS emission.
const SRC_LIGHTING_VIEW = 0u;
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
    debug_metric: u32,
    debug_next: u32,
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

// Hash slots are visible before a winning insertion publishes its dense index.
// Count observations by slot, then reuse C0 counts as world-seeded R2 origins.
struct SrcRayRanges {
    cursor: array<atomic<u32>, SRC_HASH_OFFSET_3 + SRC_HASH_SIZE_3>,
    slot: array<u32, SRC_PROBE_OFFSET_3 + SRC_MAX_PROBES_3>,
    traced_rays: array<atomic<u32>, 2>,
    collect_stats: u32,
};

// Counter word layout remains identical to SrcCounter and the GPU indirect
// dispatch records. C0: word 1 mode, words 2/3 sampled plane/total, word 7
// unique reservation attempts. Upper levels: word 2 reservation attempts,
// word 3 rejected mandatory publications; probe_count is always published.
struct SrcCounterAtomic {
    probe_count: atomic<u32>,
    _pad0: u32,
    _pad1: atomic<u32>,
    _pad2: atomic<u32>,
    thread_dispatch_x: atomic<u32>,
    thread_dispatch_y: u32,
    thread_dispatch_z: u32,
    _pad3: atomic<u32>,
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

fn src_ray_pixel(index: u32, width: u32) -> vec2<i32> {
    return vec2<i32>(i32(index % width), i32(index / width));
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

// Conservative pixel footprint based on physical receiver distance, independent of camera orientation.
fn src_pixel_footprint(relative: vec3<f32>, normal: vec3<f32>) -> vec2<f32> {
    let view = view_buffer[u32(frame_info.view_index)];
    let depth = length(relative);
    let span = 2.0 * depth / (frame_info.resolution.y * abs(view.projection_matrix[1].y));
    let incidence = abs(dot(normal, relative)) / max(depth, 1e-5);
    return vec2<f32>(span, max(incidence, 0.025));
}

// A planar cell covers spacing squared times incidence / pixel span squared
// pixels. Aim for at least 32 primary rays (two per C0 hemisphere bin) at
// the shell edge, with bounded coarsening at the horizon.
fn src_plane_radius(radius: f32, footprint: vec2<f32>) -> f32 {
    let projected = footprint.x * sqrt(select(32.0,64.0,src_world_mode==1u) / footprint.y) / SRC_BASE_SPACING;
    return clamp(projected, radius, 2.5 * radius);
}

// On a fixed plane the conservative projected radius grows as radial distance ^ 1.5.
// Both tangent coordinates can vary by a full guard width at a corner.
fn src_plane_slope(relative: vec3<f32>, axis: u32, radius: f32) -> f32 {
    let squared_distance = max(dot(relative, relative), 1e-5);
    let tangent = abs(relative[(axis + 1u) % 3u]) + abs(relative[(axis + 2u) % 3u]);
    return max(1.0, 1.5 * tangent * radius / squared_distance);
}

fn src_select_lod(position: vec3<f32>, normal: vec3<f32>, height: u32, collecting: bool) -> SrcLod {
    if SRC_FORCE_LOD >= 0 {
        return SrcLod(u32(clamp(SRC_FORCE_LOD, 0, 15)), 0.0);
    }
    let view = view_buffer[u32(frame_info.view_index)];
    let relative = position - view.view_position.xyz;
    let delta = abs(relative);
    let shell_end = SRC_LOD0_DIST_1080P * (f32(height) / 1080.0) / exp2(f32(max(src_world_mode,2u)-2u));
    let ratio = max(delta.x, max(delta.y, delta.z)) / shell_end;
    let cell_ratio = SRC_BASE_SPACING / shell_end;
    let axis = src_plane_axis(normal);
    if axis < 3u && src_world_mode == 0u { return SrcLod(SRC_WORLD_PLANAR_LOD,0.0); }
    if axis < 3u && abs(view.projection_matrix[3].w) < 0.5 {
        let footprint = src_pixel_footprint(relative, normal);
        let adjusted = src_plane_radius(ratio, footprint);
        if collecting {
            let slope = src_plane_slope(relative, axis, adjusted * shell_end);
            let lod=src_observation_lod(adjusted,cell_ratio*slope);
            if src_world_mode==1u {return SrcLod(max(lod.base,1u),select(lod.blend,0.0,lod.base==0u));}
            return lod;
        }
        let lod=src_shell_lod(adjusted);
        if src_world_mode==1u {return SrcLod(max(lod.base,1u),select(lod.blend,0.0,lod.base==0u));}
        return lod;
    }
    if collecting { return src_observation_lod(ratio, cell_ratio); }
    return src_shell_lod(ratio);
}

fn src_shell_lod(ratio: f32) -> SrcLod {
    var lod = 0u;
    if ratio >= 1.0 {
        lod = min(u32(floor(log2(ratio))) + 1u, SRC_MAX_LOD);
    }
    let upper = exp2(f32(lod));
    let normalized = ratio / upper;
    let near_blend = clamp(10.0 * normalized - 9.0, 0.0, 1.0);
    let far_blend = smoothstep(0.8, 1.0, normalized);
    let blend = select(near_blend, far_blend, lod > 0u);
    return SrcLod(lod, select(0.0, blend, lod < SRC_MAX_LOD));
}

// Preserve the original guarded camera-shell overlap for allocation under
// capacity pressure. A later dispatch may extend the same ray to its
// adjacent coarse shell once baseline probe allocation is complete.
fn src_observation_lod(ratio: f32, cell_ratio: f32) -> SrcLod {
    let guard = min(2.0 * cell_ratio, 0.15);
    let base = src_shell_lod(ratio / (1.0 + guard)).base;
    let blend_start = select(0.9, 0.8, base > 0u);
    let overlap = base < SRC_MAX_LOD && ratio >= (blend_start - 2.0 * guard) * exp2(f32(base));
    return SrcLod(base, f32(overlap));
}

// At most one new coarse probe per originally allocated C0 probe. Keep
// enough headroom for every optional allocation, and never let optional
// support compete with baseline fine/guarded-overlap probes for slots.
fn src_allow_broad_shells(baseline_count: u32) -> bool {
    return SRC_FORCE_LOD < 0 && baseline_count <= SRC_MAX_PROBES_0 / 2u;
}

// Guarded overlap has priority over opportunistic support. The immutable
// primary-ray counts must be separate from the range cursors that expansion
// updates when a destination is also another primary probe.
fn src_overlap_observations(baseline_count: u32, primary_count: u32, guarded_count: u32, low_support: bool) -> u32 {
    if src_allow_broad_shells(baseline_count) {
        return select(primary_count, 0u, low_support);
    }
    // When space is tight, give a well-observed transition priority over an
    // isolated sample. Weak requests still reuse any already allocated key.
    return select(0u, guarded_count, (guarded_count < 4u) == low_support);
}

// Very rough conductors reflect a broad lobe that the irradiance atlas can
// approximate. Fade in as SSR cuts out at roughness 0.7. For unit F0, the
// single-scatter GGX integral at normal incidence reaches 1 - ln(2) at alpha 1.
fn src_indirect_weight(metallic: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.0, 1.0);
    let broad_reflection = smoothstep(0.5, 0.7, r) * (1.0 - 0.69314718 * r * r);
    return mix(1.0, broad_reflection, clamp(metallic, 0.0, 1.0));
}

fn src_interval_limit(lod: u32) -> f32 {
    return SRC_T0_RATIO * src_spacing(0u, lod);
}

// Rank a full-precision hit against the dyadic interval boundaries before
// storing it in the half-float ray image. Each exact boundary stays in
// its near interval; all 21 possible ranks are exactly representable.
fn src_distance_rank(distance: f32) -> f32 {
    if distance < 0.0 { return -1.0; }
    let first = bitcast<u32>(src_interval_limit(0u));
    let bits = bitcast<u32>(distance);
    if bits <= first { return 0.0; }
    return f32((bits - first + 0x007fffffu) >> 23u);
}

fn src_rank_terminal(rank: f32, lod: u32) -> u32 {
    let level = f32(lod);
    return u32(rank > level) + u32(rank > level + 2.0) + u32(rank > level + 4.0);
}

// Return a premultiplied radiance numerator and known angular mass at every
// cascade level. An absent continuation only invalidates the transmitted
// fraction; measured opaque hits (including black) remain valid evidence.
fn src_merge_interval(raw: vec4<u32>, upper: vec4<f32>) -> vec4<f32> {
    let count = raw.w & 0xffffu;
    let passes = raw.w >> 16u;
    if count == 0u {
        return vec4<f32>(0.0);
    }
    let local = vec3<f32>(raw.rgb) * SRC_RADIANCE_INV_SCALE;
    if passes > 0u && upper.w <= 0.0 {
        let known = f32(count - min(count, passes));
        return vec4<f32>(vec3<f32>(raw.rgb) * (SRC_RADIANCE_INV_SCALE / f32(count)), known / f32(count));
    }
    let far = upper.rgb / max(upper.w, 1e-10);
    return vec4<f32>((local + f32(passes) * far) / f32(count), 1.0);
}

// Coarser evidence is a spatially premultiplied estimate on the exact same
// plane and angular bin. Fill only unresolved mass and leave every fully
// measured cone, including opaque black, unchanged. Return normalized RGB
// and measured support for the existing cosine atlas convolution.
const SRC_COARSE_CONE_SUPPORT = 0.8;

fn src_reconstruct_c0(fine: vec4<f32>, coarse: vec4<f32>) -> vec4<f32> {
    let missing = (1.0 - fine.w) * SRC_COARSE_CONE_SUPPORT;
    let support = fine.w + missing * coarse.w;
    return vec4<f32>((fine.rgb + missing * coarse.rgb) / max(support, 1e-8), support);
}

// Preserve both radiance numerator and observed angular coverage. Known black
// remains valid, while a sparsely observed cone does not gain full confidence.
fn src_reduce_cone(sum: vec4<f32>) -> vec4<f32> {
    return sum * 0.25;
}

fn src_plane_axis(normal: vec3<f32>) -> u32 {
    let n = abs(normal);
    let axis = select(select(2u, 0u, n.x >= 0.999), 1u, n.y >= 0.999);
    let off_axis = n.yzx + n.zxy;
    return select(3u, axis, n[axis] >= 0.999 && off_axis[axis] <= 0.0001);
}

// Keep signed axis and plane fixed through merges and replay. Only the
// low four bits change when the receiver overlaps two camera shells.
fn src_leaf_key(lod: u32, normal: vec3<f32>, position: vec3<f32>) -> u32 {
    let axis = src_plane_axis(normal);
    if axis == 3u { return lod; }
    let layer = i32(round(position[axis] / SRC_BASE_SPACING));
    return lod | ((axis + 1u) << 4u) | (u32(normal[axis] < 0.0) << 6u) | (bitcast<u32>(layer) << 7u);
}

fn src_parent_lod(key: u32) -> u32 {
    return key & 15u;
}

// The key already identifies the plane. Center that axis in its cell so
// depth roundoff cannot split one surface or attenuate its atlas support.
fn src_probe_coords(position: vec3<f32>, level: u32, key: u32) -> vec3<f32> {
    let lod = src_parent_lod(key);
    var coords = position / src_spacing(level, lod);
    let axis = (key >> 4u) & 3u;
    if axis != 0u {
        let layer = bitcast<i32>(key) >> (7u + level + lod);
        coords[axis - 1u] = f32(bitcast<i32>(layer)) + 0.5;
    }
    return coords;
}

// Preserve the 1.2 m phase on near keyed planes. The mid-distance shells
// share a 2.4 m phase so coarsening from LOD 4 to 5 does not reseed rays.
// Unlayered probes and larger LODs retain their own local phase.
fn src_plane_phase_level(key: u32) -> u32 {
    let lod = src_parent_lod(key);
    let plane = ((key >> 4u) & 3u) != 0u;
    let phase = select(4u, 5u, lod >= 3u);
    return select(0u, phase - min(lod, phase), plane);
}

fn src_phase_grid(grid: vec3<i32>, level: u32) -> vec3<i32> {
    return vec3<i32>(grid.x >> level, grid.y >> level, grid.z >> level);
}

fn src_probe_key_hash(grid: vec3<i32>, lod: u32) -> vec2<u32> {
    let gx = bitcast<u32>(grid.x);
    let gy = bitcast<u32>(grid.y);
    let gz = bitcast<u32>(grid.z);
    let h0 = hash(gx ^ hash(gy ^ hash(gz ^ hash(lod * 0x9e3779b9u + 0x7f4a7c15u))));
    let h1 = hash((gx * 0x27d4eb2du) ^ (gy * 0x165667b1u) ^ (gz * 0xd3a2646cu) ^ (lod * 0x85ebca6bu));
    return vec2<u32>(h0, h1 | 1u);
}

// Algorithm 2 with Y as the engine's polar axis.
fn src_encode_sphere(direction: vec3<f32>) -> vec2<f32> {
    var azimuth = 0.0;
    if direction.x != 0.0 || direction.z != 0.0 {
        azimuth = fract(atan2(direction.z, direction.x) / (2.0 * PI));
    }
    return vec2<f32>(azimuth, 0.5 * (direction.y + 1.0));
}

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

// 2:1 equal-area grids, with the extra azimuth bit above the Morton pairs.
fn src_dir_index(uv: vec2<f32>, level: u32) -> u32 {
    let dims = vec2<u32>(8u, 4u) << vec2<u32>(level);
    let cell = min(vec2<u32>(uv * vec2<f32>(dims)), dims - 1u);
    return src_morton_expand(cell.x) | (src_morton_expand(cell.y) << 1u);
}

fn src_c0_uv(d: u32) -> vec2<f32> {
    let ix = (d & 1u) | ((d >> 1u) & 2u) | ((d >> 2u) & 4u);
    let iy = ((d >> 1u) & 1u) | ((d >> 2u) & 2u);
    return (vec2<f32>(f32(ix), f32(iy)) + 0.5) / vec2<f32>(8.0, 4.0);
}

// Keep adjacent columns consecutive. This row stride maximizes the minimum
// distance in R2 space scaled by pixel separation for offsets up to 16 pixels
// among strides 16384..65535, without aliasing adjacent WebGPU rows.
fn src_lattice_index(pixel: vec2<i32>) -> u32 {
    return bitcast<u32>(pixel.x) + 34364u * bitcast<u32>(pixel.y);
}

fn src_r2(index: u32) -> vec2<f32> {
    let x = index * 3242174889u + 2147483648u;
    let y = index * 2447445413u + 2147483648u;
    return vec2<f32>(f32(x), f32(y)) * (1.0 / 4294967296.0);
}

// Decode one canonical hemisphere of undirected lines before folding them
// into the receiver hemisphere; antipodal duplicates no longer consume ranks.
fn src_primary_direction(index: u32, normal: vec3<f32>) -> vec3<f32> {
    let uv = fract(src_r2(index));
    let direction = src_decode_sphere(vec2<f32>(uv.x * 0.5, uv.y));
    return select(direction, -direction, dot(direction, normal) < 0.0);
}
// Low ordinal bits select coarse canonical strata first, then their
// descendants. Any contiguous 16/64/256/1024 tickets visit exactly one
// sample in each undirected C0/C1/C2/C3 stratum respectively.
fn src_stratified_direction(index: u32, normal: vec3<f32>) -> vec3<f32> {
    let azimuth = ((index & 1u) << 4u) | (((index >> 2u) & 1u) << 3u) | (((index >> 4u) & 1u) << 2u) | (((index >> 6u) & 1u) << 1u) | ((index >> 8u) & 1u);
    let polar = (((index >> 1u) & 1u) << 4u) | (((index >> 3u) & 1u) << 3u) | (((index >> 5u) & 1u) << 2u) | (((index >> 7u) & 1u) << 1u) | ((index >> 9u) & 1u);
    let jitter = clamp(fract(src_r2(index)), vec2<f32>(0.0001), vec2<f32>(0.9999));
    let uv = (vec2<f32>(f32(azimuth), f32(polar)) + jitter) / 32.0;
    let direction = src_decode_sphere(vec2<f32>(uv.x * 0.5, uv.y));
    return select(direction, -direction, dot(direction, normal) < 0.0);
}

fn src_use_stratified(lod: u32, baseline_count: u32) -> bool {
    return lod >= SRC_DISTANT_TICKET_LOD && baseline_count <= SRC_MAX_PROBES_0;
}
