const RTGI_EMITTER_CELL_SIZE = 6.0;
const RTGI_LARGE_EMITTER_CELL_SIZE = 32.0;
const RTGI_CACHE_FINE_EMITTER_RADIUS = 3;
const RTGI_EMITTER_SLOTS = 12u;
const RTGI_EMITTER_RECORD_WORDS = 8u;
// Each admitted compact emitter can represent at most one distinct cell.
// Reserve a descriptor per possible emitter, then one head per hash home.
// Descriptor storage is sparse; only linked descriptors are reachable.
const RTGI_EMITTER_CELL_CAP = 65536u;
const RTGI_EMITTER_HOME_BUCKETS = 16384u;
const RTGI_EMITTER_HEAD_RECORDS = 2048u;
const RTGI_EMITTER_RECORDS = 133120u;
const RTGI_FAR_LIST_CAP = 128u;
const RTGI_FAR_LIST_RECORDS = 17u;
const RTGI_FAR_VERTEX_RECORDS = 256u;
const RTGI_FAR_PAIR_RECORDS = 128u;
fn rtgi_far_list_base(records: u32) -> u32 {
    return records - RTGI_EMITTER_RECORDS - RTGI_EMITTER_GRIDS - RTGI_EMITTER_ROW_RECORDS - RTGI_EMITTER_MEMBERSHIP_RECORDS - RTGI_FAR_LIST_RECORDS;
}
fn rtgi_far_vertex_base(records: u32) -> u32 {
    return rtgi_far_list_base(records) - RTGI_FAR_VERTEX_RECORDS;
}
fn rtgi_far_pair_base(records: u32) -> u32 {return rtgi_far_vertex_base(records) - RTGI_FAR_PAIR_RECORDS;}
fn rtgi_far_support(delta: vec3<f32>, max_distance: f32) -> f32 {
    return (1.0 - rtgi_emitter_support(delta,RTGI_LARGE_EMITTER_CELL_SIZE)) * rtgi_emitter_support(delta,max_distance);
}
fn rtgi_far_reach(v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, max_distance: f32) -> f32 {
    let farthest = sqrt(max(dot(v0,v0),max(dot(v1,v1),dot(v2,v2))));
    return 1.0 - smoothstep(max_distance - 2.0,max_distance,farthest);
}

// Four metadata words follow the ranked slots: tag, radius, centroid mask, next cell.
const RTGI_EMITTER_TAG_WORD = RTGI_EMITTER_SLOTS;


// Two records immediately before the buckets. Bias signed coordinates into
// unsigned order and invert minima so a zero clear makes both extrema empty.
const RTGI_EMITTER_GRIDS = 2u;
const RTGI_CELL_SIGN = 0x80000000u;

fn rtgi_emitter_width(area: f32) -> f32 {
    return select(RTGI_EMITTER_CELL_SIZE, RTGI_LARGE_EMITTER_CELL_SIZE, area >= 3.0);
}

// Cache transport sees many distant emitters through narrow openings. Keep
// the per-pixel proposal local, but give cache rays a wider fine-grid PDF.
fn rtgi_emitter_search_radius(width: f32, cache: bool) -> i32 {
    return select(1, RTGI_CACHE_FINE_EMITTER_RADIUS, cache && width == RTGI_EMITTER_CELL_SIZE);
}

fn rtgi_emitter_support_width(width: f32, cache: bool) -> f32 {
    return width * f32(rtgi_emitter_search_radius(width, cache));
}

// The broad-emitter grid is cheap to traverse to full physical ray reach
// when its population is sparse. Dense-sign scenes retain their bounded
// exact proposal until a variance-preserving hierarchical primary sampler
// can handle those larger populations without scanning them at each pixel.
const PTGI_BROAD_FULL_REACH_CAP = 256u;
fn ptgi_broad_full_reach(count: u32) -> bool {
    return count <= PTGI_BROAD_FULL_REACH_CAP;
}
fn ptgi_broad_reach_radius(ray_length: f32, max_radius: f32) -> i32 {
    return max(1, i32(ceil((ray_length + max_radius) / RTGI_LARGE_EMITTER_CELL_SIZE)));
}

// Dense local source fields amortize receiver-cluster construction well;
// sparse distributions and thousands of broad signs retain the exact path.
fn ptgi_use_clustered_emitters(mode: u32, count: u32, broad: u32, fine_extent: vec3<i32>) -> bool {
    if mode == 0u || count == 0u { return false; }
    if mode == 2u { return true; }
    let volume = vec3<f32>(max(fine_extent, vec3<i32>(1)));
    let fine_count = f32(count - min(count, broad));
    let density = fine_count / (volume.x * volume.y * volume.z);
    return count >= 64u && broad <= 1024u && density >= 1.0;
}

// A cache proposal uses centroid geometry. Reject only cells whose entire
// centroid AABB is behind the receiver, before touching their ranked slots.
fn rtgi_emitter_cell_in_hemisphere(cell: vec3<i32>, width: f32, position: vec3<f32>, normal: vec3<f32>) -> bool {
    let far_corner = (vec3<f32>(cell) + select(vec3<f32>(0.0), vec3<f32>(1.0), normal >= vec3<f32>(0.0))) * width;
    return dot(normal, far_corner - position) >= -1e-5;
}

// Keep the original RNG lanes for the central 27 cells of each grid. New
// outer-shell cells get distinct lanes after both original neighborhoods.
fn rtgi_emitter_cell_sequence(layer: u32, offset: vec3<i32>, radius: i32) -> u32 {
    if all(abs(offset) <= vec3<i32>(1)) {
        let c = vec3<u32>(offset + 1);
        return layer * 27u + c.z * 9u + c.y * 3u + c.x;
    }
    let c = vec3<u32>(offset + radius);
    let diameter = u32(radius * 2 + 1);
    return 54u + c.z * diameter * diameter + c.y * diameter + c.x;
}

// Full support through 90% of the cell width, fading before a centroid
// can leave the selected neighborhood along any axis.
fn rtgi_emitter_support(delta: vec3<f32>, width: f32) -> f32 {
    let d = abs(delta);
    return 1.0 - smoothstep(0.9, 1.0, max(max(d.x, d.y), d.z) / width);
}

fn rtgi_emitter_key(cell: vec3<i32>, width: f32) -> u32 {
    let c = bitcast<vec3<u32>>(cell);
    let salt = select(0u, 0x68bc21ebu, width == RTGI_LARGE_EMITTER_CELL_SIZE);
    // Mix each signed coordinate independently, avoiding structured XOR
    // aliases (e.g. opposite-sign coordinates in a regular ceiling grid).
    return hash(hash(c.x + 0x9e3779b9u) ^ hash(c.y + 0x85ebca6bu) ^ hash(c.z + 0xc2b2ae35u) ^ salt) | 1u;
}

// Reversible signed 10-bit cell coordinates cover ordinary scenes. Use
// an unambiguous exact tag when representable; larger coordinates retain
// the hash tag and verify their representative's full physical cell.
fn rtgi_emitter_exact_tag(cell: vec3<i32>, width: f32, key: u32) -> u32 {
    if all(cell >= vec3<i32>(-512)) && all(cell <= vec3<i32>(511)) {
        let c = vec3<u32>(cell + vec3<i32>(512));
        return 0x80000000u | (u32(width == RTGI_LARGE_EMITTER_CELL_SIZE) << 30u) | (c.z << 20u) | (c.y << 10u) | c.x;
    }
    return key & 0x7fffffffu;
}
fn rtgi_emitter_home(key: u32) -> u32 {
    return hash(key) % RTGI_EMITTER_HOME_BUCKETS;
}
fn rtgi_emitter_heads(records: u32) -> u32 {
    return records - RTGI_EMITTER_HEAD_RECORDS;
}
fn rtgi_emitter_same_cell(position: vec3<f32>, area: f32, cell: vec3<i32>, width: f32) -> bool {
    return rtgi_emitter_width(area) == width && all(vec3<i32>(floor(position / width)) == cell);
}

// Final slot metadata encodes an axial emitter's conservative
// centroid slab. General normals always go through the exact test.
// Keep the low 16-bit compact index and a nonzero validity bit.
fn rtgi_emitter_slot_metadata(index: u32, position: vec3<f32>, normal: vec3<f32>, width: f32) -> u32 {
    var code = 6u;
    var slice = 0u;
    for (var axis = 0u; axis < 3u; axis++) {
        // Zero transverse components guarantee exact axial facing.
        if normal[axis] != 0.0 && normal[(axis + 1u) % 3u] == 0.0 && normal[(axis + 2u) % 3u] == 0.0 {
            code = axis * 2u + u32(normal[axis] < 0.0);
            slice = min(15u,u32(fract(position[axis] / width) * 16.0));
        }
    }
    return index | 0x10000u | (code << 17u) | (slice << 20u);
}
fn rtgi_emitter_slot_may_face(slot: u32, position: vec3<f32>, cell: vec3<i32>, width: f32) -> bool {
    let code = (slot >> 17u) & 7u;
    if code >= 6u {return true;}
    let axis = code >> 1u;
    let slice = (slot >> 20u) & 15u;
    let start = f32(cell[axis]) * width;
    let eps = abs(start) * 0.000001 + 0.001;
    let lo = start + f32(slice) * width * 0.0625 - eps;
    let hi = start + f32(slice + 1u) * width * 0.0625 + eps;
    return select(position[axis] >= lo,position[axis] <= hi,(code & 1u) != 0u);
}
// Convert the conditional area density to solid angle before applying the
// receiver's discrete triangle probability.
fn rtgi_triangle_pdf(distance_sq: f32, facing: f32, area: f32) -> f32 {
    return distance_sq / max(area * facing, 1e-12);
}

// Prefer the light proposal for small solid angles. The matching hemisphere
// weight is evaluated at the actual hit, not the winning light sample.
fn rtgi_primary_weight(triangle_pdf: f32, primary_pdf: f32, samples: u32) -> f32 {
    let light_pdf = f32(samples) * triangle_pdf;
    return primary_pdf * primary_pdf / max(primary_pdf * primary_pdf + light_pdf * light_pdf, 1e-24);
}

fn rtgi_guided_weight(triangle_pdf: f32, primary_pdf: f32, cosine_pdf: f32, samples: u32) -> f32 {
    let light_pdf = f32(samples) * triangle_pdf;
    return cosine_pdf * light_pdf / max(primary_pdf * primary_pdf + light_pdf * light_pdf, 1e-24);
}

// Map a uniform point to each of four equal-area subtriangles.
fn rtgi_triangle_stratum(bary: vec2<f32>, index: u32) -> vec2<f32> {
    let offset = vec2<f32>(f32(index & 1u), f32(index >> 1u));
    return 0.5 * (offset + select(bary, -bary, index == 3u));
}

// Conservative triangle membership filter. Exact proposal selection remains
// unchanged for positives; only provably absent triangles can skip MIS work.
const RTGI_EMITTER_MEMBERSHIP_RECORDS = 2048u;
const RTGI_EMITTER_MEMBERSHIP_MASK = RTGI_EMITTER_MEMBERSHIP_RECORDS * 256u - 1u;
fn rtgi_emitter_triangle_hash(tri: vec4<u32>) -> u32 {
    return hash(tri.x ^ hash(tri.y ^ hash(tri.z ^ hash(tri.w))));
}

// Conservative hashed occupancy rows. Colliding rows OR their bits;
// this can only cause extra empty-bucket checks, never miss an emitter.
const RTGI_EMITTER_ROW_RECORDS = 4096u;
const RTGI_EMITTER_ROW_WORDS = RTGI_EMITTER_ROW_RECORDS * RTGI_EMITTER_RECORD_WORDS;
fn rtgi_emitter_row_index(cell: vec3<i32>, width: f32) -> u32 {
    let row = vec3<i32>(cell.x >> 5u, cell.y, cell.z);
    return hash(rtgi_emitter_key(row,width)) & (RTGI_EMITTER_ROW_WORDS - 1u);
}

// Three independent eight-slice occupancy masks bound actual centroids in
// each ranked bucket. Include every candidate, even displaced triangles.
fn rtgi_centroid_slices(position: vec3<f32>, width: f32) -> u32 {
    let slice = min(vec3<u32>(fract(position / width) * 8.0),vec3<u32>(7u));
    return (1u << slice.x) | (1u << (8u + slice.y)) | (1u << (16u + slice.z));
}
fn rtgi_centroid_bounds(cell: vec3<i32>, width: f32, slices: u32) -> mat2x3<f32> {
    let masks = vec3<u32>(slices & 255u,(slices >> 8u) & 255u,(slices >> 16u) & 255u);
    let center = vec3<f32>(cell) * width;
    let epsilon = abs(center) * 0.000001 + 0.001;
    if any(masks == vec3<u32>(0u)) {return mat2x3<f32>(center - epsilon,center + width + epsilon);}
    let lo = vec3<f32>(firstTrailingBit(masks)) * (width * 0.125);
    let hi = vec3<f32>(firstLeadingBit(masks) + 1u) * (width * 0.125);
    return mat2x3<f32>(center + lo - epsilon,center + hi + epsilon);
}

// Compact emissive slots are allocated atomically. Compare the actual
// triangle identity to keep quad ownership and source parameterization
// invariant when those slots are permuted between frames.
fn rtgi_far_identity_before(a: vec4<u32>, b: vec4<u32>) -> bool {
    let lt = a < b;
    let eq = a == b;
    return lt.x || (eq.x && lt.y) || (eq.x && eq.y && lt.z) || (eq.x && eq.y && eq.z && lt.w);
}


// For the small angular edges common to distant sources and projected
// occluders, asin(s)/s has a well-conditioned power series. The sixth-order
// expansion is within 1e-6 at s^2 <= 1/4; use the exact arc otherwise.
fn rtgi_spherical_edge_factor(cosine: f32, sine_sq: f32) -> f32 {
    if cosine > 0.0 && sine_sq <= 0.25 {
        let x = sine_sq;
        return 1.0 + x * (0.1666666667 + x * (0.075 + x * (0.0446428571 + x * (0.0303819444 + x * (0.0223721591 + x * 0.0173527644)))));
    }
    let sine = sqrt(max(sine_sq,0.0));
    return atan2(sine,cosine) / max(sine,1e-8);
}
