const RTGI_EMITTER_CELL_SIZE = 6.0;
const RTGI_LARGE_EMITTER_CELL_SIZE = 32.0;
const RTGI_EMITTER_SLOTS = 8u;
const RTGI_EMITTER_BUCKETS = 8192u;

// Two records immediately before the buckets. Bias signed coordinates into
// unsigned order and invert minima so a zero clear makes both extrema empty.
const RTGI_EMITTER_GRIDS = 2u;
const RTGI_CELL_SIGN = 0x80000000u;

fn rtgi_emitter_width(area: f32) -> f32 {
    return select(RTGI_EMITTER_CELL_SIZE, RTGI_LARGE_EMITTER_CELL_SIZE, area >= 3.0);
}

// The support sphere fits entirely inside the 27 visited cells at every grid phase.
fn rtgi_emitter_support(distance_sq: f32, width: f32) -> f32 {
    return 1.0 - smoothstep(0.49, 1.0, distance_sq / (width * width));
}

fn rtgi_emitter_bucket(cell: vec3<i32>, width: f32) -> u32 {
    let c = bitcast<vec3<u32>>(cell);
    let salt = select(0u, 0x68bc21ebu, width == RTGI_LARGE_EMITTER_CELL_SIZE);
    return hash(c.x ^ (c.y * 0x9e3779b9u) ^ (c.z * 0x85ebca6bu) ^ salt) % RTGI_EMITTER_BUCKETS;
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
