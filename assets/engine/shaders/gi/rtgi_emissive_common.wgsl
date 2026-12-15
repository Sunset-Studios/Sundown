const RTGI_EMITTER_CELL_SIZE = 24.0;
const RTGI_EMITTER_SLOTS = 8u;
const RTGI_EMITTER_BUCKETS = 8192u;

fn rtgi_emitter_bucket(cell: vec3<i32>, buckets: u32) -> u32 {
    let c = bitcast<vec3<u32>>(cell);
    return hash(c.x ^ (c.y * 0x9e3779b9u) ^ (c.z * 0x85ebca6bu)) % buckets;
}

// Convert the conditional area density to solid angle before applying the
// receiver's discrete triangle probability.
fn rtgi_triangle_pdf(distance_sq: f32, facing: f32, area: f32) -> f32 {
    return distance_sq / max(area * facing, 1e-12);
}

fn rtgi_emission_balance(triangle_pdf: f32, numerator: f32, samples: u32) -> f32 {
    return numerator / (uniform_hemisphere_pdf() + f32(samples) * triangle_pdf);
}
