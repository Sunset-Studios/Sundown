// Periodic 8x8x4 vector blue noise. Each six-bit entry indexes one UV stratum.
// The four permutations minimize toroidal Gaussian energy within each frame
// and along each tile's time axis. Randomize the origin every four frames.
const PTGI_BLUE_NOISE = array<u32, 64>(
    0xa1c3fbu, 0x67b36du, 0x90463fu, 0x639b4du, 0x52fcd0u, 0xd535f1u, 0x3f3bd3u, 0x056876u,
    0xb69508u, 0x1dad69u, 0xf1fe5bu, 0xbe3382u, 0x4c7834u, 0xc90f94u, 0x8b6e96u, 0x36e0a1u,
    0x2cfaaeu, 0xe65645u, 0x845065u, 0x5f54f0u, 0x1308d7u, 0x2146afu, 0xfea783u, 0x7c3fe3u,
    0xcf7455u, 0xfba959u, 0x759f41u, 0x8c19c6u, 0x0a7124u, 0x7bce1au, 0xac977eu, 0x49ef38u,
    0x80073cu, 0x98c022u, 0x27da5du, 0xc15d11u, 0xdb2404u, 0x6a61bau, 0xe86992u, 0x3a2c2cu,
    0x720ec0u, 0x32c268u, 0x6e80cfu, 0x158939u, 0x592c75u, 0x1ab2a7u, 0xb8288eu, 0x024160u,
    0xb0ea0au, 0xc4b7fdu, 0xedb1e6u, 0x43832au, 0xa8db89u, 0x2bec9cu, 0x9ca5abu, 0xa6d20cu,
    0xf716dfu, 0x548db2u, 0xdd7acbu, 0xe3449eu, 0xd11577u, 0x45ddf3u, 0x9612c7u, 0x0ffb18u,
);

fn ptgi_blue_sample(tile: vec2<u32>, frame: u32) -> vec2<f32> {
    let region = tile / 8u;
    let local = tile & vec2<u32>(7u);
    let packed = PTGI_BLUE_NOISE[local.y * 8u + local.x];
    let rank = (packed >> (6u * (frame & 3u))) & 63u;
    let cell = vec2<f32>(f32(rank & 7u), f32(rank >> 3u));
    let origin = src_r2(hash(region.x ^ hash(region.y)) + (frame >> 2u));
    let jitter = src_r2(hash((tile.x ^ hash(tile.y)) ^ 0x73fa428du) + frame);
    return fract((cell + jitter) * 0.125 + origin);
}

// Stratify shared planes. At depth breaks and curved surfaces the local
// hemisphere changes across a tile, so retain independent pixel sequences.
fn ptgi_primary_uv(pixel: vec2<i32>, sequence: u32, frame: u32, sampling: u32, planar: bool) -> vec2<f32> {
    if sampling == PTGI_HIT_DISTANCE && planar {
        return ptgi_blue_sample(vec2<u32>(pixel) / 2u, frame);
    }
    return min(src_r2(sequence), vec2<f32>(0.9999999));
}
