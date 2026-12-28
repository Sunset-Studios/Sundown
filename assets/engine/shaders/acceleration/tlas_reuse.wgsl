#include "common.wgsl"
#include "acceleration_common.wgsl"

struct ReuseInfo {
    leaf_count: u32,
    bvh2_count: u32,
    prim_count: u32,
    prim_base: u32,
    node_base: u32,
    is_blas: u32,
};

@group(1) @binding(0) var<storage, read_write> state: array<u32, 5>;
@group(1) @binding(1) var<storage, read_write> info: ReuseInfo;
@group(1) @binding(2) var<storage, read_write> args: array<u32, 111>;
@group(1) @binding(3) var<storage, read_write> levels: array<u32, 65>;

@compute @workgroup_size(1)
fn prepare() {
    let moved = (state[1] & 2u) != 0u;
    let rebuild = state[0] != 0u || info.prim_count != state[2] || (state[1] & 1u) != 0u || (moved && (state[4] != 0u || levels[64] != 0u));
    let refit = moved && !rebuild;
    let count = state[2];
    let tiles = state[3];
    let dispatches = array<u32, 5>(
        (count + 255u) / 256u, 256u, tiles, 4u, (count + 127u) / 128u
    );
    for (var i = 0u; i < 5u; i++) {
        args[i * 3u] = select(0u, dispatches[i], rebuild);
        args[i * 3u + 1u] = 1u;
        args[i * 3u + 2u] = 1u;
    }
    for (var level = 0u; level < 32u; level++) {
        let offset = 15u + level * 3u;
        args[offset] = select(0u, (levels[level] + 127u) / 128u, refit);
        args[offset + 1u] = 1u;
        args[offset + 2u] = 1u;
        if rebuild {
            levels[level] = 0u;
            levels[level + 32u] = 0u;
        }
    }
    if rebuild {
        levels[64] = 0u;
        info = ReuseInfo(0u, count, count, 0u, 0u, 0u);
    }
}
