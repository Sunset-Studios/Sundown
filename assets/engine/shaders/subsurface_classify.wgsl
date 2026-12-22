#include "common.wgsl"

@group(1) @binding(0) var lighting: texture_2d<f32>;
@group(1) @binding(1) var<storage, read_write> tiles: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> dispatch: array<atomic<u32>>;

var<workgroup> occupied: atomic<u32>;

// One gather per 2x2 quad. The list is followed by a residency map so the
// vertical halo never consumes horizontal tiles left over from earlier frames.
@compute @workgroup_size(16, 16)
fn cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let uv = vec2<f32>(id.xy * 2u + 1u) / vec2<f32>(textureDimensions(lighting));
    let depths = textureGather(3, lighting, clamped_sampler, uv);
    if any(depths < vec4<f32>(0.0)) {
        atomicStore(&occupied, 1u);
    }
    workgroupBarrier();
    if lane == 0u {
        let count = grid.x * grid.y;
        let rows = (count + 65534u) / 65535u;
        if group.x == 0u && group.y == 0u {
            atomicStore(&dispatch[1], rows);
            atomicStore(&dispatch[2], 4u);
        }
        let visible = atomicLoad(&occupied);
        atomicStore(&tiles[1u + count + group.y * grid.x + group.x], visible);
        if visible != 0u {
            let index = atomicAdd(&tiles[0], 1u);
            atomicStore(&tiles[1u + index], group.x | (group.y << 16u));
            if index % rows == 0u {
                atomicAdd(&dispatch[0], 1u);
            }
        }
    }
}
