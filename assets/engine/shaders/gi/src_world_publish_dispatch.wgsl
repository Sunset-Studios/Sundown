#include "common.wgsl"
@group(1) @binding(0) var<storage,read> c0: array<u32>;
@group(1) @binding(1) var<storage,read> c1: array<u32>;
@group(1) @binding(2) var<storage,read> c2: array<u32>;
@group(1) @binding(3) var<storage,read> c3: array<u32>;
@group(1) @binding(4) var<storage,read_write> args: array<u32>;
@compute @workgroup_size(1)fn cs() {
    args[0] = select(0u,2048u,(c0[0] | c1[0] | c2[0] | c3[0]) != 0u);
    args[1] = 1u;args[2] = 1u;
}
