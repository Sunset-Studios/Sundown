#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<storage,read_write> capacity: SrcCapacityControl;
@group(1) @binding(1) var<storage,read> c1: SrcCounter;
@group(1) @binding(2) var<storage,read> c2: SrcCounter;
@group(1) @binding(3) var<storage,read> c3: SrcCounter;
// Native mandatory parent pressure is known after allocation; preserve this
// frame's published interval evidence and choose a coarser mode next frame.
@compute @workgroup_size(1)fn cs() {
    let ratio = max(f32(c1._pad1) / f32(SRC_MAX_PROBES_1),max(f32(c2._pad1) / f32(SRC_MAX_PROBES_2),f32(c3._pad1) / f32(SRC_MAX_PROBES_3)));
    if ratio > 1.0 && capacity.mode < SRC_CAPACITY_MAX_MODE && capacity.mode < 2u {
        if capacity.mode == 1u && capacity._pad1 == 0u {
            capacity._pad1 = 1u;
        } else {
            let step = max(1u,u32(ceil(log2(ratio) * 0.5)));
            capacity.mode = min(SRC_CAPACITY_MAX_MODE,capacity.mode + step);
        }
    }
}
