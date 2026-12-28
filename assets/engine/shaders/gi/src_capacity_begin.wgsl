#include "common.wgsl"
#include "gi/src_common.wgsl"
@group(1) @binding(0) var<storage,read_write> capacity: SrcCapacityControl;
@group(1) @binding(1) var<storage,read_write> counter: SrcCounterAtomic;
@compute @workgroup_size(1)fn cs() {capacity.enabled = 1u;capacity.screen_x = u32(ceil(frame_info.resolution.x / 8.0));capacity.screen_y = u32(ceil(frame_info.resolution.y / 8.0));capacity.screen_z = 1u;counter._pad0 = capacity.mode;counter._pad4 = capacity._pad1;}
