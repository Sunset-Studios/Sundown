struct UpdateParams {
    count: u32,
    online: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(1) @binding(0) var<uniform> params: UpdateParams;
@group(1) @binding(1) var<storage, read_write> model: array<f32>;
@group(1) @binding(2) var<storage, read> training: array<f32>;
var<workgroup> partials: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var sum = vec2<f32>(0.0);
    for (var i = lane; i < params.count; i = i + 64u) {
        sum = sum + (vec2<f32>(training[i * 40u + group.x], training[i * 40u + 39u]));
    }
    partials[lane] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if lane < stride { partials[lane] = partials[lane] + (partials[lane + stride]); }
        workgroupBarrier();
    }
    if lane == 0u && partials[0].y > 0.0 {
        let gradient = partials[0].x / partials[0].y;
        let momentum = mix(model[group.x + 39u], gradient, 0.1);
        let variance = mix(model[group.x + 78u], gradient * gradient, 0.01);
        model[group.x + 39u] = momentum;
        model[group.x + 78u] = variance;
        let step = model[group.x + 117u] + 1.0;
        model[group.x + 117u] = step;
        let update = momentum / max(1.0 - pow(0.9,step),1e-6) / (sqrt(variance / max(1.0 - pow(0.99,step),1e-6)) + 1e-5);
        let coefficient = group.x % 19u;
        let is_relative = params.online == 0u && group.x < 38u && coefficient >= 16u;
        let lower = select(-4.0,-12.0,is_relative);
        let upper = select(4.0,0.0,is_relative);
        model[group.x] = clamp(model[group.x] - select(0.005,0.025,params.online != 0u) * update, lower, upper);
    }
}
