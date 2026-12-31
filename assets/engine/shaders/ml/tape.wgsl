#include "ml/attention_common.wgsl"
#include "ml/tape_attention.wgsl"

// Packed tape parameters. All offsets address f32 elements in one arena.
struct TapeParams {
    words: array<vec4<u32>, 8>,
}

@group(0) @binding(0) var<storage, read_write> values: array<f32>;
@group(0) @binding(1) var<uniform> params: TapeParams;
@group(0) @binding(2) var<storage, read> dimensions: array<u32>;
@group(0) @binding(3) var<storage, read_write> validation_status: atomic<u32>;

var<workgroup> reduction: array<f32, 64>;
var<workgroup> tile_a: array<array<f32, 8>, 8>;
var<workgroup> tile_b: array<array<f32, 8>, 8>;

fn arg(i: u32) -> u32 { return params.words[i / 4u][i % 4u]; }
fn scalar(i: u32) -> f32 { return bitcast<f32>(arg(i)); }
fn random01(index: u32, seed: u32) -> f32 {
    var h = index ^ seed;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn sum_group(value: f32, lane: u32) -> f32 {
    reduction[lane] = value;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if lane < stride { reduction[lane] = reduction[lane] + reduction[lane + stride]; }
        workgroupBarrier();
    }
    let total = reduction[0];
    workgroupBarrier();
    return total;
}

fn max_group(value: f32, lane: u32) -> f32 {
    reduction[lane] = value;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if lane < stride { reduction[lane] = max(reduction[lane], reduction[lane + stride]); }
        workgroupBarrier();
    }
    let total = reduction[0];
    workgroupBarrier();
    return total;
}

fn extend_value(i: u32, a: u32) -> f32 {
    let sample_length = arg(7u);
    var remaining = i % sample_length;
    var source = (i / sample_length) * arg(6u);
    for (var axis = 0u; axis < arg(9u); axis++) {
        let base = arg(8u) + axis * 3u;
        let stride = dimensions[base + 1u];
        let coordinate = remaining / stride;
        remaining = remaining % stride;
        if coordinate >= dimensions[base] { return scalar(12u); }
        source = source + coordinate * dimensions[base + 2u];
    }
    return values[a + source];
}

fn matrix_value(i: u32, a: u32, b: u32) -> f32 {
    let rows = arg(8u);
    let inner = arg(9u);
    let cols = arg(10u);
    let row = i / cols;
    let bi = select(0u, row / rows * inner * cols, arg(11u) > 1u);
    var total = 0.0;
    for (var k = 0u; k < inner; k++) {
        total = total + values[a + row * inner + k] * values[b + bi + k * cols + i % cols];
    }
    return total;
}

fn dense_backward(i: u32, dst: u32, a: u32, b: u32, c: u32) {
    let features = arg(8u);
    let units = arg(9u);
    let rows = arg(10u);
    let input_count = rows * (features - 1u);
    var total = 0.0;
    if i < input_count {
        let row = i / (features - 1u);
        let feature = i % (features - 1u);
        for (var j = 0u; j < units; j++) {
            total = total + values[c + row * units + j] * values[b + feature * units + j];
        }
        values[dst + i] = total;
    } else {
        let index = i - input_count;
        let feature = index / units;
        let unit = index % units;
        for (var row = 0u; row < rows; row++) {
            total = total + values[a + row * features + feature] * values[c + row * units + unit];
        }
        values[arg(7u) + index] = total;
    }
}

fn copy_value(i: u32, dst: u32, a: u32) {
    let count = arg(8u);
    let source = a + arg(9u);
    let dest = dst + arg(10u);
    if a == dst {
        if i != 0u { return; }
        if dest > source {
            for (var j = count; j > 0u; j--) { values[dest + j - 1u] = values[source + j - 1u]; }
        } else {
            for (var j = 0u; j < count; j++) { values[dest + j] = values[source + j]; }
        }
    } else {
        values[dest + i] = values[source + i];
    }
}

fn adam_update(i: u32, dst: u32, a: u32, b: u32, c: u32) {
    let beta1 = scalar(12u);
    let beta2 = scalar(13u);
    let g = values[c + i];
    let m = beta1 * values[a + i] + (1.0 - beta1) * g;
    let v = beta2 * values[b + i] + (1.0 - beta2) * g * g;
    values[a + i] = m;
    values[b + i] = v;
    values[dst + i] = values[dst + i] - scalar(17u) * (m / scalar(14u)) / (sqrt(v / scalar(15u)) + scalar(16u));
}

fn validate_value(index: u32) {
    let start = arg(8u);
    var low = 0u;
    var high = arg(9u);
    while low < high {
        let mid = (low + high) / 2u;
        if index >= dimensions[start + mid * 3u + 2u] { low = mid + 1u; } else { high = mid; }
    }
    let base = start + low * 3u;
    let address = dimensions[base] + index - dimensions[base + 1u];
    let exponent = bitcast<u32>(values[address]) & 0x7f800000u;
    if exponent == 0x7f800000u {
        atomicOr(&validation_status, 1u);
    }
}

// One invocation per independent output element, with a serial memmove only for overlapping copies.
@compute @workgroup_size(64)
fn elementwise(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = (group.y * groups.x + group.x) * 64u + lane;
    if i >= arg(1u) { return; }
    let op = arg(0u);
    let dst = arg(2u);
    let a = arg(3u);
    let b = arg(4u);
    let c = arg(5u);
    switch op {
        case 1u: { values[dst + i] = 0.0; }
        case 2u, 3u, 4u: { values[dst + i] = (random01(i, arg(8u)) - 0.5) * scalar(12u); }
        case 5u: { values[dst + i] = matrix_value(i, a, b); }
        case 6u: {
            let m = arg(8u);
            let n = arg(9u);
            let sample = i / (m * n);
            let index = i % (m * n);
            values[dst + i] = values[a + sample * m * n + (index % m) * n + index / m];
        }
        case 7u: { values[dst + arg(8u) + i] = scalar(12u); }
        case 8u: { values[dst + i] = extend_value(i, a); }
        case 9u, 11u: { values[dst + i] = values[a + i]; }
        case 10u: { copy_value(i, dst, a); }
        case 12u, 13u, 14u, 15u: {
            let bi = select(i, i % arg(6u), arg(8u) == 1u);
            let x = values[select(a, dst, op == 14u) + i];
            let y = values[b + bi];
            switch op {
                case 12u: { values[dst + i] = x + y; }
                case 13u, 14u: { values[dst + i] = x - y; }
                default: { values[dst + i] = x / y; }
            }
        }
        case 16u: { values[dst + i] = values[a + i] * scalar(12u); }
        case 17u: { values[dst + i] = values[a + i] * values[b + i] + values[c + i]; }
        case 18u: { values[dst + i] = max(0.0, values[a + i]); }
        case 19u: { values[dst + i] = select(0.0, values[b + i], values[a + i] > 0.0); }
        case 20u: { values[dst + i] = tanh(values[a + i]); }
        case 21u: { let x = values[a + i]; values[dst + i] = values[b + i] * (1.0 - x * x); }
        case 22u: { values[dst + i] = 1.0 / (1.0 + exp(-values[a + i])); }
        case 23u: { let x = values[a + i]; values[dst + i] = values[b + i] * x * (1.0 - x); }
        case 25u: { values[dst + i] = 2.0 * (values[b + i] - values[a + i]) / f32(arg(1u)); }
        case 29u: {
            let probability = values[b + i];
            values[dst + i] = select(-values[a + i] * f32(arg(8u)) / (f32(arg(1u)) * max(probability, 1e-30)), 0.0, probability <= 1e-30);
        }
        case 31u: {
            let probability = values[b + i];
            let pred = clamp(probability, 1e-7, 1.0 - 1e-7);
            let label_value = values[a + i];
            values[dst + i] = select((-label_value / pred + (1.0 - label_value) / (1.0 - pred)) / f32(arg(1u)), 0.0, pred != probability);
        }
        case 33u: {
            var total = 0.0;
            for (var batch = 0u; batch < arg(8u); batch++) { total = total + values[a + batch * arg(1u) + i]; }
            values[dst + i] = total / f32(arg(8u));
        }
        case 34u: { adam_update(i, dst, a, b, c); }
        case 35u: { values[dst + arg(8u)] = scalar(12u); }
        case 36u: { values[dst] = values[a + arg(8u)]; }
        case 38u: { dense_backward(i, dst, a, b, c); }
        case 42u: { validate_value(i); }
        case 44u: { values[dst + i] = attention_output(i); }
        case 46u: { attention_gradient(i, dst); }
        case 41u: { values[dst + i] = values[dst + i] * values[a]; }
        default: {}
    }
}

// Shared-weight dense matrix multiplication: each 8x8 tile reuses both operand tiles.
@compute @workgroup_size(8, 8)
fn matmul_tiled(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let rows = arg(1u) / arg(10u);
    let inner = arg(9u);
    let cols = arg(10u);
    var total = 0.0;
    for (var base = 0u; base < inner; base = base + 8u) {
        let ak = base + local.x;
        let bk = base + local.y;
        var av = 0.0;
        var bv = 0.0;
        if id.y < rows && ak < inner { let address = select(id.y * inner + ak, ak * rows + id.y, arg(18u) != 0u);
            av = values[arg(3u) + address]; }
        if bk < inner && id.x < cols { let address = select(bk * cols + id.x, id.x * inner + bk, arg(19u) != 0u);
            bv = values[arg(4u) + address]; }
        tile_a[local.y][local.x] = av;
        tile_b[local.y][local.x] = bv;
        workgroupBarrier();
        for (var k = 0u; k < 8u; k++) { total = total + tile_a[local.y][k] * tile_b[k][local.x]; }
        workgroupBarrier();
    }
    if id.y < rows && id.x < cols { values[arg(2u) + id.y * cols + id.x] = total; }
}

fn row_softmax(row: u32, lane: u32) {
    let width = arg(8u);
    let offset = row * width;
    let a = arg(3u);
    let b = arg(4u);
    let dst = arg(2u);
    let grad_offset = arg(5u);
    let op = arg(0u);
    if op == 27u {
        var local_dot = 0.0;
        for (var i = lane; i < width; i = i + 64u) { local_dot = local_dot + values[a + offset + i] * values[b + offset + i]; }
        let product = sum_group(local_dot, lane);
        for (var i = lane; i < width; i = i + 64u) { values[dst + offset + i] = values[a + offset + i] * (values[b + offset + i] - product); }
        return;
    }
    if op == 39u && arg(9u) != 0u {
        if lane == 0u {
            let x = values[a + row];
            let label_value = values[b + row];
            values[grad_offset + row] = (1.0 / (1.0 + exp(-x)) - label_value) / f32(arg(1u));
            values[dst + row] = max(x, 0.0) - x * label_value + log(1.0 + exp(-abs(x)));
        }
        return;
    }
    var local_max = -3.402823e38;
    for (var i = lane; i < width; i = i + 64u) { local_max = max(local_max, values[a + offset + i]); }
    let maximum = max_group(local_max, lane);
    var local_sum = 0.0;
    for (var i = lane; i < width; i = i + 64u) { local_sum = local_sum + exp(values[a + offset + i] - maximum); }
    let denominator = sum_group(local_sum, lane);
    if op == 39u {
        var mass = 0.0;
        var local_loss = 0.0;
        for (var i = lane; i < width; i = i + 64u) {
            let label_value = values[b + offset + i];
            mass = mass + label_value;
            local_loss = local_loss + label_value * (maximum - values[a + offset + i]);
        }
        let target_mass = sum_group(mass, lane);
        let loss = sum_group(local_loss, lane);
        for (var i = lane; i < width; i = i + 64u) {
            let prob = exp(values[a + offset + i] - maximum) / denominator;
            values[grad_offset + offset + i] = (target_mass * prob - values[b + offset + i]) / f32(arg(1u));
        }
        if lane == 0u { values[dst + row] = loss + target_mass * log(denominator); }
    } else {
        for (var i = lane; i < width; i = i + 64u) { values[dst + offset + i] = exp(values[a + offset + i] - maximum) / denominator; }
    }
}

// One workgroup per independent softmax/logits row or dot product.
@compute @workgroup_size(64)
fn rowwise(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.y * groups.x + group.x;
    if row >= arg(1u) { return; }
    if arg(0u) == 37u {
        let width = arg(8u);
        let a = arg(3u) + row * width;
        let b = arg(4u) + select(row * width, 0u, arg(9u) == 1u);
        var total = 0.0;
        for (var i = lane; i < width; i = i + 64u) { total = total + values[a + i] * values[b + i]; }
        let result = sum_group(total, lane);
        if lane == 0u { values[arg(2u) + row] = result; }
    } else if arg(0u) == 43u {
        attention_weights(row, lane);
    } else if arg(0u) == 45u {
        attention_score_gradient(row, lane);
    } else {
        row_softmax(row, lane);
    }
}

fn loss_value(op: u32, x: f32, y: f32) -> f32 {
    switch op {
        case 24u: { let delta = x - y; return delta * delta; }
        case 28u: { return -x * log(max(y, 1e-30)); }
        case 30u: { let pred = clamp(y, 1e-7, 1.0 - 1e-7); return -x * log(pred) - (1.0 - x) * log(1.0 - pred); }
        case 32u: { return x * x; }
        default: { return x; }
    }
}

// Workgroups reduce contiguous strided spans into partials; a second dispatch reduces the partials.
@compute @workgroup_size(64)
fn reduce(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let op = arg(0u);
    let index = group.y * groups.x + group.x;
    if index >= arg(8u) { return; }
    let n = arg(1u);
    let a = arg(3u);
    let b = arg(4u);
    var total = 0.0;
    for (var i = index * 64u + lane; i < n; i = i + arg(8u) * 64u) {
        var y = 0.0;
        if op == 24u || op == 28u || op == 30u { y = values[b + i]; }
        total = total + loss_value(op, values[a + i], y);
    }
    let result = sum_group(total, lane);
    if lane == 0u {
        if arg(9u) != 0u {
            values[arg(2u)] = select(result * scalar(12u), min(1.0, scalar(12u) / max(sqrt(result), 1e-30)), arg(9u) == 2u);
        } else {
            values[arg(2u) + index] = result;
        }
    }
}
