// Attention tape kernels use the same packed tensor arena and token-major layout.
fn attention_pair_index(row: u32, key: u32, head_stride: u32, batch_stride: u32) -> u32 {
    let query = row % arg(8u);
    let head = row / arg(8u) % arg(10u);
    let batch = row / (arg(8u) * arg(10u));
    return batch * batch_stride + head * head_stride + query * arg(9u) + key;
}

fn attention_pair_valid(row: u32, key: u32) -> bool {
    let masked = arg(28u) & 1u;
    if masked == 0u { return true; }
    return values[arg(6u) + attention_pair_index(row, key, arg(14u), arg(15u))] > 0.0;
}

fn attention_pair_score(row: u32, key: u32) -> f32 {
    let query = row % arg(8u);
    let head = row / arg(8u) % arg(10u);
    let batch = row / (arg(8u) * arg(10u));
    let width = arg(11u);
    let stride = arg(10u) * width;
    let qi = arg(3u) + (batch * arg(8u) + query) * stride + head * width;
    let ki = arg(4u) + (batch * arg(9u) + key) * stride + head * width;
    var total = 0.0;
    for (var d = 0u; d < width; d++) {
        total = total + (values[qi + d] * values[ki + d]);
    }
    var bias = 0.0;
    let biased = arg(28u) & 2u;
    if biased != 0u {
        bias = values[arg(7u) + attention_pair_index(row, key, arg(16u), arg(17u))];
    }
    return ml_attention_score(total, width, bias);
}

fn attention_weights(row: u32, lane: u32) {
    let keys = arg(9u);
    let offset = arg(22u) + row * keys;
    var local_max = -3.402823e38;
    for (var key = lane; key < keys; key = key + 64u) {
        if attention_pair_valid(row, key) {
            let score = attention_pair_score(row, key);
            values[offset + key] = score;
            local_max = max(local_max, score);
        }
    }
    let maximum = max_group(local_max, lane);
    var local_sum = 0.0;
    for (var key = lane; key < keys; key = key + 64u) {
        var weight = 0.0;
        if attention_pair_valid(row, key) {
            weight = ml_attention_exp(values[offset + key], maximum);
        }
        values[offset + key] = weight;
        local_sum = local_sum + (weight);
    }
    let denominator = sum_group(local_sum, lane);
    for (var key = lane; key < keys; key = key + 64u) {
        values[offset + key] = values[offset + key] / (max(denominator, 1e-30));
    }
}

fn attention_output(index: u32) -> f32 {
    let width = arg(12u) * arg(10u);
    let query = index / width % arg(8u);
    let head = index % width / arg(12u);
    let batch = index / (width * arg(8u));
    let channel = index % width;
    let row = (batch * arg(10u) + head) * arg(8u) + query;
    let vi = arg(5u) + batch * arg(9u) * width + channel;
    var total = 0.0;
    for (var key = 0u; key < arg(9u); key++) {
        total = total + (values[arg(22u) + row * arg(9u) + key] * values[vi + key * width]);
    }
    return total;
}

fn attention_score_gradient(row: u32, lane: u32) {
    let query = row % arg(8u);
    let head = row / arg(8u) % arg(10u);
    let batch = row / (arg(8u) * arg(10u));
    let width = arg(12u);
    let stride = width * arg(10u);
    let gi = arg(18u) + (batch * arg(8u) + query) * stride + head * width;
    let vi = arg(5u) + batch * arg(9u) * stride + head * width;
    let offset = row * arg(9u);
    var local_dot = 0.0;
    for (var key = lane; key < arg(9u); key = key + 64u) {
        var dot_product = 0.0;
        for (var d = 0u; d < width; d++) {
            dot_product = dot_product + (values[gi + d] * values[vi + key * stride + d]);
        }
        values[arg(23u) + offset + key] = dot_product;
        local_dot = local_dot + (dot_product * values[arg(22u) + offset + key]);
    }
    let dot_mean = sum_group(local_dot, lane);
    for (var key = lane; key < arg(9u); key = key + 64u) {
        let i = offset + key;
        values[arg(23u) + i] = values[arg(22u) + i] * (values[arg(23u) + i] - dot_mean);
    }
}

fn attention_q_gradient(index: u32) -> f32 {
    let width = arg(11u) * arg(10u);
    let query = index / width % arg(8u);
    let head = index % width / arg(11u);
    let batch = index / (width * arg(8u));
    let row = (batch * arg(10u) + head) * arg(8u) + query;
    let ki = arg(4u) + batch * arg(9u) * width + index % width;
    var total = 0.0;
    for (var key = 0u; key < arg(9u); key++) {
        total = total + (values[arg(23u) + row * arg(9u) + key] * values[ki + key * width]);
    }
    return total * inverseSqrt(f32(arg(11u)));
}

fn attention_kv_gradient(index: u32, is_value: bool) -> f32 {
    let head_width = select(arg(11u), arg(12u), is_value);
    let width = head_width * arg(10u);
    let key = index / width % arg(9u);
    let batch = index / (width * arg(9u));
    let head = index % width / head_width;
    let source = select(arg(3u), arg(18u), is_value) + batch * arg(8u) * width + index % width;
    let weights = select(arg(23u), arg(22u), is_value) + (batch * arg(10u) + head) * arg(8u) * arg(9u) + key;
    var total = 0.0;
    for (var query = 0u; query < arg(8u); query++) {
        total = total + (values[weights + query * arg(9u)] * values[source + query * width]);
    }
    return total * select(inverseSqrt(f32(arg(11u))), 1.0, is_value);
}

fn attention_bias_gradient(index: u32) -> f32 {
    let row_width = arg(8u) * arg(9u);
    let head = select(0u, index / row_width % arg(10u), arg(16u) > 0u);
    let batch = index / max(arg(17u), 1u);
    var first_head = head;
    var last_head = head + 1u;
    var first_batch = batch;
    var last_batch = batch + 1u;
    if arg(16u) == 0u { first_head = 0u; last_head = arg(10u); }
    if arg(17u) == 0u { first_batch = 0u; last_batch = arg(13u); }
    var total = 0.0;
    for (var b = first_batch; b < last_batch; b++) {
        for (var h = first_head; h < last_head; h++) {
            total = total + (values[arg(23u) + (b * arg(10u) + h) * row_width + index % row_width]);
        }
    }
    return total;
}

fn attention_gradient(index: u32, dst: u32) {
    var i = index;
    if i < arg(24u) { values[dst + i] = attention_q_gradient(i); return; }
    i = i - (arg(24u));
    if i < arg(25u) { values[arg(19u) + i] = attention_kv_gradient(i, false); return; }
    i = i - (arg(25u));
    if i < arg(26u) { values[arg(20u) + i] = attention_kv_gradient(i, true); return; }
    i = i - (arg(26u));
    values[arg(21u) + i] = attention_bias_gradient(i);
}
