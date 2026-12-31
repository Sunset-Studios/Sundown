// Scaled dot-product attention building blocks, independent of storage layout.
fn ml_attention_score(dot_product: f32, head_width: u32, bias: f32) -> f32 {
    return dot_product * inverseSqrt(f32(head_width)) + bias;
}

fn ml_attention_exp(score: f32, row_max: f32) -> f32 {
    return exp(score - row_max);
}

// The state is (maximum, shifted exponential sum). Initialize with any maximum and zero sum.
fn ml_attention_online_update(state: vec2f, score: f32) -> vec2f {
    if state.y == 0.0 { return vec2f(score, 1.0); }
    let maximum = max(state.x, score);
    return vec2f(maximum, state.y * ml_attention_exp(state.x, maximum) + ml_attention_exp(score, maximum));
}
