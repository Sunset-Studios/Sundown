/** Validate token-major Q/K/V matrices and optional attention masks/score biases. */
export function attention_shape(q, k, v, heads, mask = null, bias = null, grad = null) {
  const [queries, width] = q.shape;
  const [keys, key_width] = k.shape;
  const [value_tokens, value_width] = v.shape;
  const batches = q.batch_size;
  if (
    [q, k, v].some((t) => t.shape.length !== 2 || t.batch_size !== batches) ||
    !Number.isInteger(heads) ||
    heads < 1 ||
    key_width !== width ||
    keys !== value_tokens ||
    width % heads !== 0 ||
    value_width % heads !== 0
  ) {
    throw new RangeError(
      "Attention expects matching token-major [tokens, heads * channels] tensors"
    );
  }
  for (const t of [mask, bias]) {
    if (!t) continue;
    const valid_shape =
      (t.shape.length === 2 && t.shape[0] === queries && t.shape[1] === keys) ||
      (t.shape.length === 3 &&
        t.shape[0] === heads &&
        t.shape[1] === queries &&
        t.shape[2] === keys);
    if (!valid_shape || (t.batch_size !== 1 && t.batch_size !== batches))
      throw new RangeError(
        "Attention masks and biases require [queries, keys] or [heads, queries, keys], broadcastable batch"
      );
  }
  if (
    grad &&
    (grad.shape.length !== 2 ||
      grad.shape[0] !== queries ||
      grad.shape[1] !== value_width ||
      grad.batch_size !== batches)
  )
    throw new RangeError("Invalid attention output gradient shape");
  return {
    queries,
    keys,
    width,
    value_width,
    heads,
    batches,
    head_width: width / heads,
    value_head: value_width / heads,
  };
}

function pair_index(tensor, head, batch, query, key, shape) {
  return (
    (tensor.batch_size === 1 ? 0 : batch * tensor.size) +
    (tensor.shape.length === 2 ? 0 : head * shape.queries * shape.keys) +
    query * shape.keys +
    key
  );
}

function attention_weights(q, k, mask, bias, shape, batch, head, query, scores) {
  const { queries, keys, width, head_width } = shape;
  const query_offset = (batch * queries + query) * width + head * head_width;
  const q_data = q.data;
  const k_data = k.data;
  const mask_data = mask?.data;
  const bias_data = bias?.data;
  const scale = 1 / Math.sqrt(head_width);
  let maximum = -Infinity;
  for (let key = 0; key < keys; key++) {
    if (mask_data && !(mask_data[pair_index(mask, head, batch, query, key, shape)] > 0)) {
      scores[key] = -Infinity;
      continue;
    }
    const key_offset = (batch * keys + key) * width + head * head_width;
    let dot = 0;
    for (let d = 0; d < head_width; d++) dot += q_data[query_offset + d] * k_data[key_offset + d];
    const score =
      dot * scale + (bias_data ? bias_data[pair_index(bias, head, batch, query, key, shape)] : 0);
    scores[key] = score;
    maximum = Math.max(maximum, score);
  }
  if (maximum === -Infinity) {
    scores.fill(0);
    return;
  }
  let denominator = 0;
  for (let key = 0; key < keys; key++) {
    scores[key] = Math.exp(scores[key] - maximum);
    denominator += scores[key];
  }
  for (let key = 0; key < keys; key++) scores[key] /= denominator;
}

/** CPU reference for finite, masked scaled dot-product attention and its vector-Jacobian product. */
export function attention_cpu(
  output,
  q,
  k,
  v,
  heads,
  mask,
  bias,
  grad = null,
  grad_k = null,
  grad_v = null,
  grad_bias = null
) {
  const shape = attention_shape(q, k, v, heads, mask, bias, grad);
  const { queries, keys, width, value_width, batches, head_width, value_head } = shape;
  const scores = new Float64Array(keys);
  const score_grad = grad ? new Float64Array(keys) : null;
  const result = output.data;
  const q_data = q.data;
  const k_data = k.data;
  const v_data = v.data;
  const g = grad?.data;
  const gk = grad_k?.data;
  const gv = grad_v?.data;
  const gb = grad_bias?.data;
  const scale = 1 / Math.sqrt(head_width);
  result.fill(0);
  gk?.fill(0);
  gv?.fill(0);
  gb?.fill(0);
  for (let b = 0; b < batches; b++) {
    for (let h = 0; h < heads; h++) {
      for (let i = 0; i < queries; i++) {
        attention_weights(q, k, mask, bias, shape, b, h, i, scores);
        const output_offset = (b * queries + i) * value_width + h * value_head;
        const query_offset = (b * queries + i) * width + h * head_width;
        if (!grad) {
          for (let d = 0; d < value_head; d++) {
            let total = 0;
            for (let j = 0; j < keys; j++)
              total += scores[j] * v_data[(b * keys + j) * value_width + h * value_head + d];
            result[output_offset + d] = total;
          }
          continue;
        }
        let dot_mean = 0;
        for (let j = 0; j < keys; j++) {
          const value_offset = (b * keys + j) * value_width + h * value_head;
          let dot = 0;
          for (let d = 0; d < value_head; d++) {
            dot += g[output_offset + d] * v_data[value_offset + d];
            gv[value_offset + d] += scores[j] * g[output_offset + d];
          }
          score_grad[j] = dot;
          dot_mean += scores[j] * dot;
        }
        for (let j = 0; j < keys; j++) {
          const key_offset = (b * keys + j) * width + h * head_width;
          const ds = scores[j] * (score_grad[j] - dot_mean);
          if (gb) gb[pair_index(bias, h, b, i, j, shape)] += ds;
          for (let d = 0; d < head_width; d++) {
            result[query_offset + d] += ds * k_data[key_offset + d] * scale;
            gk[key_offset + d] += ds * q_data[query_offset + d] * scale;
          }
        }
      }
    }
  }
  for (const data of [result, gk, gv, gb]) {
    if (data?.some((value) => !Number.isFinite(value)))
      throw new Error("Non-finite CPU attention output");
  }
}
