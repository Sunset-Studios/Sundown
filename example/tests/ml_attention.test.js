import assert from "node:assert/strict";
import test from "node:test";
globalThis.__DEV__ = false;
const { MLOps, MLOpsCPU } = await import("../../engine/src/ml/ops/ops.js");
const { Tensor } = await import("../../engine/src/ml/math/tensor.js");
const { Layer, TrainingContext } = await import("../../engine/src/ml/layer.js");
const { LayerType } = await import("../../engine/src/ml/ml_types.js");
const { Input } = await import("../../engine/src/ml/layers/input.js");

function run() {
  MLOps.compile();
  MLOps.run();
}

const close = (a, b, tolerance = 1e-5) => {
  assert.ok(Math.abs(a - b) < tolerance, `${a} != ${b}`);
};

test("attention supports unequal sequence lengths, masks, bias and stable logits", () => {
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  const q = Tensor.create([1000, -1000, 2000, -2000], [2, 2]);
  const k = Tensor.create([1000, -1000, -1000, 1000, 0, 0], [3, 2]);
  const v = Tensor.create([7, 3, 9, 4, 2, 5], [3, 2]);
  const bias = Tensor.create([0, 1, 2, 3, 4, 5], [2, 3]);
  const mask = Tensor.create([1, 1, 0, 0, 0, 0], [2, 3]);
  const out = MLOps.scaled_dot_product_attention(q, k, v, 1, { mask, bias });
  const grad = MLOps.scaled_dot_product_attention_backward(
    q,
    k,
    v,
    Tensor.create([1, 2, 3, 4], [2, 2]),
    1,
    { mask, bias }
  );
  run();
  assert.deepEqual(Array.from(out.data), [7, 3, 0, 0]);
  assert.deepEqual(Array.from(grad.query.data), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(grad.value.data), [1, 2, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(grad.bias.data), [0, 0, 0, 0, 0, 0]);
  assert.throws(() => MLOps.scaled_dot_product_attention(q, k, v, 3), /matching token-major/);
  assert.throws(
    () => MLOps.scaled_dot_product_attention(q, k, v, 1, { mask: v }),
    /masks and biases/
  );
  MLOps.reset();
});

test("multihead attention Q/K/V and broadcast bias gradients match central differences", () => {
  MLOps.set_backend(MLOpsCPU);
  const batches = 2;
  const input = [
    Float32Array.from({ length: 2 * 2 * 4 }, (_, i) => Math.sin(i * 0.31)),
    Float32Array.from({ length: 2 * 3 * 4 }, (_, i) => Math.cos(i * 0.53)),
    Float32Array.from({ length: 2 * 3 * 2 }, (_, i) => Math.sin(i * 0.37)),
    Float32Array.from({ length: 2 * 3 }, (_, i) => Math.cos(i * 0.71)),
  ];
  const gradient = Float32Array.from({ length: 2 * 2 * 2 }, (_, i) => Math.sin(i * 0.83));
  const evaluate = (backward = false) => {
    MLOps.reset();
    const q = Tensor.create(input[0], [2, 4], batches);
    const k = Tensor.create(input[1], [3, 4], batches);
    const v = Tensor.create(input[2], [3, 2], batches);
    const bias = Tensor.create(input[3], [2, 3]);
    const mask = Tensor.create([1, 0, 1, 0, 1, 1], [2, 3]);
    const out = MLOps.scaled_dot_product_attention(q, k, v, 2, { mask, bias });
    const grad = backward
      ? MLOps.scaled_dot_product_attention_backward(
          q,
          k,
          v,
          Tensor.create(gradient, [2, 2], batches),
          2,
          { mask, bias }
        )
      : null;
    run();
    if (backward) return [grad.query, grad.key, grad.value, grad.bias].map((g) => g.data.slice());
    return out.data.reduce((sum, y, i) => sum + y * gradient[i], 0);
  };
  const actual = evaluate(true);
  for (let t = 0; t < input.length; t++) {
    for (let i = 0; i < input[t].length; i++) {
      const original = input[t][i];
      input[t][i] = original + 0.001;
      const plus = evaluate();
      input[t][i] = original - 0.001;
      const minus = evaluate();
      input[t][i] = original;
      close(actual[t][i], (plus - minus) / 0.002, 0.00015);
    }
  }
  MLOps.reset();
});

test("trainable self-attention layer projects and differentiates all four parameter matrices", () => {
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
  Layer.set_subnet_context(root, new TrainingContext({ learning_rate: 0 }));
  const params = Tensor.create(
    Float32Array.from({ length: 4 * 3 * 2 }, (_, i) => Math.cos(i * 0.43) * 0.3),
    [4, 3, 2]
  );
  const attention = Layer.create(LayerType.MULTIHEAD_ATTENTION, { heads: 2 }, root, params);
  const loss = Layer.create(LayerType.MSE, {}, attention);
  const evaluate = (backward = false) => {
    MLOps.reset();
    Input.add_sample_batch(
      Layer.get(root),
      Tensor.create([0.2, 0.7, -0.4, 0.1, 0.6, -0.5], [3, 2]),
      Tensor.create([0.1, 0.3, 0.6, -0.2, 0.4, 0.1], [3, 2])
    );
    const predictions = Layer.forward(root);
    if (backward) Layer.backward(root, predictions);
    run();
    return Layer.get(loss).loss.data[0];
  };
  evaluate(true);
  const analytic = Layer.get(attention).grad_params.data.slice();
  const weights = params.data;
  for (let i = 0; i < weights.length; i++) {
    const original = weights[i];
    weights[i] = original + 0.001;
    const plus = evaluate();
    weights[i] = original - 0.001;
    const minus = evaluate();
    weights[i] = original;
    close(analytic[i], (plus - minus) / 0.002, 0.00015);
  }
  for (const id of Layer.get_subnet_layers(root)) {
    Layer.get(id).params?.dispose();
    Layer.destroy(id);
  }
  MLOps.reset();
});
