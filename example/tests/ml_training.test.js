import assert from "node:assert/strict";
import test from "node:test";

globalThis.__DEV__ = false;
const { Layer, TrainingContext } = await import("../../engine/src/ml/layer.js");
const { LayerType } = await import("../../engine/src/ml/ml_types.js");
const { Input } = await import("../../engine/src/ml/layers/input.js");
const { Tensor } = await import("../../engine/src/ml/math/tensor.js");
const { MLOps, MLOpsCPU } = await import("../../engine/src/ml/ops/ops.js");
const { Adam } = await import("../../engine/src/ml/optimizers/adam.js");
const { TrainingDemo } = await import("../samples/ml_models.js");

function run() {
  MLOps.compile();
  MLOps.run();
}

function close(actual, expected, tolerance = 1e-5) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} != ${expected}`);
}

function cleanup(root) {
  for (const id of Layer.get_subnet_layers(root)) {
    Layer.get(id).params?.dispose();
    Layer.destroy(id);
  }
  MLOps.reset();
}

for (const [activation, loss_type] of [
  ["RELU", "MSE"],
  ["TANH", "MSE"],
  ["SIGMOID", "BINARY_CROSS_ENTROPY"],
  ["SOFTMAX", "CROSS_ENTROPY"],
]) {
  test(`${activation} + ${loss_type}: every weight and bias matches central differences`, () => {
    const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
    Layer.set_subnet_context(root, new TrainingContext({ learning_rate: 0 }));
    const first = Layer.create(
      LayerType.FULLY_CONNECTED,
      { output_size: 2 },
      root,
      Tensor.create([0.5, -0.4, 0.2, 0.3, 0.6, -0.1], [3, 2])
    );
    const hidden = Layer.create(LayerType.TANH, {}, first);
    const second = Layer.create(
      LayerType.FULLY_CONNECTED,
      { output_size: 2 },
      hidden,
      Tensor.create([0.2, 0.3, -0.1, 0.4, 0.3, -0.1], [3, 2])
    );
    const head = Layer.create(LayerType[activation], {}, second);
    assert.ok(Layer.connect(hidden, head));
    const loss = Layer.create(LayerType[loss_type], {}, head);
    function evaluate(backward = false) {
      MLOps.reset();
      Input.add_sample_batch(
        Layer.get(root),
        Tensor.create([0.2, 0.4, -0.5, 1, 1, 0, 0.3, -0.8], [1, 2, 2], 2),
        Tensor.create([1, 0, 0, 1, 1, 0, 1, 0], [1, 2, 2], 2)
      );
      const predictions = Layer.forward(root);
      if (backward) Layer.backward(root, predictions);
      run();
      assert.equal(Layer.get(loss).loss.batched_length, 1);
      return Layer.get(loss).loss.data[0];
    }
    evaluate(true);
    const layers = [Layer.get(first), Layer.get(second)];
    const gradients = layers.map((layer) => layer.grad_params.data.slice());
    for (let index = 0; index < layers.length; index++) {
      const weights = layers[index].params.data;
      assert.equal(gradients[index].length, weights.length);
      for (let i = 0; i < weights.length; i++) {
        const old = weights[i];
        weights[i] = old + 0.001;
        const plus = evaluate();
        weights[i] = old - 0.001;
        const minus = evaluate();
        weights[i] = old;
        close(gradients[index][i], (plus - minus) / 0.002, 0.00015);
      }
    }
    cleanup(root);
  });
}

test("independent sink gradients accumulate into the shared trunk without clipping", () => {
  MLOps.reset();
  const root = Layer.create(LayerType.INPUT, { capacity: 2, batch_size: 2 });
  const trunk = Layer.create(
    LayerType.FULLY_CONNECTED,
    { output_size: 1 },
    root,
    Tensor.create([1, 0], [2, 1])
  );
  const head = Layer.create(
    LayerType.FULLY_CONNECTED,
    { output_size: 1 },
    trunk,
    Tensor.create([2, 0], [2, 1])
  );
  Layer.create(LayerType.MSE, {}, head);
  Layer.create(LayerType.MSE, {}, trunk);
  for (const x of [1, 2])
    Input.add_sample_batch(Layer.get(root), Tensor.create([x], [1]), Tensor.create([0], [1]));
  const predictions = Layer.forward(root);
  Layer.backward(root, predictions);
  run();
  assert.deepEqual(Array.from(predictions.data).sort(), [1, 2, 2, 4]);
  assert.deepEqual(Array.from(Layer.get(trunk).grad_params.data), [25, 15]);
  close(Layer.get(trunk).params.data[0], 0.75);
  cleanup(root);
});

test("softmax normalizes extreme logits by row and includes off-diagonal derivatives", () => {
  MLOps.reset();
  const values = Tensor.create([1000, 1000, -1000, -1001], [2, 2]).softmax();
  const grad = values.softmax_backward(Tensor.create([1, 0, 1, 1], [2, 2]));
  run();
  close(values.data[0], 0.5);
  close(values.data[2], 1 / (1 + Math.exp(-1)));
  close(grad.data[0], 0.25);
  close(grad.data[1], -0.25);
  close(grad.data[2], 0);
});

test("AdamW corrects moments per variable, including recycled tensor IDs", () => {
  MLOps.reset();
  const adam = new Adam();
  const a = Tensor.create([1], [1]);
  const b = Tensor.create([1], [1]);
  const grad = Tensor.create([2], [1]);
  for (const variable of [a, b]) adam.apply_gradients(variable, grad, 0.1, 0.2);
  run();
  close(a.data[0], 0.88);
  close(b.data[0], 0.88);
  const old_id = a.id;
  a.dispose();
  const replacement = Tensor.create([0], [1]);
  assert.equal(replacement.id, old_id);
  MLOps.runtime_store.reset();
  adam.apply_gradients(replacement, Tensor.create([-1], [1]), 0.1);
  run();
  close(replacement.data[0], 0.1);
  adam.dispose();
});

test("tape grows, rebases additional store offsets and preserves read snapshots", () => {
  MLOps.reset();
  const other = MLOps.new_op_store();
  const input = Tensor.create([2, 3], [2]);
  const result = MLOps.dot(input, input);
  for (let i = 0; i < 11000; i++) MLOps.write_tensor(input, 0, i);
  const snapshot = MLOps.read_tensor(input, 0);
  const scaled = other.scale(input, 2);
  other.write_tensor(input, 0, 5);
  run();
  assert.equal(result.data[0], 13);
  assert.equal(snapshot.data[0], 10999);
  assert.deepEqual(Array.from(scaled.data), [21998, 6]);
  assert.equal(input.data[0], 5);
  MLOps.delete_op_store(other);
});

test("ML scene converges on sine and all XOR rows, and releases persistent tensors", () => {
  MLOps.reset();
  const count = Tensor.persistent_flags.filter(Boolean).length;
  const random = Math.random;
  let state = 42;
  Math.random = () => (state = (1664525 * state + 1013904223) >>> 0) / 4294967296;
  const demo = new TrainingDemo();
  try {
    for (let i = 0; i < 500; i++) demo.tick(1 / 60);
    assert.ok(demo.sine.loss.loss.data[0] < 0.005);
    assert.ok(demo.xor.loss.loss.data[0] < 0.01);
    demo.xor.output.cached_output.data.forEach((p, i) => close(p, demo.xor_y[i], 0.02));
  } finally {
    Math.random = random;
    demo.destroy();
    MLOps.reset();
  }
  assert.equal(Tensor.persistent_flags.filter(Boolean).length, count);
});

test("saturated sigmoid and softmax retain finite, nonzero logit gradients", () => {
  for (const binary of [true, false]) {
    const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
    const dense = Layer.create(
      LayerType.FULLY_CONNECTED,
      { output_size: 2 },
      root,
      Tensor.create([1000, -1000, 0, 0], [2, 2])
    );
    const activation = Layer.create(binary ? LayerType.SIGMOID : LayerType.SOFTMAX, {}, dense);
    const loss = Layer.create(
      binary ? LayerType.BINARY_CROSS_ENTROPY : LayerType.CROSS_ENTROPY,
      {},
      activation
    );
    Input.add_sample_batch(Layer.get(root), Tensor.create([1], [1]), Tensor.create([0, 1], [2]));
    Layer.forward(root);
    Layer.backward(root);
    run();
    close(Layer.get(loss).loss.data[0], binary ? 1000 : 2000);
    close(Layer.get(dense).grad_params.data[0], binary ? 0.5 : 1);
    cleanup(root);
  }
});

test("tied weights receive a single Adam update for the sum of both gradients", () => {
  const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
  const optimizer = new Adam();
  Layer.set_subnet_context(root, new TrainingContext({ optimizer }));
  const weights = Tensor.create([1, 0], [2, 1]);
  for (let i = 0; i < 2; i++) {
    const dense = Layer.create(LayerType.FULLY_CONNECTED, { output_size: 1 }, root, weights);
    Layer.create(LayerType.MSE, {}, dense);
  }
  Input.add_sample_batch(Layer.get(root), Tensor.create([2], [1]), Tensor.create([0], [1]));
  Layer.forward(root);
  Layer.backward(root);
  run();
  close(weights.data[0], 0.99);
  close(optimizer.m.get(weights.id).data[0], 1.6);
  optimizer.dispose();
  cleanup(root);
});

test("wide dense batch retains only a single weight gradient matrix", () => {
  const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
  const dense = Layer.create(LayerType.FULLY_CONNECTED, { output_size: 256 }, root);
  Layer.create(LayerType.MSE, {}, dense);
  const input = Tensor.zeros([512], 32);
  input.data.fill(1);
  Input.add_sample_batch(Layer.get(root), input, Tensor.zeros([256], 32));
  Layer.forward(root);
  Layer.backward(root);
  run();
  assert.equal(Layer.get(dense).grad_params.data.length, 513 * 256);
  assert.ok(Layer.get(dense).grad_params.data.every(Number.isFinite));
  cleanup(root);
});

test("probability losses and their derivatives use the same full-batch reduction", () => {
  MLOps.reset();
  const output = Tensor.create([0.25, 0.75, 0.5, 0.5], [2], 2);
  const target = Tensor.create([0, 1, 1, 0], [2], 2);
  const categorical = MLOps.cross_entropy_loss(target, output);
  const binary = MLOps.binary_cross_entropy_loss(target, output);
  const categorical_grad = MLOps.cross_entropy_loss_prime(target, output);
  const binary_grad = MLOps.binary_cross_entropy_loss_prime(target, output);
  run();
  const mean = -(Math.log(0.75) + Math.log(0.5)) / 2;
  close(categorical.data[0], mean);
  close(binary.data[0], mean);
  close(categorical_grad.data[1], -2 / 3);
  close(binary_grad.data[1], -1 / 3);
  close(binary_grad.data[3], 0.5);
});

test("explicit reverse seeds are split in forward sink order", () => {
  MLOps.reset();
  const root = Layer.create(LayerType.INPUT, { capacity: 1, batch_size: 1 });
  const heads = [2, 3].map((weight) =>
    Layer.create(
      LayerType.FULLY_CONNECTED,
      { output_size: 1 },
      root,
      Tensor.create([weight, 0], [2, 1])
    )
  );
  Input.add_sample_batch(
    Layer.get(root),
    Tensor.create([1, 2], [1], 2),
    Tensor.create([0, 0], [1], 2)
  );
  const outputs = Layer.forward(root);
  Layer.backward(root, Tensor.create([1, 2, 3, 4], [1], 4));
  run();
  for (const id of heads) {
    const layer = Layer.get(id);
    const first = layer.cached_output.data[0] === outputs.data[0];
    close(layer.grad_params.data[0], first ? 5 : 11);
    close(layer.grad_params.data[1], first ? 3 : 7);
  }
  cleanup(root);
});

test("reset restarts both networks and retires their optimizer state", () => {
  MLOps.reset();
  const count = Tensor.persistent_flags.filter(Boolean).length;
  const demo = new TrainingDemo();
  try {
    for (let i = 0; i < 3; i++) {
      demo.tick(1 / 60);
      demo.tick(1 / 60);
      const old = [demo.sine, demo.xor];
      demo.reset();
      assert.equal(demo.step, 0);
      for (const model of old) assert.equal(model.optimizer.m.size, 0);
      demo.tick(1 / 60);
      assert.equal(demo.step, 1);
      for (const model of [demo.sine, demo.xor]) {
        assert.ok(Number.isFinite(model.loss.loss.data[0]));
        for (const layer of model.connections)
          assert.equal(model.optimizer.steps.get(layer.params.id), 1);
      }
    }
  } finally {
    demo.destroy();
    MLOps.reset();
  }
  assert.equal(Tensor.persistent_flags.filter(Boolean).length, count);
});

test("explicit CPU backend scopes keep independent live demos and inference isolated", () => {
  MLOps.reset();
  const count = Tensor.persistent_flags.filter(Boolean).length;
  const a = new TrainingDemo({ backend: MLOpsCPU, seed: 21, live_inference: true });
  const b = new TrainingDemo({ backend: MLOpsCPU, seed: 21, live_inference: true });
  try {
    a.tick(1 / 60);
    const prior = a.sine.output.cached_output.data.slice();
    b.tick(1 / 60);
    assert.deepEqual(a.sine.output.cached_output.data, prior);
    assert.deepEqual(b.sine.output.cached_output.data, prior);
    const input = Tensor.create([-0.25, 0.5], [1, 1], 2);
    const weights = a.sine.connections[0].params.data.slice();
    const prediction = a.mastermind.infer(input, a.sine.id);
    assert.equal(prediction.batched_length, 2);
    assert.deepEqual(a.sine.connections[0].params.data, weights);
    // Feeding an inference result into the next inference preserves its input lifetime.
    const chained = a.mastermind.infer(prediction, a.sine.id);
    assert.equal(chained.batched_length, 2);
    assert.ok(chained.data.every(Number.isFinite));
    input.dispose();
  } finally {
    a.destroy();
    b.destroy();
    MLOps.reset();
  }
  assert.equal(Tensor.persistent_flags.filter(Boolean).length, count);
});
