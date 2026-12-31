import { MLOps, MLOpsCPU } from "../../engine/src/ml/ops/ops.js";
import { MLOpsGPU } from "../../engine/src/ml/ops/gpu_backend.js";
import { Tensor } from "../../engine/src/ml/math/tensor.js";
import { TrainingDemo } from "../samples/ml_models.js";
import { MLOpType } from "../../engine/src/ml/ops/op_types.js";
import { MultiheadAttention } from "../../engine/src/ml/layers/multihead_attention.js";
import { Adam } from "../../engine/src/ml/optimizers/adam.js";

const assert = (value, message) => {
  if (!value) throw new Error(message);
};
const close = (a, b, label, tolerance = 3e-5) => {
  assert(a.length === b.length, label + " length");
  for (let i = 0; i < a.length; i++)
    assert(
      Math.abs(a[i] - b[i]) <= tolerance * Math.max(1, Math.abs(b[i])),
      `${label}[${i}]: ${a[i]} != ${b[i]}`
    );
};

function operation_fixture(backend) {
  MLOps.set_backend(backend);
  MLOps.reset();
  const x = Tensor.create([-0.4, 0.2, 1, 0.7, -0.8, 0.1, 0.3, 0.6], [2, 2], 2);
  const y = Tensor.create([0.2, 0.4, 0.8, 1.2], [2, 2]);
  const g = Tensor.create([0.3, -0.2, 0.1, 0.4, -0.2, 0.5, 0.1, -0.4], [2, 2], 2);
  const target = Tensor.create([0, 1, 1, 0, 0.2, 0.8, 0, 1], [2, 2], 2);
  const b = Tensor.create([1, 2, -0.3, 0.4, 0.1, -0.7, 3, 0.2], [2, 2], 2);
  const result = {};
  result.zero = MLOps.create_zero_tensor([3], 2);
  result.mul = x.mat_mul(y);
  result.batched_mul = x.mat_mul(b);
  result.transpose = x.transpose();
  result.extend = x.extend([1, 2], 1.25);
  result.extend_rank3 = Tensor.create([1, 2, 3, 4, 5, 6, 7, 8], [2, 2, 2]).extend([1, 0, 1], -0.5);
  result.reshape = x.reshape([4]);
  result.clone = x.clone();
  result.add = x.add(y);
  result.sub = x.sub(y);
  result.div = x.div(y);
  result.scale = x.scale(0.3);
  result.dot = MLOps.dot(x, y);
  result.fma = MLOps.fused_mul_add(x, b, g);
  result.relu = x.relu();
  result.relu_grad = x.relu_backward(g);
  result.tanh = x.tanh();
  result.tanh_grad = result.tanh.tanh_backward(g);
  result.sigmoid = x.sigmoid();
  result.sigmoid_grad = result.sigmoid.sigmoid_backward(g);
  result.softmax = x.softmax();
  result.softmax_grad = result.softmax.softmax_backward(g);
  result.mse = MLOps.mse_loss(target, result.sigmoid);
  result.mse_grad = MLOps.mse_loss_prime(target, result.sigmoid);
  result.ce = MLOps.cross_entropy_loss(target, result.softmax);
  result.ce_grad = MLOps.cross_entropy_loss_prime(target, result.softmax);
  result.bce = MLOps.binary_cross_entropy_loss(target, result.sigmoid);
  result.bce_grad = MLOps.binary_cross_entropy_loss_prime(target, result.sigmoid);
  const logits = Tensor.create([1000, -1000, -1000, 1000, 0, 0, -1, 1], [2, 2], 2);
  result.logits_grad = Tensor.zeros(logits.shape, logits.batch_size);
  result.logits = MLOps.runtime_store.logits_loss(
    logits,
    target,
    result.logits_grad,
    false,
    false,
    0
  );
  result.binary_logits_grad = Tensor.zeros(logits.shape, logits.batch_size);
  result.binary_logits = MLOps.runtime_store.logits_loss(
    logits,
    target,
    result.binary_logits_grad,
    true,
    false,
    0
  );
  result.clip = x.clone();
  result.clip.clip_l2_norm(0.5);
  result.mean = x.batch_reduce_mean();
  result.copy = x.clone();
  result.copy.copy(result.copy, 2, 5, 0);
  result.copy.copy(result.copy, 0, 3, 3);
  result.copy.copy(y, 4, 2, 1);
  result.fill = x.clone();
  result.fill.fill(4, 2, 3);
  result.sub_assign = x.clone();
  result.sub_assign.sub_assign(y);
  result.adam = x.clone();
  result.m = Tensor.zeros(x.shape, x.batch_size);
  result.v = Tensor.zeros(x.shape, x.batch_size);
  for (let step = 1; step <= 2; step++)
    result.adam.adam_moment_update(result.m, result.v, g, 0.9, 0.999, step, 1e-8, 0.01);
  result.write = x.clone();
  MLOps.write_tensor(result.write, 3, 10);
  result.read = MLOps.read_tensor(result.write, 3);
  MLOps.write_tensor(result.write, 3, 12);
  const dense = Tensor.create([0.1, 0.2, 1, 0.3, 0.4, 1, 0.5, 0.6, 1, 0.7, 0.8, 1], [2, 3], 2);
  const weights = Tensor.create([1, 2, 3, 4, 5, 6], [3, 2]);
  result.dense_weights = Tensor.zeros([3, 2]);
  result.dense_input = MLOps.runtime_store.dense_backward(dense, weights, g, result.dense_weights);
  const big_input = Tensor.create(
    Float32Array.from({ length: 257 * 33 }, (_, i) => Math.sin(i * 0.123)),
    [1, 33],
    257
  );
  const big_weights = Tensor.create(
    Float32Array.from({ length: 33 * 65 }, (_, i) => Math.cos(i * 0.131)),
    [33, 65]
  );
  const big_grad = Tensor.create(
    Float32Array.from({ length: 257 * 65 }, (_, i) => Math.sin(i * 0.718)),
    [1, 65],
    257
  );
  result.big_grad_weights = Tensor.zeros([33, 65]);
  result.big_grad_input = MLOps.runtime_store.dense_backward(
    big_input,
    big_weights,
    big_grad,
    result.big_grad_weights
  );
  const wide = Tensor.create(
    Float32Array.from({ length: 11 * 19 }, (_, i) => Math.sin(i * 0.5)),
    [11, 19]
  );
  const right = Tensor.create(
    Float32Array.from({ length: 19 * 13 }, (_, i) => Math.cos(i * 0.3)),
    [19, 13]
  );
  result.tiled_edges = wide.mat_mul(right);
  const large = Tensor.create(
    Float32Array.from({ length: 17001 }, (_, i) => Math.sin(i * 0.1)),
    [17001]
  );
  result.large_reduction = MLOps.mse_loss(large, large.scale(2));
  result.wide_softmax = large.softmax();

  // Independent windows, unequal query/key lengths, two heads and value width.
  const aq = Tensor.create(
    Float32Array.from({ length: 2 * 3 * 4 }, (_, i) => Math.sin(i * 0.37) * 2),
    [3, 4],
    2
  );
  const ak = Tensor.create(
    Float32Array.from({ length: 2 * 5 * 4 }, (_, i) => Math.cos(i * 0.43) * 2),
    [5, 4],
    2
  );
  const av = Tensor.create(
    Float32Array.from({ length: 2 * 5 * 6 }, (_, i) => Math.sin(i * 0.51)),
    [5, 6],
    2
  );
  const ag = Tensor.create(
    Float32Array.from({ length: 2 * 3 * 6 }, (_, i) => Math.cos(i * 0.73)),
    [3, 6],
    2
  );
  const mask = Tensor.create(
    Float32Array.from({ length: 15 }, (_, i) => Number(i >= 5 && i % 3 !== 1)),
    [3, 5]
  );
  const bias = Tensor.create(
    Float32Array.from({ length: 2 * 2 * 3 * 5 }, (_, i) => Math.sin(i * 0.73) * 3),
    [2, 3, 5],
    2
  );
  result.attention = MLOps.scaled_dot_product_attention(aq, ak, av, 2, { mask, bias });
  const a_grad = MLOps.scaled_dot_product_attention_backward(aq, ak, av, ag, 2, { mask, bias });
  result.attention_q = a_grad.query;
  result.attention_k = a_grad.key;
  result.attention_v = a_grad.value;
  result.attention_bias = a_grad.bias;
  const broadcast_bias = Tensor.create(
    Float32Array.from({ length: 15 }, (_, i) => Math.sin(i * 0.7)),
    [3, 5]
  );
  result.attention_broadcast_bias = MLOps.scaled_dot_product_attention_backward(aq, ak, av, ag, 2, {
    bias: broadcast_bias,
  }).bias;
  result.attention_unmasked = MLOps.scaled_dot_product_attention(aq, ak, av, 2);
  const large_q = Tensor.create([1000, -1000], [1, 2]);
  const large_k = Tensor.create([1000, -1000, -1000, 1000], [2, 2]);
  result.attention_stable = MLOps.scaled_dot_product_attention(
    large_q,
    large_k,
    Tensor.create([7, 9], [2, 1])
  );

  const aq_long = Tensor.create([0.3, -0.5, 0.7, 0.2], [2, 2]);
  const ak_long = Tensor.create(
    Float32Array.from({ length: 129 * 2 }, (_, i) => Math.cos(i * 0.53)),
    [129, 2]
  );
  const av_long = Tensor.create(
    Float32Array.from({ length: 129 * 3 }, (_, i) => Math.sin(i * 0.271)),
    [129, 3]
  );
  const ag_long = Tensor.create([0.2, 0.3, 0.1, -0.4, 0.5, 0.7], [2, 3]);
  result.attention_long = aq_long.scaled_dot_product_attention(ak_long, av_long);
  const long_grad = aq_long.scaled_dot_product_attention_backward(ak_long, av_long, ag_long);
  result.attention_q_long = long_grad.query;
  result.attention_k_long = long_grad.key;
  result.attention_v_long = long_grad.value;

  const types = new Set();
  for (let i = 0; i < MLOps.runtime_store.ops.length; i++)
    types.add(MLOps.runtime_store.ops.get(i).type);
  const done = () =>
    Object.fromEntries(Object.entries(result).map(([name, t]) => [name, Array.from(t.data)]));
  MLOps.compile();
  const run = MLOps.run();
  return { run, done, types };
}

// Repeated matrix-based training, including Adam and loss observation.
async function benchmark_training(backend, steps = 32, midway_read = false) {
  MLOps.set_backend(backend);
  MLOps.reset();
  const batch = 512,
    features = 128,
    units = 128;
  const weights = Tensor.create(
    Float32Array.from({ length: (features + 1) * units }, (_, i) => 0.025 * Math.sin(i * 0.173)),
    [features + 1, units]
  );
  const input = Tensor.create(
    Float32Array.from({ length: batch * features }, (_, i) => Math.sin(i * 0.123)),
    [1, features],
    batch
  );
  const target = Tensor.create(
    Float32Array.from({ length: batch * units }, (_, i) => Math.cos(i * 0.19)),
    [1, units],
    batch
  );
  weights.persistent = input.persistent = target.persistent = true;
  await backend.upload?.([input, target, weights]);
  const { Adam } = await import("../../engine/src/ml/optimizers/adam.js");
  const adam = new Adam();
  const timings = [];
  let loss = null;
  let transfers = null;
  for (let i = 0; i < steps + 4; i++) {
    MLOps.reset();
    const start = performance.now();
    const padded = input.extend([0, 1], 1);
    const predicted = padded.mat_mul(weights);
    loss = MLOps.mse_loss(target, predicted);
    const grad = MLOps.mse_loss_prime(target, predicted);
    const grad_weights = Tensor.zeros(weights.shape);
    MLOps.runtime_store.dense_backward(padded, weights, grad, grad_weights);
    adam.apply_gradients(weights, grad_weights, 0.001);
    backend.request_readback?.(loss);
    MLOps.compile();
    await MLOps.run();
    if (i >= 4) timings.push(performance.now() - start);
    assert(Number.isFinite(loss.data[0]), "nonfinite training loss");
    if (midway_read && i === Math.floor(steps / 2)) {
      const snapshots = [weights, ...adam.m.values(), ...adam.v.values()];
      await backend.download?.(snapshots);
      for (const tensor of snapshots)
        assert(tensor.data.every(Number.isFinite), "mid-training readback");
    }
    if (i === steps + 3) transfers = { ...backend.stats };
  }
  const final_loss = loss.data[0];
  const moments = [...adam.m.values(), ...adam.v.values()];
  await backend.download?.([weights, ...moments]);
  const final_weights = Array.from(weights.data);
  const final_moments = moments.flatMap((t) => Array.from(t.data));
  const final_steps = [...adam.steps.values()];
  weights.dispose();
  input.dispose();
  target.dispose();
  adam.dispose();
  MLOps.reset();
  timings.sort((a, b) => a - b);
  return {
    median_ms: timings[Math.floor(timings.length / 2)],
    final_loss,
    transfers,
    final_weights,
    final_moments,
    final_steps,
  };
}
// Cross-tape coherence, arena growth, host edits, sparse observation, deferred sample lifetime.
async function train_attention(backend, steps = 24) {
  MLOps.set_backend(backend);
  MLOps.reset();
  const gpu = backend instanceof MLOpsGPU ? backend : null;
  const shape = [8, 8];
  const layer = {
    properties: { heads: 2, input_shape: shape },
    params: Tensor.create(
      Float32Array.from({ length: 4 * 9 * 8 }, (_, i) => 0.2 * Math.sin(i * 0.31)),
      [4, 9, 8]
    ),
  };
  MultiheadAttention.initialize(layer);
  const input = Tensor.create(
    Float32Array.from({ length: 4 * 64 }, (_, i) => Math.sin(i * 0.123)),
    shape,
    4
  );
  const target = Tensor.create(
    Float32Array.from({ length: 4 * 64 }, (_, i) => {
      const base = Math.floor(i / 64) * 64 + (i % 8);
      let mean = 0;
      for (let token = 0; token < 8; token++) mean += input.data[base + token * 8] / 8;
      return 0.2 + mean;
    }),
    shape,
    4
  );
  input.persistent = target.persistent = true;
  await gpu?.upload([input, target, layer.params]);
  const optimizer = new Adam();
  let first_loss, last_loss, transfers;
  for (let i = 0; i < steps; i++) {
    MLOps.reset();
    const output = MultiheadAttention.forward(layer, input);
    const loss = MLOps.mse_loss(target, output);
    MultiheadAttention.backward(layer, MLOps.mse_loss_prime(target, output));
    MultiheadAttention.update_parameters(layer, 0.01, optimizer);
    if (i === 0 || i === steps - 1) gpu?.request_readback(loss);
    MLOps.compile();
    await MLOps.run();
    if (i === 0) first_loss = loss.data[0];
    if (i === steps - 1) last_loss = loss.data[0];
    if (i === steps - 2 && gpu) transfers = { ...gpu.stats };
  }
  if (gpu)
    await gpu.download([
      layer.params,
      optimizer.m.get(layer.params.id),
      optimizer.v.get(layer.params.id),
    ]);
  const trained = {
    first_loss,
    last_loss,
    parameters: [...layer.params.data],
    m: [...optimizer.m.get(layer.params.id).data],
    v: [...optimizer.v.get(layer.params.id).data],
    transfers,
  };
  layer.params.dispose();
  optimizer.dispose();
  input.dispose();
  target.dispose();
  MLOps.reset();
  MLOps.set_backend(MLOpsCPU);
  return trained;
}

async function verify_residency(gpu) {
  MLOps.set_backend(gpu);
  MLOps.reset();
  const input = Tensor.create([2, 3, 4, 5], [4]);
  input.persistent = true;
  await gpu.upload(input);
  const persistent = input.scale(2);
  persistent.persistent = true;
  MLOps.compile();
  await MLOps.run();
  assert(
    gpu.stats.tensor_upload_bytes === 0 && gpu.stats.readback_bytes === 4,
    "resident input and unobserved output should not transfer tensor data"
  );
  assert(
    !persistent.host_valid && persistent._data === null,
    "unobserved tensor allocated a CPU mirror"
  );
  let stale_read = false;
  try {
    void persistent.data;
  } catch {
    stale_read = true;
  }
  assert(stale_read, "stale GPU host read not rejected");
  const slot = gpu.storage.slots.get(persistent.id).offset;
  const old_capacity = gpu.arena.size;
  MLOps.reset();
  const big = Tensor.zeros([Math.ceil(old_capacity / 4) + 16384]);
  big.fill(1);
  const chained = persistent.scale(3);
  gpu.request_readback(chained);
  MLOps.compile();
  await MLOps.run();
  assert(gpu.arena.size > old_capacity, "test did not force arena growth");
  assert(gpu.storage.slots.get(persistent.id).offset === slot, "resident address changed");
  close(chained.data, [12, 18, 24, 30], "resident chain across buffer growth");
  await gpu.download(persistent);
  persistent.data[1] = 7;
  MLOps.reset();
  const edited = persistent.scale(2);
  gpu.request_readback(edited);
  MLOps.compile();
  await MLOps.run();
  close(edited.data, [8, 14, 16, 20], "explicit host edit");
  assert(gpu.stats.tensor_upload_bytes === 16, "only edited host tensor should upload");
  const capacity = gpu.arena.size;
  for (let i = 0; i < 30; i++) {
    MLOps.reset();
    const next = persistent.scale(1 + i);
    MLOps.compile();
    await MLOps.run();
    assert(gpu.arena.size === capacity, "stable workload grew arena");
    assert(gpu.stats.tensor_upload_bytes === 0, "resident input was reuploaded");
  }
  // Request a retained tensor in an otherwise empty tape.
  MLOps.reset();
  gpu.request_readback(persistent);
  MLOps.compile();
  await MLOps.run();
  close(persistent.data, [4, 7, 8, 10], "empty-tape readback");
  persistent.dispose();
  input.dispose();
  MLOps.reset();

  const { MasterMind } = await import("../../engine/src/ml/mastermind.js");
  const { Layer } = await import("../../engine/src/ml/layer.js");
  const { LayerType } = await import("../../engine/src/ml/ml_types.js");
  const master = MasterMind.create({ backend: gpu });
  const root = master.store.add_input(1, 1);
  const dense = master.store.add_layer(
    LayerType.FULLY_CONNECTED,
    1,
    root,
    {},
    Tensor.create([1, 0], [2, 1])
  );
  const loss = master.store.add_loss(LayerType.MSE, false, "resident queue", dense);
  master.store.set_subnet_context(root, { learning_rate: 0.01 });
  const sample = Tensor.create([1], [1, 1]).scale(2);
  const target = Tensor.create([1], [1, 1]).scale(3);
  MLOps.compile();
  await MLOps.run();
  const sample_id = sample.id,
    target_id = target.id;
  master.add_training_batch(master.get_registered_subnet_id(root), sample, target);
  await master.tick(1 / 60);
  assert(
    !Tensor.allocated_flags[sample_id] && !Tensor.allocated_flags[target_id],
    "queued GPU source not released"
  );
  await gpu.download([Layer.get(loss).loss, Layer.get(dense).params]);
  close(Layer.get(loss).loss.data, [1], "resident training sample loss");
  close(Layer.get(dense).params.data, [1.04, 0.02], "resident training sample update");
  Layer.get(dense).params.dispose();
  for (const id of Layer.get_subnet_layers(root)) Layer.destroy(id);
  master.destroy();
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  return { growth: true, recycled: true, host_edit: true, queue: true, selective: true };
}

export async function run_gpu_audit() {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  assert(adapter, "WebGPU adapter unavailable");
  const device = await adapter.requestDevice();
  const messages = [];
  device.addEventListener("uncapturederror", (e) => messages.push(e.error.message));
  const base = "/assets/engine/shaders/";
  let code = await (await fetch(base + "ml/tape.wgsl")).text();
  for (const match of code.matchAll(/^#include "([^"]+)"$/gm))
    code = code.replace(match[0], await (await fetch(base + match[1])).text());
  const gpu = await MLOpsGPU.create(device, device.createShaderModule({ code }), {
    readback_all: true,
  });
  const cpu_fixture = operation_fixture(MLOpsCPU);
  const cpu = cpu_fixture.done();
  const gpu_fixture = operation_fixture(gpu);
  await gpu_fixture.run;
  const actual = gpu_fixture.done();
  for (const key of Object.keys(cpu)) close(actual[key], cpu[key], key);

  MLOps.reset();
  const random = Tensor.random([2048], 2);
  const he = Tensor.random_he([8, 4]);
  const glorot = Tensor.random_glorot([8, 4], 4);
  const random_types = new Set();
  for (let i = 0; i < MLOps.runtime_store.ops.length; i++)
    random_types.add(MLOps.runtime_store.ops.get(i).type);
  MLOps.compile();
  await MLOps.run();
  for (const [t, radius] of [
    [random, 1],
    [he, Math.sqrt(6 / 8)],
    [glorot, Math.sqrt(6 / 12)],
  ]) {
    assert(
      t.data.some((v) => v !== 0),
      "random init produced only zeros"
    );
    assert(
      t.data.every((v) => Math.abs(v) <= radius + 1e-6),
      "random init bound"
    );
  }
  const coverage = new Set([...gpu_fixture.types, ...random_types]);
  for (const [name, type] of Object.entries(MLOpType))
    if (name !== "NONE") assert(coverage.has(type), "Missing operation: " + name);
  // A completed readback must never overwrite an ID recycled while it was in flight.
  MLOps.reset();
  const stale = Tensor.create([1, 2], [2]).scale(9);
  MLOps.compile();
  const running_stale = MLOps.run();
  const stale_id = stale.id;
  stale.dispose();
  const replacement = Tensor.create([51, 52], [2]);
  assert(replacement.id === stale_id, "Expected recycled tensor ID");
  await running_stale;
  close(replacement.data, [51, 52], "recycled GPU tensor");
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  gpu.readback_all = false;
  const residency = await verify_residency(gpu);
  const cpu_attention = await train_attention(MLOpsCPU);
  const gpu_attention = await train_attention(gpu);
  close(
    [gpu_attention.first_loss, gpu_attention.last_loss],
    [cpu_attention.first_loss, cpu_attention.last_loss],
    "attention training losses"
  );
  close(gpu_attention.parameters, cpu_attention.parameters, "attention training parameters");
  close(gpu_attention.m, cpu_attention.m, "attention training Adam m");
  close(gpu_attention.v, cpu_attention.v, "attention training Adam v");
  assert(
    gpu_attention.last_loss < gpu_attention.first_loss * 0.9,
    "attention training did not converge"
  );
  assert(gpu_attention.transfers.tensor_upload_bytes === 0, "resident attention weights uploaded");
  assert(gpu_attention.transfers.readback_bytes <= 4, "attention training read back device state");

  const count = Tensor.persistent_flags.filter(Boolean).length;
  const cpu_demo = new TrainingDemo({ backend: MLOpsCPU, seed: 42, live_inference: true });
  const gpu_demo = new TrainingDemo({ backend: gpu, seed: 42, live_inference: true });
  for (const name of ["sine", "xor"])
    for (let j = 0; j < cpu_demo[name].connections.length; j++)
      close(
        gpu_demo[name].connections[j].params.data,
        cpu_demo[name].connections[j].params.data,
        "initial weights " + name + j
      );
  const start = performance.now();
  for (let i = 0; i < 500; i++) {
    const running = gpu_demo.tick(1 / 60);
    cpu_demo.tick(1 / 60);
    await running;
    if (i === 0) {
      await gpu.download(
        [...gpu_demo.sine.connections, ...gpu_demo.xor.connections].map((l) => l.grad_params)
      );
      for (const name of ["sine", "xor"]) {
        close(
          gpu_demo[name].output.cached_output.data,
          cpu_demo[name].output.cached_output.data,
          name + " predictions at step " + i,
          0.003
        );
        close(
          gpu_demo[name].loss.loss.data,
          cpu_demo[name].loss.loss.data,
          name + " loss at step " + i,
          0.0003
        );
        for (let j = 0; j < cpu_demo[name].connections.length; j++)
          close(
            gpu_demo[name].connections[j].grad_params.data,
            cpu_demo[name].connections[j].grad_params.data,
            name + " first-step gradient " + j
          );
      }
    }
  }
  const elapsed = performance.now() - start;
  const results = {};
  for (const [name, demo] of [
    ["CPU", cpu_demo],
    ["GPU", gpu_demo],
  ]) {
    assert(demo.sine.loss.loss.data[0] < 0.005, name + " sine loss");
    assert(demo.xor.loss.loss.data[0] < 0.01, name + " xor loss");
    close(demo.xor.output.cached_output.data, demo.xor_y, name + " xor predictions", 0.02);
    results[name] = {
      step: demo.step,
      sine_loss: demo.sine.loss.loss.data[0],
      xor_loss: demo.xor.loss.loss.data[0],
      xor: [...demo.xor.output.cached_output.data],
    };
  }
  for (let j = 0; j < cpu_demo.sine.connections.length; j++)
    cpu_demo.sine.connections[j].params.data.set(gpu_demo.sine.connections[j].params.data);
  const gpu_probe = Tensor.create([-0.5, 0.25, 0.75], [1, 1], 3);
  const cpu_probe = Tensor.create([-0.5, 0.25, 0.75], [1, 1], 3);
  const gpu_prediction_promise = gpu_demo.mastermind.infer(gpu_probe, gpu_demo.sine.id);
  const cpu_prediction = cpu_demo.mastermind.infer(cpu_probe, cpu_demo.sine.id);
  const gpu_prediction = await gpu_prediction_promise;
  close(gpu_prediction.data, cpu_prediction.data, "independent inference", 0.003);
  results.inference = [...gpu_prediction.data];
  const device_only = await gpu_demo.mastermind.infer(gpu_probe, gpu_demo.sine.id, {
    readback: false,
  });
  assert(!device_only.host_valid, "GPU-only inference unexpectedly synchronized");
  const chained_gpu = await gpu_demo.mastermind.infer(device_only, gpu_demo.sine.id);
  const chained_cpu = cpu_demo.mastermind.infer(cpu_prediction, cpu_demo.sine.id);
  close(chained_gpu.data, chained_cpu.data, "GPU-only chained inference", 0.003);
  gpu_probe.dispose();
  cpu_probe.dispose();
  cpu_demo.destroy();
  gpu_demo.destroy();
  MLOps.reset();
  assert(Tensor.persistent_flags.filter(Boolean).length === count, "persistent tensor leak");
  assert(messages.length === 0, messages.join("\n"));
  const stats = { ...gpu.stats };
  const training = await benchmark_training(gpu);
  gpu.readback_all = true;
  const mirrored_training = await benchmark_training(gpu);
  close(
    training.final_weights,
    mirrored_training.final_weights,
    "resident vs mirrored trained weights",
    1e-6
  );
  close([training.final_loss], [mirrored_training.final_loss], "resident vs mirrored loss", 1e-6);
  gpu.readback_all = false;
  const interrupted = await benchmark_training(gpu, 32, true);
  close(training.final_weights, interrupted.final_weights, "mid-read weights", 1e-6);
  close(training.final_moments, interrupted.final_moments, "mid-read Adam moments", 1e-6);
  close(training.final_steps, interrupted.final_steps, "mid-read Adam steps");
  close([training.final_loss], [interrupted.final_loss], "mid-read loss", 1e-6);
  for (const result of [training, mirrored_training, interrupted]) {
    delete result.final_weights;
    delete result.final_moments;
    delete result.final_steps;
  }
  const benchmark = {};
  let reference_matrix = null;
  for (const [name, backend] of [
    ["CPU", MLOpsCPU],
    ["GPU", gpu],
  ]) {
    const timings = [];
    for (let i = 0; i < 4; i++) {
      MLOps.set_backend(backend);
      MLOps.reset();
      const lhs = Tensor.create(
        Float32Array.from({ length: 512 * 512 }, (_, j) => Math.sin(j * 0.01)),
        [512, 512]
      );
      const rhs = Tensor.create(
        Float32Array.from({ length: 512 * 512 }, (_, j) => Math.cos(j * 0.02)),
        [512, 512]
      );
      const t = performance.now();
      const output = lhs.mat_mul(rhs);
      backend.request_readback?.(output);
      MLOps.compile();
      await MLOps.run();
      if (i > 0) timings.push(performance.now() - t);
      assert(Number.isFinite(output.data[0]), "benchmark output");
      if (i === 3 && name === "CPU") reference_matrix = output.data.slice();
      if (i === 3 && name === "GPU") close(output.data, reference_matrix, "512x512 matrix", 0.0002);
    }
    timings.sort((a, b) => a - b);
    benchmark[name] = timings[1];
  }
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  gpu.dispose();
  const invalid = await MLOpsGPU.create(device, device.createShaderModule({ code }));
  MLOps.set_backend(invalid);
  MLOps.reset();
  Tensor.create([1], [1]).div(Tensor.zeros([1]));
  MLOps.compile();
  let rejected = false;
  try {
    await MLOps.run();
  } catch (error) {
    rejected = error.message.includes("Non-finite");
  }
  assert(rejected, "Unobserved nonfinite GPU output was not rejected");
  invalid.dispose();
  MLOps.set_backend(MLOpsCPU);
  MLOps.reset();
  assert(messages.length === 0, messages.join("\n"));
  device.destroy();
  return {
    adapter: adapter.info.description || adapter.info.device || adapter.info.vendor,
    operations: coverage.size,
    comparisons: Object.keys(cpu).length,
    elapsed_ms: elapsed,
    results,
    stats,
    residency,
    attention_training: {
      first_loss: gpu_attention.first_loss,
      last_loss: gpu_attention.last_loss,
      transfers: gpu_attention.transfers,
    },
    nonfinite_without_readback_rejected: rejected,
    midpoint_read_adam_matches: true,
    mirrored_training_512x128: mirrored_training,
    training_512x128: training,
    matrix_512_median_ms: benchmark,
    uncaptured_errors: messages.length,
  };
}
