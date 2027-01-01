import { Layer } from "../../engine/src/ml/layer.js";
import { MasterMind } from "../../engine/src/ml/mastermind.js";
import { Tensor } from "../../engine/src/ml/math/tensor.js";
import { LayerType } from "../../engine/src/ml/ml_types.js";
import { Adam } from "../../engine/src/ml/optimizers/adam.js";
import { MLOpsGPU } from "../../engine/src/ml/ops/gpu_backend.js";

/** Fit regularized temporal blend factors from matched PTGI captures. */
export async function train_gate(rows) {
  if (!rows.length || rows.length % 5 || !rows.every(Number.isFinite))
    throw Error("Invalid PTGI training rows");
  const backend = await MLOpsGPU.from_renderer();
  const model = MasterMind.create({ backend });
  const store = model.store;
  let seed = 1234;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const dense = (parent, inputs, outputs) => {
    const weights = new Float32Array((inputs + 1) * outputs);
    for (let i = 0; i < inputs * outputs; i++) weights[i] = random() * 2 - 1;
    return store.add_layer(
      LayerType.FULLY_CONNECTED,
      outputs,
      parent,
      {},
      Tensor.create(weights, [inputs + 1, outputs])
    );
  };
  const root = store.add_input(1, 1);
  const hidden = dense(root, 4, 4);
  const output = dense(store.add_activation(LayerType.TANH, hidden), 4, 1);
  const loss = store.add_loss(
    LayerType.MSE,
    false,
    "PTGI response",
    store.add_activation(LayerType.SIGMOID, output)
  );
  store.set_subnet_context(root, {
    name: "PTGI",
    optimizer: new Adam(0.9, 0.999, 1e-6),
    learning_rate: 0.025,
  });
  const subnet = model.get_registered_subnet_id(root);
  const batch = 256;
  const losses = [];
  for (let step = 0; step < 800; step++) {
    const features = new Float32Array(batch * 4);
    const labels = new Float32Array(batch);
    for (let i = 0; i < batch; i++) {
      const offset = Math.floor(random() * (rows.length / 5)) * 5;
      features.set(rows.subarray(offset, offset + 4), i * 4);
      labels[i] = rows[offset + 4];
    }
    model.add_training_batch(
      subnet,
      Tensor.create(features, [1, 4], batch),
      Tensor.create(labels, [1, 1], batch)
    );
    await model.tick(1 / 60);
    if (step === 0 || step === 799) {
      await backend.download([Layer.get(loss).loss]);
      losses.push(Layer.get(loss).loss.data[0]);
    }
  }
  const params = [Layer.get(hidden).params, Layer.get(output).params];
  await backend.download(params);
  const weights = params.map((t) => Array.from(t.data));
  model.destroy();
  return { losses, weights };
}
