import { Layer } from "../../engine/src/ml/layer.js";
import { MasterMind } from "../../engine/src/ml/mastermind.js";
import { Tensor, TensorInitializer } from "../../engine/src/ml/math/tensor.js";
import { LayerType } from "../../engine/src/ml/ml_types.js";
import { Adam } from "../../engine/src/ml/optimizers/adam.js";
import { NeuralArchitectureHelpers } from "../../engine/src/ml/neural_architecture.js";

const glorot = { initializer: TensorInitializer.GLOROT };

/** Full batches keep the probe rows and labels aligned with the displayed activations. */
export class TrainingDemo {
  mastermind = null;
  step = 0;
  sine_x = new Float32Array(33);
  sine_y = new Float32Array(33);
  xor_x = new Float32Array([-1, -1, -1, 1, 1, -1, 1, 1]);
  xor_y = new Float32Array([1, 0, 0, 1, 0, 1, 1, 0]);

  constructor({ backend = null, seed = null, live_inference = false } = {}) {
    this.backend = backend;
    this.seed = seed;
    this.live_inference = live_inference;
    for (let i = 0; i < this.sine_x.length; i++) {
      this.sine_x[i] = i / 16 - 1;
      this.sine_y[i] = Math.sin(this.sine_x[i] * Math.PI);
    }
    this.reset();
  }

  reset() {
    if (this.mastermind) this.destroy();
    this.mastermind = MasterMind.create({ backend: this.backend });
    this.random_state = this.seed;
    this.step = 0;
    this.step_ms = 0;
    this.sine = this.build_network("Sine", [16, 16, 8], 1, LayerType.MSE);
    this.xor = this.build_network("XOR", [12, 6], 2, LayerType.CROSS_ENTROPY);
    this.display = null;
  }

  build_network(name, widths, outputs, loss_type) {
    const store = this.mastermind.store;
    const root = store.add_input(1, 1);
    const columns = [Layer.get(root)];
    const connections = [];
    let previous = root;
    let features = name === "Sine" ? 1 : 2;
    for (let i = 0; i < widths.length; i++) {
      const dense = store.add_layer(
        LayerType.FULLY_CONNECTED,
        widths[i],
        previous,
        glorot,
        this.initial_weights(features, widths[i])
      );
      features = widths[i];
      connections.push(Layer.get(dense));
      const activation = store.add_activation(LayerType.TANH, dense);
      if (i > 0 && widths[i] === widths[i - 1]) store.connect_layer(previous, activation);
      columns.push(Layer.get(activation));
      previous = activation;
    }
    let output = store.add_layer(
      LayerType.FULLY_CONNECTED,
      outputs,
      previous,
      glorot,
      this.initial_weights(features, outputs)
    );
    connections.push(Layer.get(output));
    if (loss_type === LayerType.CROSS_ENTROPY)
      output = store.add_activation(LayerType.SOFTMAX, output);
    columns.push(Layer.get(output));
    const loss = store.add_loss(loss_type, false, name, output);
    const optimizer = this.seed === null ? new Adam() : new Adam(0.9, 0.999, 1e-6);
    store.set_subnet_context(root, { name, optimizer, learning_rate: 0.01 });
    const id = this.mastermind.get_registered_subnet_id(root);
    if (this.live_inference) {
      const input_data = name === "Sine" ? this.sine_x : this.xor_x;
      const input_width = name === "Sine" ? 1 : 2;
      this.mastermind.get_subnet(id).train_step = () => {
        NeuralArchitectureHelpers.train(root);
        const loss_layer = Layer.get(loss);
        const training_loss = loss_layer.loss;
        Layer.forward(
          root,
          Tensor.create(input_data, [1, input_width], input_data.length / input_width)
        );
        loss_layer.loss = training_loss;
        if (this.backend?.request_readback) {
          this.backend.request_readback(training_loss);
          for (const layer of connections) this.backend.request_readback(layer.params);
          for (let i = 1; i < columns.length; i++)
            this.backend.request_readback(columns[i].cached_output);
        }
      };
    }
    return {
      root,
      id,
      columns,
      connections,
      loss: Layer.get(loss),
      output: Layer.get(output),
      optimizer,
    };
  }

  initial_weights(features, units) {
    if (this.seed === null) return null;
    const weights = new Float32Array((features + 1) * units);
    const limit = Math.sqrt(6 / (features + units));
    for (let i = 0; i < features * units; i++) {
      this.random_state = (Math.imul(this.random_state, 1664525) + 1013904223) >>> 0;
      weights[i] = ((this.random_state / 4294967296) * 2 - 1) * limit;
    }
    return Tensor.create(weights, [features + 1, units]);
  }

  tick(delta_time) {
    if (this.mastermind.paused || this.mastermind.pending) return;
    const mastermind = this.mastermind;
    const start = performance.now();
    this.mastermind.add_training_batch(
      this.sine.id,
      Tensor.create(this.sine_x, [1, 1], 33),
      Tensor.create(this.sine_y, [1, 1], 33)
    );
    this.mastermind.add_training_batch(
      this.xor.id,
      Tensor.create(this.xor_x, [1, 2], 4),
      Tensor.create(this.xor_y, [1, 2], 4)
    );
    const completion = this.mastermind.tick(delta_time);
    const finish = () => {
      if (this.mastermind !== mastermind) return;
      this.step++;
      this.step_ms = performance.now() - start;
      if (this.live_inference) this.capture_display();
    };
    if (completion && typeof completion.then === "function") return completion.then(finish);
    finish();
  }

  capture_display() {
    this.display ??= {
      sine: {},
      xor: {},
      sine_x: this.sine_x,
      sine_y: this.sine_y,
      xor_y: this.xor_y,
    };
    for (const name of ["sine", "xor"]) {
      const source = this[name];
      const dest = this.display[name];
      dest.connections ??= source.connections.map(() => ({ params: {} }));
      dest.columns ??= source.columns.map(() => ({}));
      for (let i = 0; i < source.connections.length; i++)
        copy_tensor(dest.connections[i].params, source.connections[i].params);
      for (let i = 0; i < source.columns.length; i++) {
        const key = i === 0 ? "current_input_batch" : "cached_output";
        dest.columns[i][key] ??= {};
        copy_tensor(dest.columns[i][key], source.columns[i][key]);
      }
      dest.output = dest.columns.at(-1);
      dest.loss ??= { loss: {} };
      copy_tensor(dest.loss.loss, source.loss.loss);
    }
    this.display.step = this.step;
    this.display.step_ms = this.step_ms;
  }

  destroy() {
    for (const model of [this.sine, this.xor]) {
      model.optimizer.dispose();
      for (const id of Layer.get_subnet_layers(model.root)) {
        Layer.get(id).params?.dispose();
        Layer.destroy(id);
      }
    }
    this.mastermind.destroy();
    this.mastermind = null;
  }
}

/** Copy completed GPU/CPU data into a display-owned mirror. */
function copy_tensor(dest, source) {
  dest.shape = source.shape;
  dest.length = source.length;
  if (dest.data?.length !== source.batched_length)
    dest.data = new Float32Array(source.batched_length);
  source.copy_host_to(dest.data);
}
