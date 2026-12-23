import { Layer } from "../../engine/src/ml/layer.js";
import { MasterMind } from "../../engine/src/ml/mastermind.js";
import { Tensor, TensorInitializer } from "../../engine/src/ml/math/tensor.js";
import { LayerType } from "../../engine/src/ml/ml_types.js";
import { Adam } from "../../engine/src/ml/optimizers/adam.js";

const glorot = { initializer: TensorInitializer.GLOROT };

/** Full batches keep the probe rows and labels aligned with the displayed activations. */
export class TrainingDemo {
  mastermind = null;
  step = 0;
  sine_x = new Float32Array(33);
  sine_y = new Float32Array(33);
  xor_x = new Float32Array([-1, -1, -1, 1, 1, -1, 1, 1]);
  xor_y = new Float32Array([1, 0, 0, 1, 0, 1, 1, 0]);

  constructor() {
    for (let i = 0; i < this.sine_x.length; i++) {
      this.sine_x[i] = i / 16 - 1;
      this.sine_y[i] = Math.sin(this.sine_x[i] * Math.PI);
    }
    this.reset();
  }

  reset() {
    if (this.mastermind) this.destroy();
    this.mastermind = MasterMind.create();
    this.step = 0;
    this.sine = this.build_network("Sine", [16, 16, 8], 1, LayerType.MSE);
    this.xor = this.build_network("XOR", [12, 6], 2, LayerType.CROSS_ENTROPY);
  }

  build_network(name, widths, outputs, loss_type) {
    const store = this.mastermind.store;
    const root = store.add_input(1, 1);
    const columns = [Layer.get(root)];
    const connections = [];
    let previous = root;
    for (let i = 0; i < widths.length; i++) {
      const dense = store.add_layer(LayerType.FULLY_CONNECTED, widths[i], previous, glorot);
      connections.push(Layer.get(dense));
      const activation = store.add_activation(LayerType.TANH, dense);
      if (i > 0 && widths[i] === widths[i - 1]) store.connect_layer(previous, activation);
      columns.push(Layer.get(activation));
      previous = activation;
    }
    let output = store.add_layer(LayerType.FULLY_CONNECTED, outputs, previous, glorot);
    connections.push(Layer.get(output));
    if (loss_type === LayerType.CROSS_ENTROPY)
      output = store.add_activation(LayerType.SOFTMAX, output);
    columns.push(Layer.get(output));
    const loss = store.add_loss(loss_type, false, name, output);
    const optimizer = new Adam();
    store.set_subnet_context(root, { name, optimizer, learning_rate: 0.01 });
    return {
      root,
      id: this.mastermind.get_registered_subnet_id(root),
      columns,
      connections,
      loss: Layer.get(loss),
      output: Layer.get(output),
      optimizer,
    };
  }

  tick(delta_time) {
    if (this.mastermind.paused) return;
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
    this.mastermind.tick(delta_time);
    this.step++;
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
