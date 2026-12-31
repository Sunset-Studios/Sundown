import { LayerType, OptimizerType, InputType } from "../ml_types.js";
import { Layer, TrainingContext } from "../layer.js";
import { Input } from "../layers/input.js";
import { Tensor } from "../math/tensor.js";
import { DataChannel } from "../data/data_provider.js";
import "../data/providers/index.js";

import { Adam } from "../optimizers/adam.js";

export class HopAPIAdapter {
  static set_subnet_context(subnet_id, options = {}) {
    const context = new TrainingContext(options);
    Layer.set_subnet_context(subnet_id, context);
    return context;
  }

  static set_subnet_context_property(subnet_id, prop_name, value) {
    return Layer.set_layer_context_property(subnet_id, prop_name, value);
  }

  static add_input(capacity, batch_size, parent = null) {
    return Layer.create(LayerType.INPUT, { capacity, batch_size }, parent);
  }

  static set_input_channel_provider(
    source_layer_id,
    channel = DataChannel.INPUT,
    provider_or_kind = null,
    options = {}
  ) {
    const input_layer = Layer.get(source_layer_id);
    if (!input_layer || input_layer.type !== LayerType.INPUT) {
      throw new Error("Source layer is not an input layer");
    }

    return Input.set_data_provider(input_layer, channel, provider_or_kind, options);
  }

  static add_layer(type, output_size, parent = null, options = {}, params = null) {
    let layer = null;

    if (type === LayerType.FULLY_CONNECTED) {
      layer = Layer.create(type, { output_size, ...options }, parent, params);
    } else if (type === LayerType.MULTIHEAD_ATTENTION) {
      layer = Layer.create(type, { ...options }, parent, params);
    }

    return layer;
  }

  static add_activation(type, parent = null) {
    return Layer.create(type, {}, parent);
  }

  static add_loss(type, enabled_logging = false, name = null, parent = null, options = {}) {
    return Layer.create(type, { enabled_logging, name, ...options }, parent);
  }

  static push_samples(
    source_layer_id,
    data,
    shape,
    batch_size,
    input_type = InputType.NUMERIC,
    target_data = null,
    target_shape = null,
    target_batch_size = null,
    target_input_type = input_type,
    combine_input_and_target = target_data === null
  ) {
    const input_layer = Layer.get(source_layer_id);
    if (input_layer.type !== LayerType.INPUT) {
      throw new Error("Source layer is not an input layer");
    }

    const input_tensor = data ? Tensor.create(data, shape, batch_size, data.constructor) : null;
    const target_tensor = target_data
      ? Tensor.create(
          target_data,
          target_shape ?? shape,
          target_batch_size ?? batch_size,
          target_data.constructor
        )
      : combine_input_and_target
        ? input_tensor
        : null;

    if (input_tensor && target_tensor) {
      Input.add_sample_batch(input_layer, input_tensor, target_tensor);
    } else if (input_tensor) {
      Input.add_input_batch(input_layer, input_tensor);
    } else if (target_tensor) {
      Input.add_target_batch(input_layer, target_tensor);
    }

    return input_tensor ?? target_tensor;
  }

  static set_optimizer(type, root = null, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) {
    let optimizer = null;

    if (type === OptimizerType.ADAM) {
      optimizer = new Adam(beta1, beta2, epsilon);
    }

    if (root) {
      Layer.set_layer_context_property(root, "optimizer", optimizer);
    }

    return optimizer;
  }

  static clear_model(root) {
    Layer.destroy(root);
  }

  static remove_layer(layer_id) {
    Layer.destroy(layer_id);
    return true;
  }

  /**
   * Connects one layer to another layer
   *
   * @param {number} source_layer_id - ID of the layer to be connected
   * @param {number} target_layer_id - ID of the layer to connect to as a parent
   * @returns {boolean} True if the operation was successful
   */
  static connect_layer(source_layer_id, target_layer_id) {
    return Layer.connect(source_layer_id, target_layer_id);
  }

  /**
   * Disconnects a layer from its parent
   *
   * @param {number} parent_id - ID of the parent layer
   * @param {number} layer_id - ID of the layer to disconnect
   * @returns {boolean} True if the operation was successful
   */
  static disconnect_layer(parent_id, layer_id) {
    return Layer.disconnect(parent_id, layer_id);
  }

  /**
   * Disconnects a layer from all its parents
   *
   * @param {number} layer_id - ID of the layer to disconnect
   * @returns {boolean} True if the operation was successful
   */
  static disconnect_layer_from_all(layer_id) {
    return Layer.disconnect_all(layer_id);
  }

  /**
   * Reorders a layer within its parent's children
   *
   * @param {number} layer_id - ID of the layer to reorder
   * @param {number} target_index - New index for the layer
   * @returns {boolean} True if the operation was successful
   */
  static reorder_layer(layer_id, target_index) {
    return Layer.reorder_in_parent(layer_id, target_index);
  }
}
