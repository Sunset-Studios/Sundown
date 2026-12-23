import { MLOps } from "../ops/ops.js";
import { Tensor, TensorInitializer } from "../math/tensor.js";

export class FullyConnected {
  static initialize(layer) {
    const props = layer.properties ?? {};
    const input_size = props.input_size;
    const output_size = props.output_size;

    if (
      props.shape_pending ||
      !Number.isFinite(input_size) ||
      !Number.isFinite(output_size) ||
      input_size <= 0 ||
      output_size <= 0
    ) {
      return false;
    }

    const expected_param_shape = [input_size + 1, output_size];
    if (layer.params && !Tensor.shapes_equal(layer.params.shape, expected_param_shape)) {
      layer.params.dispose();
      layer.params = null;
    }

    // Unified parameter array to hold both weights and bias.
    // It has a shape of [(inputSize + 1), outputSize], where the last row holds the bias.
    // Initialize weight values using He initialization.
    if (layer.params === null) {
      const initializer = props.initializer ?? TensorInitializer.HE;
      const limit =
        initializer === TensorInitializer.HE
          ? Math.sqrt(6 / input_size)
          : initializer === TensorInitializer.GLOROT
            ? Math.sqrt(6 / (input_size + output_size))
            : 0.5;
      layer.params = Tensor.random(expected_param_shape, 2 * limit);
      // Initialize bias values (last row) to zero (or use provided options if any).
      layer.params.fill(0, input_size * output_size);
    }

    // Make the params persistent so that it can be reused across multiple forward and backward passes. These are our stored weights after all.
    layer.params.persistent = true;
  }

  static forward(layer, input_tensor, target_tensor = null) {
    if (!input_tensor || !layer.params || layer.properties?.shape_pending) {
      return null;
    }

    const props = layer.properties ?? {};
    const execution_input_shape = props.execution_input_shape;
    if (
      Tensor.is_shape_valid(execution_input_shape) &&
      !Tensor.shapes_equal(input_tensor.shape, execution_input_shape)
    ) {
      input_tensor = input_tensor.reshape(execution_input_shape);
    }

    // Build an extended input by appending 1 to each row for the bias.
    // Extended input appends the bias column along the last/feature axis.
    // Cache input for the backward pass.
    const bias_extension = new Array(input_tensor.shape.length).fill(0);
    bias_extension[bias_extension.length - 1] = 1;
    layer.cached_input = input_tensor.extend(bias_extension, 1);

    // Compute output = extended_input dot params.
    // This multiplication handles both the linear transform and bias addition.
    layer.cached_output = layer.cached_input.mat_mul(layer.params);

    return layer.cached_output;
  }

  static backward(layer, grad_output_tensor, target_tensor = null) {
    layer.grad_params = Tensor.zeros(layer.params.shape);
    return MLOps.runtime_store.dense_backward(
      layer.cached_input,
      layer.params,
      grad_output_tensor,
      layer.grad_params
    );
  }

  static update_parameters(layer, learning_rate, optimizer = null, weight_decay = 0) {
    if (optimizer === null) {
      if (weight_decay > 0)
        layer.params.sub_assign(layer.params.scale(weight_decay * learning_rate));
      layer.params.sub_assign(layer.grad_params.scale(learning_rate));
    } else {
      optimizer.apply_gradients(layer.params, layer.grad_params, learning_rate, weight_decay);
    }
  }
}
