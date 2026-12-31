import { Tensor } from "../math/tensor.js";
import { MLOps } from "../ops/ops.js";
import { FullyConnected } from "./fully_connected.js";

/** Trainable, shape-preserving self-attention over [tokens, embedding] samples.
 * Q, K, V and output projections share one packed parameter tensor [4, embedding + 1, embedding].
 * The bias row for each projection is the last row. A common key bias cancels from softmax,
 * so its exact zero gradient is enforced to prevent optimizer drift.
 * Cross-attention and masking use the lower-level MLOps.
 */
export class MultiheadAttention {
  static initialize(layer) {
    const props = layer.properties;
    if (props.shape_pending || !Tensor.is_shape_valid(props.input_shape)) return false;
    const input_shape = props.input_shape;
    const width = input_shape[1];
    if (
      input_shape.length !== 2 ||
      !Number.isInteger(props.heads) ||
      props.heads < 1 ||
      width % props.heads !== 0
    )
      throw new RangeError("MultiheadAttention requires [tokens, embedding] and divisible heads");
    const parameter_shape = [4, width + 1, width];
    if (layer.params && !Tensor.shapes_equal(layer.params.shape, parameter_shape)) {
      layer.params.dispose();
      layer.params = null;
    }
    if (!layer.params) {
      layer.params = Tensor.random(parameter_shape, 2 * Math.sqrt(3 / width));
      for (let i = 0; i < 4; i++)
        layer.params.fill(0, i * width * (width + 1) + width * width, width);
    }
    layer.params.persistent = true;
    return true;
  }

  static forward(layer, input) {
    const width = input.shape[1];
    const projection_length = (width + 1) * width;
    const cache = (layer.attention_cache ??= {
      projections: new Array(4),
      input: null,
      q: null,
      k: null,
      v: null,
      context: null,
    });
    for (let i = 0; i < 4; i++) {
      cache.projections[i] = Tensor.zeros([width + 1, width]);
      cache.projections[i].copy(layer.params, 0, projection_length, i * projection_length);
    }
    layer.cached_input = input;
    cache.input = input.extend([0, 1], 1);
    cache.q = cache.input.mat_mul(cache.projections[0]);
    cache.k = cache.input.mat_mul(cache.projections[1]);
    cache.v = cache.input.mat_mul(cache.projections[2]);
    const context = MLOps.scaled_dot_product_attention(
      cache.q,
      cache.k,
      cache.v,
      layer.properties.heads
    );
    cache.context = context.extend([0, 1], 1);
    layer.cached_output = cache.context.mat_mul(cache.projections[3]);
    return layer.cached_output;
  }

  static backward(layer, grad_output) {
    const cache = layer.attention_cache;
    const shape = cache.projections[0].shape;
    const packed = (layer.grad_params = Tensor.zeros(layer.params.shape));
    const proj_gradient = (input, index, grad) => {
      const parameter_grad = Tensor.zeros(shape);
      const result = MLOps.runtime_store.dense_backward(
        input,
        cache.projections[index],
        grad,
        parameter_grad
      );
      if (index === 1) parameter_grad.fill(0, (shape[0] - 1) * shape[1], shape[1]);
      packed.copy(parameter_grad, index * parameter_grad.length, parameter_grad.length);
      return result;
    };
    const grad_context = proj_gradient(cache.context, 3, grad_output);
    const grad = MLOps.scaled_dot_product_attention_backward(
      cache.q,
      cache.k,
      cache.v,
      grad_context,
      layer.properties.heads
    );
    const q_input = proj_gradient(cache.input, 0, grad.query);
    const k_input = proj_gradient(cache.input, 1, grad.key);
    const v_input = proj_gradient(cache.input, 2, grad.value);
    return q_input.add(k_input).add(v_input);
  }

  static update_parameters(layer, learning_rate, optimizer = null, weight_decay = 0) {
    FullyConnected.update_parameters(layer, learning_rate, optimizer, weight_decay);
  }
}
