import { Tensor } from "../math/tensor.js";
import { attention_cpu } from "../math/attention.js";
import { MLOpType, op_type_names } from "./op_types.js";
import { MLOpStore } from "./op_store.js";
import { Name } from "../names.js";
import { logger } from "../logger.js";
import { MLTrace } from "../tick_trace.js";

// MLOps acts as a virtual machine for all ML operations.
// It is responsible for executing the operations on the appropriate backend.
export class MLOps {
  static #backend = null;
  static #op_stores = null;
  static #runtime_store = null;
  static #scope = null;

  static get scope() {
    return this.#scope;
  }

  static with_scope(scope, record) {
    const previous = this.#scope;
    this.#scope = scope;
    try {
      return record();
    } finally {
      this.#scope = previous;
    }
  }

  static get runtime_store() {
    if (this.#scope) return this.#scope.runtime_store;
    if (this.#runtime_store === null) {
      this.#runtime_store = new MLOpStore(true /* transient */);
    }
    return this.#runtime_store;
  }

  static get op_stores() {
    if (this.#op_stores === null) {
      this.#op_stores = new Set();
    }
    return this.#op_stores;
  }

  static get backend() {
    if (this.#scope) return this.#scope.backend;
    if (this.#backend === null) {
      this.#backend = MLOpsCPU;
    }
    return this.#backend;
  }

  static set_backend(backend) {
    this.#backend = backend;
  }

  static set_gpu_implementation(gpu_implementation) {
    if (this.backend.set_gpu_implementation) {
      this.backend.set_gpu_implementation(gpu_implementation);
    }
  }

  static get_runtime_store() {
    return this.runtime_store;
  }

  static new_op_store() {
    const store = new MLOpStore();
    this.op_stores.add(store);
    return store;
  }

  static delete_op_store(store) {
    this.op_stores.delete(store);
  }

  static create_zero_tensor(shape, batch_size) {
    return this.runtime_store.create_zero_tensor(shape, batch_size);
  }

  static init_random(a, scale = 1) {
    this.runtime_store.init_random(a, scale);
  }

  static init_he(a) {
    this.runtime_store.init_he(a);
  }

  static init_glorot(a, output_size) {
    this.runtime_store.init_glorot(a, output_size);
  }

  static mat_mul(a, b) {
    return this.runtime_store.mat_mul(a, b);
  }

  static scaled_dot_product_attention(q, k, v, heads = 1, options = {}) {
    return this.runtime_store.scaled_dot_product_attention(q, k, v, heads, options);
  }

  static scaled_dot_product_attention_backward(q, k, v, grad, heads = 1, options = {}) {
    return this.runtime_store.scaled_dot_product_attention_backward(q, k, v, grad, heads, options);
  }

  static transpose(a) {
    return this.runtime_store.transpose(a);
  }

  static fill(a, value, offset = 0, size = null) {
    return this.runtime_store.fill(a, value, offset, size);
  }

  static extend(a, add_dims = [], fill_value = 0) {
    return this.runtime_store.extend(a, add_dims, fill_value);
  }

  static reshape(a, shape) {
    return this.runtime_store.reshape(a, shape);
  }

  static copy(a, b, offset = 0, size = null, source_offset = 0) {
    return this.runtime_store.copy(a, b, offset, size, source_offset);
  }

  static clone(a) {
    return this.runtime_store.clone(a);
  }

  static add(a, b) {
    return this.runtime_store.add(a, b);
  }

  static sub(a, b) {
    return this.runtime_store.sub(a, b);
  }

  static sub_assign(a, b) {
    return this.runtime_store.sub_assign(a, b);
  }

  static div(a, b) {
    return this.runtime_store.div(a, b);
  }

  static dot(a, b) {
    return this.runtime_store.dot(a, b);
  }

  static scale(a, b) {
    return this.runtime_store.scale(a, b);
  }

  static relu(a) {
    return this.runtime_store.relu(a);
  }

  static relu_backward(a, grad) {
    return this.runtime_store.relu_backward(a, grad);
  }

  static tanh(a) {
    return this.runtime_store.tanh(a);
  }

  static tanh_backward(a, grad) {
    return this.runtime_store.tanh_backward(a, grad);
  }

  static sigmoid(a) {
    return this.runtime_store.sigmoid(a);
  }

  static sigmoid_backward(a, grad) {
    return this.runtime_store.sigmoid_backward(a, grad);
  }

  static fused_mul_add(a, b, c) {
    return this.runtime_store.fused_mul_add(a, b, c);
  }

  static mse_loss(target, output, enabled_logging = false, name = null) {
    return this.runtime_store.mse_loss(target, output, enabled_logging, name);
  }

  static mse_loss_prime(target, output) {
    return this.runtime_store.mse_loss_prime(target, output);
  }

  static softmax(a) {
    return this.runtime_store.softmax(a);
  }

  static softmax_backward(a, grad) {
    return this.runtime_store.softmax_backward(a, grad);
  }

  static cross_entropy_loss(target, output, enabled_logging = false, name = null) {
    return this.runtime_store.cross_entropy_loss(target, output, enabled_logging, name);
  }

  static cross_entropy_loss_prime(target, output) {
    return this.runtime_store.cross_entropy_loss_prime(target, output);
  }

  static binary_cross_entropy_loss(target, output, enabled_logging = false, name = null) {
    return this.runtime_store.binary_cross_entropy_loss(target, output, enabled_logging, name);
  }

  static binary_cross_entropy_loss_prime(target, output) {
    return this.runtime_store.binary_cross_entropy_loss_prime(target, output);
  }

  static clip_l2_norm(a, max_norm) {
    return this.runtime_store.clip_l2_norm(a, max_norm);
  }

  static batch_reduce_mean(a) {
    return this.runtime_store.batch_reduce_mean(a);
  }

  static adam_moment_update(
    variable,
    m_tensor,
    v_tensor,
    grad,
    beta1,
    beta2,
    t,
    epsilon,
    learning_rate
  ) {
    return this.runtime_store.adam_moment_update(
      variable,
      m_tensor,
      v_tensor,
      grad,
      beta1,
      beta2,
      t,
      epsilon,
      learning_rate
    );
  }

  static write_tensor(tensor, index, value) {
    return this.runtime_store.write_tensor(tensor, index, value);
  }

  static read_tensor(tensor, index) {
    return this.runtime_store.read_tensor(tensor, index);
  }

  static retire_after_run(tensor) {
    const retired = (this.runtime_store.retired_tensors ??= []);
    retired.push({ tensor, generation: tensor.generation });
  }

  static release_retired(retired) {
    if (!retired) return;
    for (const { tensor, generation } of retired)
      if (tensor.generation === generation) tensor.dispose();
    retired.length = 0;
  }

  static reset() {
    MLTrace.log("ops.reset");
    this.release_retired(this.runtime_store.retired_tensors);
    this.runtime_store.reset();
    Tensor.cleanup(this.#scope);
  }

  static compile() {
    MLTrace.log("ops.compile");

    if (this.#scope) {
      this.runtime_store.append(this.#scope.op_store);
    } else {
      for (const other of this.op_stores) {
        if (!other.runtime_scope) this.runtime_store.append(other);
      }
    }
    this.backend.compile(this.runtime_store);
  }

  static run() {
    MLTrace.log("ops.run");
    const retired = this.runtime_store.retired_tensors;
    if (!retired?.length) return this.backend.run();
    try {
      const result = this.backend.run();
      if (result && typeof result.then === "function")
        return result.finally(() => this.release_retired(retired));
      this.release_retired(retired);
      return result;
    } catch (error) {
      this.release_retired(retired);
      throw error;
    }
  }
}

// A class that represents the CPU implementation of the low-level ML operations.
export class MLOpsCPU {
  static store = null;

  static init_random(a, scale = 1) {
    const a_data = a.data;
    for (let i = 0; i < a.batched_length; i++) {
      a_data[i] = (Math.random() - 0.5) * scale;
    }
    if (isNaN(a_data[0])) {
      throw new Error("NaN in init_random(): tensor " + a.id);
    }
    Tensor.debug_log_tensor(a.id, "init_random");
  }

  static init_he(a) {
    const a_data = a.data;
    const bound = Math.sqrt(6 / a.shape[0]);
    for (let i = 0; i < a.batched_length; i++) {
      a_data[i] = (2 * Math.random() - 1) * bound;
    }
    if (isNaN(a_data[0])) {
      throw new Error("NaN in init_he(): tensor " + a.id);
    }
    Tensor.debug_log_tensor(a.id, "init_he");
  }

  static init_glorot(a, output_size) {
    const a_data = a.data;
    const fan_in = a.shape[0];
    const fan_out = output_size;
    const std = Math.sqrt(6 / (fan_in + fan_out));
    for (let i = 0; i < a.batched_length; i++) {
      a_data[i] = (2 * Math.random() - 1) * std;
    }
    if (isNaN(a_data[0])) {
      throw new Error("NaN in init_glorot(): tensor " + a.id);
    }
    Tensor.debug_log_tensor(a.id, "init_glorot");
  }

  static mat_mul(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    const b_data = b.data;
    if (b.batch_size != 1 && a.batch_size !== b.batch_size) {
      throw new Error(
        `Batch size mismatch in mat_mul(): a.batch_size=${a.batch_size}, b.batch_size=${b.batch_size}`
      );
    }
    const [m, n] = a.shape;
    const [o, p] = b.shape;

    if (n !== o) {
      throw new Error(`Incompatible shapes for matrix multiplication: ${a.shape} and ${b.shape}`);
    }
    const b_batch_size = b.batch_size;
    const batch_size = a.batch_size;
    for (let i = 0; i < batch_size; i++) {
      const a_batch_offset = i * m * n;
      const b_batch_offset = b_batch_size > 1 ? i * n * p : 0;
      const result_batch_offset = i * m * p;
      for (let j = 0; j < m; j++) {
        for (let l = 0; l < p; l++) {
          let sum = 0;
          for (let k = 0; k < n; k++) {
            sum += a_data[a_batch_offset + j * n + k] * b_data[b_batch_offset + k * p + l];
          }
          result_data[result_batch_offset + j * p + l] = sum;
        }
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in mat_mul(): tensor " + result.id + ", a: " + a.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "mat_mul");
  }

  /** Sum X^T dY across all rows directly into one parameter matrix, not one per sample. */
  static dense_backward(result, input, weights, grad, grad_weights) {
    const result_data = result.data;
    const input_data = input.data;
    const weights_data = weights.data;
    const grad_data = grad.data;
    const grad_weights_data = grad_weights.data;
    const [features, units] = weights.shape;
    const rows = input.batch_size * input.shape[0];
    if (
      grad.batch_size !== input.batch_size ||
      grad.shape[0] !== input.shape[0] ||
      grad.shape[1] !== units ||
      input.shape[1] !== features ||
      weights.batch_size !== 1
    ) {
      throw new Error(
        `Incompatible dense backward shapes: ${input.shape}, ${weights.shape}, ${grad.shape}`
      );
    }
    for (let i = 0; i < features; i++) {
      for (let j = 0; j < units; j++) {
        let sum = 0;
        for (let row = 0; row < rows; row++) {
          sum += input_data[row * features + i] * grad_data[row * units + j];
        }
        grad_weights_data[i * units + j] = sum;
      }
    }
    for (let row = 0; row < rows; row++) {
      for (let i = 0; i < features - 1; i++) {
        let sum = 0;
        for (let j = 0; j < units; j++) {
          sum += grad_data[row * units + j] * weights_data[i * units + j];
        }
        result_data[row * (features - 1) + i] = sum;
      }
    }
    if (
      grad_weights_data.some((value) => !Number.isFinite(value)) ||
      result_data.some((value) => !Number.isFinite(value))
    ) {
      throw new Error(`Non-finite dense gradient for tensor ${weights.id}`);
    }
  }

  static fill(result, value, offset = 0, size = null) {
    const result_data = result.data;
    const end = size === null ? result.batched_length : offset + size;
    for (let i = offset; i < end; i++) {
      result_data[i] = value;
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in fill(): tensor " +
          result.id +
          ", value: " +
          value +
          ", offset: " +
          offset +
          ", size: " +
          size
      );
    }
    Tensor.debug_log_tensor(result.id, "fill");
  }

  static extend(result, a, add_dims = [], fill_value = 0) {
    const result_data = result.data;
    const a_data = a.data;
    // Ensure batch sizes match.
    if (a.batch_size !== result.batch_size) {
      throw new Error(
        `Batch size mismatch in extend(): a.batch_size=${a.batch_size}, result.batch_size=${result.batch_size}`
      );
    }
    const dims = a.shape.length;
    // Validate that the result shape (per sample) matches a.shape + add_dims elementwise.
    for (let d = 0; d < dims; d++) {
      const expected = a.shape[d] + (add_dims[d] || 0);
      if (result.shape[d] !== expected) {
        throw new Error(
          `Shape mismatch on dimension ${d}: expected ${expected}, got ${result.shape[d]}`
        );
      }
    }
    // Pre-calculate strides for result and for a for one sample, assuming row-major order.
    const result_strides = new Array(dims);
    const a_strides = new Array(dims);
    result_strides[dims - 1] = 1;
    a_strides[dims - 1] = 1;
    for (let d = dims - 2; d >= 0; --d) {
      result_strides[d] = result_strides[d + 1] * result.shape[d + 1];
      a_strides[d] = a_strides[d + 1] * a.shape[d + 1];
    }
    // Compute the number of elements in one sample.
    const a_sample_length = a.length;
    const result_sample_length = result.length;
    // Loop over each batch.
    for (let b = 0; b < a.batch_size; b++) {
      // Offsets for the current batch (assumed to be stored consecutively).
      const a_offset = b * a_sample_length;
      const result_offset = b * result_sample_length;
      // Iterate over every element in the result sample.
      for (let i = 0; i < result_sample_length; i++) {
        let r = i;
        let a_index = 0;
        let in_bounds = true;
        // Compute the multi-index for the current element using the precomputed strides.
        for (let d = 0; d < dims; d++) {
          const idx = Math.floor(r / result_strides[d]);
          r %= result_strides[d];
          // If the index is outside the bounds of the original sample, mark as out-of-bound.
          if (idx >= a.shape[d]) {
            in_bounds = false;
            break;
          }
          a_index += idx * a_strides[d];
        }
        // Write from the original tensor or set to the fill_value.
        result_data[result_offset + i] = in_bounds ? a_data[a_offset + a_index] : fill_value;
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in extend(): tensor " +
          result.id +
          ", a: " +
          a.id +
          ", add_dims: " +
          add_dims +
          ", fill_value: " +
          fill_value
      );
    }
    Tensor.debug_log_tensor(result.id, "extend");
  }

  static reshape(result, a, shape) {
    const result_data = result.data;
    const a_data = a.data;
    if (result.length !== a.length || result.batch_size !== a.batch_size)
      throw new Error(`Cannot reshape ${a.shape} to ${shape}`);
    result_data.set(a_data);
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in reshape(): tensor " + result.id + ", a: " + a.id + ", shape: " + shape
      );
    }
    Tensor.debug_log_tensor(result.id, "reshape");
  }

  static copy(a, result, offset = 0, size = null, source_offset = 0) {
    const a_data = a.data;
    const result_data = result.data;
    size ??= a.batched_length - source_offset;
    if (
      offset < 0 ||
      size < 0 ||
      source_offset < 0 ||
      source_offset + size > a.batched_length ||
      offset + size > result.batched_length
    )
      throw new RangeError("Invalid tensor copy range");
    result_data.set(a_data.subarray(source_offset, source_offset + size), offset);
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in copy(): tensor " +
          result.id +
          ", a: " +
          a.id +
          ", offset: " +
          offset +
          ", size: " +
          size
      );
    }
    Tensor.debug_log_tensor(result.id, "copy");
  }

  static clone(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    result_data.set(a_data);
    if (result_data.some(isNaN)) {
      throw new Error("NaN in clone(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "clone");
  }

  static transpose(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    for (let b = 0; b < a.batch_size; b++) {
      const batch_stride = b * a.shape[0] * a.shape[1];
      for (let i = 0; i < a.shape[0]; i++) {
        for (let j = 0; j < a.shape[1]; j++) {
          result_data[batch_stride + j * a.shape[0] + i] =
            a_data[batch_stride + i * a.shape[1] + j];
        }
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in transpose(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "transpose");
  }

  static add(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    const b_data = b.data;
    if (b.batch_size !== 1 && a.batch_size !== b.batch_size)
      throw new Error("Batch size mismatch in add().");
    if (a.length !== b.length) throw new Error("Length mismatch in add().");

    const max_batch_size = Math.max(a.batch_size, b.batch_size);
    const a_batch_size = a.batch_size;
    const b_batch_size = b.batch_size;

    for (let batch = 0; batch < max_batch_size; batch++) {
      const a_batch_offset = (a_batch_size === 1 ? 0 : batch) * a.length;
      const b_batch_offset = (b_batch_size === 1 ? 0 : batch) * b.length;
      const result_batch_offset = batch * a.length;

      for (let i = 0; i < a.length; i++) {
        result_data[result_batch_offset + i] =
          a_data[a_batch_offset + i] + b_data[b_batch_offset + i];
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in add(): tensor " + result.id + ", a: " + a.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "add");
  }

  static sub(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    const b_data = b.data;
    if (b.batch_size !== 1 && a.batch_size !== b.batch_size)
      throw new Error("Batch size mismatch in sub().");
    if (a.length !== b.length) throw new Error("Length mismatch in sub().");

    const max_batch_size = Math.max(a.batch_size, b.batch_size);
    const a_batch_size = a.batch_size;
    const b_batch_size = b.batch_size;

    for (let batch = 0; batch < max_batch_size; batch++) {
      const a_batch_offset = (a_batch_size === 1 ? 0 : batch) * a.length;
      const b_batch_offset = (b_batch_size === 1 ? 0 : batch) * b.length;
      const result_batch_offset = batch * a.length;

      for (let i = 0; i < a.length; i++) {
        result_data[result_batch_offset + i] =
          a_data[a_batch_offset + i] - b_data[b_batch_offset + i];
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in sub(): tensor " + result.id + ", a: " + a.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "sub");
  }

  static sub_assign(result, b) {
    const result_data = result.data;
    const b_data = b.data;
    if (b.batch_size !== 1 && result.batch_size !== b.batch_size)
      throw new Error("Batch size mismatch in sub_assign().");
    if (result.length !== b.length) throw new Error("Length mismatch in sub_assign().");

    const max_batch_size = Math.max(result.batch_size, b.batch_size);
    const result_batch_size = result.batch_size;
    const b_batch_size = b.batch_size;

    for (let batch = 0; batch < max_batch_size; batch++) {
      const result_batch_offset = (result_batch_size === 1 ? 0 : batch) * result.length;
      const b_batch_offset = (b_batch_size === 1 ? 0 : batch) * b.length;

      for (let i = 0; i < result.length; i++) {
        result_data[result_batch_offset + i] -= b_data[b_batch_offset + i];
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in sub_assign(): tensor " + result.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "sub_assign");
  }

  static div(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    const b_data = b.data;
    if (b.batch_size !== 1 && a.batch_size !== b.batch_size)
      throw new Error("Batch size mismatch in div().");
    if (a.length !== b.length) throw new Error("Length mismatch in div().");

    const max_batch_size = Math.max(a.batch_size, b.batch_size);
    const a_batch_size = a.batch_size;
    const b_batch_size = b.batch_size;

    for (let batch = 0; batch < max_batch_size; batch++) {
      const a_batch_offset = (a_batch_size === 1 ? 0 : batch) * a.length;
      const b_batch_offset = (b_batch_size === 1 ? 0 : batch) * b.length;
      const result_batch_offset = batch * a.length;

      for (let i = 0; i < a.length; i++) {
        result_data[result_batch_offset + i] =
          a_data[a_batch_offset + i] / b_data[b_batch_offset + i];
      }
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in div(): tensor " + result.id + ", a: " + a.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "div");
  }

  static dot(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    const b_data = b.data;
    if (b.batch_size !== 1 && a.batch_size !== b.batch_size)
      throw new Error("Batch size mismatch in dot().");
    if (a.length !== b.length) throw new Error("Length mismatch in dot().");
    for (let batch = 0; batch < a.batch_size; batch++) {
      const b_offset = b.batch_size === 1 ? 0 : batch * b.length;
      let sum = 0;
      for (let i = 0; i < a.length; i++) sum += a_data[batch * a.length + i] * b_data[b_offset + i];
      result_data[batch] = sum;
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in dot(): tensor " + result.id + ", a: " + a.id + ", b: " + b.id);
    }
    Tensor.debug_log_tensor(result.id, "dot");
  }

  static scale(result, a, b) {
    const result_data = result.data;
    const a_data = a.data;
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = a_data[i] * b;
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in scale(): tensor " + result.id + ", a: " + a.id + ", b: " + b);
    }
    Tensor.debug_log_tensor(result.id, "scale");
  }

  static relu(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    if (a.batch_size !== result.batch_size) throw new Error("Batch size mismatch in relu().");
    if (a.length !== result.length) throw new Error("Length mismatch in relu().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = Math.max(0, a_data[i]);
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in relu(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "relu");
  }

  static relu_backward(result, a, grad) {
    const result_data = result.data;
    const a_data = a.data;
    const grad_data = grad.data;
    if (a.batch_size !== grad.batch_size)
      throw new Error("Batch size mismatch in relu_backward().");
    if (a.length !== grad.length) throw new Error("Length mismatch in relu_backward().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = a_data[i] > 0 ? grad_data[i] : 0;
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in relu_backward(): tensor " + result.id + ", a: " + a.id + ", grad: " + grad.id
      );
    }
    Tensor.debug_log_tensor(result.id, "relu_backward");
  }

  static tanh(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    if (a.batch_size !== result.batch_size) throw new Error("Batch size mismatch in tanh().");
    if (a.length !== result.length) throw new Error("Length mismatch in tanh().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = Math.tanh(a_data[i]);
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in tanh(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "tanh");
  }

  static tanh_backward(result, a, grad) {
    const result_data = result.data;
    const a_data = a.data;
    const grad_data = grad.data;
    if (a.batch_size !== grad.batch_size)
      throw new Error("Batch size mismatch in tanh_backward().");
    if (a.length !== grad.length) throw new Error("Length mismatch in tanh_backward().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = grad_data[i] * (1 - a_data[i] * a_data[i]);
    }

    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in tanh_backward(): tensor " + result.id + ", a: " + a.id + ", grad: " + grad.id
      );
    }
    Tensor.debug_log_tensor(result.id, "tanh_backward");
  }

  static sigmoid(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    if (a.batch_size !== result.batch_size) throw new Error("Batch size mismatch in sigmoid().");
    if (a.length !== result.length) throw new Error("Length mismatch in sigmoid().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = 1 / (1 + Math.exp(-a_data[i]));
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in sigmoid(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "sigmoid");
  }

  static sigmoid_backward(result, a, grad) {
    const result_data = result.data;
    const a_data = a.data;
    const grad_data = grad.data;
    if (a.batch_size !== grad.batch_size)
      throw new Error("Batch size mismatch in sigmoid_backward().");
    if (a.length !== grad.length) throw new Error("Length mismatch in sigmoid_backward().");
    for (let i = 0; i < a.batched_length; i++) {
      result_data[i] = grad_data[i] * a_data[i] * (1 - a_data[i]);
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in sigmoid_backward(): tensor " + result.id + ", a: " + a.id + ", grad: " + grad.id
      );
    }
    Tensor.debug_log_tensor(result.id, "sigmoid_backward");
  }

  /** Stable log-sum-exp and its logits derivative, including saturated predictions. */
  static logits_loss(result, logits, target, grad, binary, enabled_logging, name) {
    const result_data = result.data;
    const logits_data = logits.data;
    const target_data = target.data;
    const grad_data = grad.data;
    if (logits.batch_size !== target.batch_size || logits.length !== target.length)
      throw new Error("Target mismatch in logits_loss()");
    const width = binary ? 1 : logits.shape.at(-1);
    const rows = logits.batched_length / width;
    let loss = 0;
    for (let start = 0; start < logits.batched_length; start += width) {
      if (binary) {
        const x = logits_data[start];
        const y = target_data[start];
        loss += Math.max(x, 0) - x * y + Math.log1p(Math.exp(-Math.abs(x)));
        grad_data[start] = (1 / (1 + Math.exp(-x)) - y) / rows;
        continue;
      }
      const end = start + width;
      let max = -Infinity;
      let mass = 0;
      for (let i = start; i < end; i++) {
        max = Math.max(max, logits_data[i]);
        mass += target_data[i];
      }
      let sum = 0;
      for (let i = start; i < end; i++) {
        grad_data[i] = Math.exp(logits_data[i] - max);
        sum += grad_data[i];
        loss += target_data[i] * (max - logits_data[i]);
      }
      loss += mass * Math.log(sum);
      for (let i = start; i < end; i++)
        grad_data[i] = ((mass * grad_data[i]) / sum - target_data[i]) / rows;
    }
    result_data[0] = loss / rows;
    if (!Number.isFinite(result_data[0])) throw new Error("Non-finite logits loss");
    if (enabled_logging) logger.log(`${Name.string(name)} Cross Entropy Loss: ${result_data[0]}`);
  }

  static mse_loss(result, target, output, enabled_logging = false, name = null) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in mse_loss().");
    if (target.length !== output.length) throw new Error("Length mismatch in mse_loss().");
    let loss = 0;
    for (let i = 0; i < target.batched_length; i++) {
      const diff = target_data[i] - output_data[i];
      loss += diff * diff;
    }
    if (target.batched_length > 0) {
      result_data[0] = loss / target.batched_length;
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in mse_loss(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    if (enabled_logging) {
      logger.log(`${Name.string(name)} MSE Loss: ${result_data[0]}`);
    }
    Tensor.debug_log_tensor(result.id, "mse_loss");
  }

  static mse_loss_prime(result, target, output) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in mse_loss_prime().");
    if (target.length !== output.length) throw new Error("Length mismatch in mse_loss_prime().");
    for (let i = 0; i < target.batched_length; i++) {
      result_data[i] = (2 * (output_data[i] - target_data[i])) / target.batched_length;
    }

    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in mse_loss_prime(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    Tensor.debug_log_tensor(result.id, "mse_loss_prime");
  }

  static softmax(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    if (a.batch_size !== result.batch_size) throw new Error("Batch size mismatch in softmax().");
    if (a.length !== result.length) throw new Error("Length mismatch in softmax().");
    const width = a.shape.at(-1);
    for (let start = 0; start < a.batched_length; start += width) {
      const end = start + width;
      let max = -Infinity;
      for (let i = start; i < end; i++) max = Math.max(max, a_data[i]);
      let sum = 0;
      for (let i = start; i < end; i++) {
        result_data[i] = Math.exp(a_data[i] - max);
        sum += result_data[i];
      }
      for (let i = start; i < end; i++) result_data[i] /= sum;
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in softmax(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "softmax");
  }

  static softmax_backward(result, a, grad) {
    const result_data = result.data;
    const a_data = a.data;
    const grad_data = grad.data;
    if (a.batch_size !== grad.batch_size)
      throw new Error("Batch size mismatch in softmax_backward().");
    if (a.length !== grad.length) throw new Error("Length mismatch in softmax_backward().");
    const width = a.shape.at(-1);
    for (let start = 0; start < a.batched_length; start += width) {
      const end = start + width;
      let dot = 0;
      for (let i = start; i < end; i++) dot += a_data[i] * grad_data[i];
      for (let i = start; i < end; i++) result_data[i] = a_data[i] * (grad_data[i] - dot);
    }

    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in softmax_backward(): tensor " + result.id + ", a: " + a.id + ", grad: " + grad.id
      );
    }
    Tensor.debug_log_tensor(result.id, "softmax_backward");
  }

  static cross_entropy_loss(result, target, output, enabled_logging = false, name = null) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in cross_entropy_loss().");
    if (target.length !== output.length)
      throw new Error("Length mismatch in cross_entropy_loss().");
    let loss = 0;
    for (let i = 0; i < target.batched_length; i++) {
      loss -= target_data[i] * Math.log(Math.max(output_data[i], 1e-30));
    }
    result_data[0] = (loss * output.shape.at(-1)) / target.batched_length;
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in cross_entropy_loss(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    if (enabled_logging) {
      logger.log(`${Name.string(name)} Cross Entropy Loss: ${result_data[0]}`);
    }
    Tensor.debug_log_tensor(result.id, "cross_entropy_loss");
  }

  static cross_entropy_loss_prime(result, target, output) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in cross_entropy_loss_prime().");
    if (target.length !== output.length)
      throw new Error("Length mismatch in cross_entropy_loss_prime().");
    for (let i = 0; i < target.batched_length; i++) {
      result_data[i] =
        output_data[i] <= 1e-30
          ? 0
          : (-target_data[i] * output.shape.at(-1)) / (target.batched_length * output_data[i]);
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in cross_entropy_loss_prime(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    Tensor.debug_log_tensor(result.id, "cross_entropy_loss_prime");
  }

  static binary_cross_entropy_loss(result, target, output, enabled_logging = false, name = null) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in binary_cross_entropy_loss().");
    if (target.length !== output.length)
      throw new Error("Length mismatch in binary_cross_entropy_loss().");
    // Define a small epsilon to prevent log(0) or log of negative values.
    const EPS = 1e-7;
    let loss = 0;
    for (let i = 0; i < target.batched_length; i++) {
      // Clamp output_data[i] so that it is within [EPS, 1 - EPS].
      const pred = Math.min(Math.max(output_data[i], EPS), 1 - EPS);

      // Calculate the loss using the clamped prediction.
      loss -= target_data[i] * Math.log(pred) + (1 - target_data[i]) * Math.log(1 - pred);
    }
    result_data[0] = loss / target.batched_length;
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in binary_cross_entropy_loss(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    if (enabled_logging) {
      logger.log(`${Name.string(name)} Binary Cross Entropy Loss: ${result_data[0]}`);
    }
    Tensor.debug_log_tensor(result.id, "binary_cross_entropy_loss");
  }

  static binary_cross_entropy_loss_prime(result, target, output) {
    const result_data = result.data;
    const target_data = target.data;
    const output_data = output.data;
    if (target.batch_size !== output.batch_size)
      throw new Error("Batch size mismatch in binary_cross_entropy_loss_prime().");
    if (target.length !== output.length)
      throw new Error("Length mismatch in binary_cross_entropy_loss_prime().");
    // Define a small epsilon to ensure predictions are within a valid range.
    const EPS = 1e-7;
    for (let i = 0; i < target.batched_length; i++) {
      // Clamp the output to [EPS, 1 - EPS] to avoid division by zero.
      const pred = Math.min(Math.max(output_data[i], EPS), 1 - EPS);

      result_data[i] =
        pred !== output_data[i]
          ? 0
          : (-target_data[i] / pred + (1 - target_data[i]) / (1 - pred)) / target.batched_length;
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in binary_cross_entropy_loss_prime(): tensor " +
          result.id +
          ", target: " +
          target.id +
          ", output: " +
          output.id
      );
    }
    Tensor.debug_log_tensor(result.id, "binary_cross_entropy_loss_prime");
  }

  static clip_l2_norm(result, max_norm) {
    const result_data = result.data;

    const l2_norm = Math.sqrt(result_data.reduce((sum, value) => sum + value * value, 0));
    const scale_factor = Math.min(1, max_norm / l2_norm);
    for (let i = 0; i < result.batched_length; i++) {
      result_data[i] *= scale_factor;
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in clip_l2_norm(): tensor " + result.id + ", max_norm: " + max_norm);
    }
    Tensor.debug_log_tensor(result.id, "clip_l2_norm");
  }

  static batch_reduce_mean(result, a) {
    const result_data = result.data;
    const a_data = a.data;
    for (let j = 0; j < a.length; j++) {
      let sum = 0;
      for (let i = 0; i < a.batch_size; i++) {
        sum += a_data[i * a.length + j];
      }
      result_data[j] = sum / a.batch_size;
    }
    if (result_data.some(isNaN)) {
      throw new Error("NaN in batch_reduce_mean(): tensor " + result.id + ", a: " + a.id);
    }
    Tensor.debug_log_tensor(result.id, "batch_reduce_mean");
  }

  static adam_moment_update(
    result,
    m_tensor,
    v_tensor,
    grad,
    beta1,
    beta2,
    t,
    epsilon,
    learning_rate
  ) {
    const result_data = result.data;
    const m_tensor_data = m_tensor.data;
    const v_tensor_data = v_tensor.data;
    const grad_data = grad.data;
    if (
      grad.batched_length !== result.batched_length ||
      m_tensor.batched_length !== result.batched_length ||
      v_tensor.batched_length !== result.batched_length
    )
      throw new Error("Adam tensor size mismatch");
    // Optional: Early check for NaN or infinite values in the gradient.
    if (grad_data.some((value) => !Number.isFinite(value))) {
      throw new Error("Invalid gradient values detected before Adam update.");
    }
    // Loop over each element in the tensor data.
    const correction1 = 1 - Math.pow(beta1, t);
    const correction2 = 1 - Math.pow(beta2, t);
    for (let i = 0; i < result.batched_length; i++) {
      // Update biased first moment estimate.
      m_tensor_data[i] = beta1 * m_tensor_data[i] + (1 - beta1) * grad_data[i];
      // Update biased second raw moment estimate.
      v_tensor_data[i] = beta2 * v_tensor_data[i] + (1 - beta2) * (grad_data[i] * grad_data[i]);
      // Compute bias-corrected first moment.
      const m_hat = m_tensor_data[i] / correction1;
      // Compute bias-corrected second moment.
      const v_hat = v_tensor_data[i] / correction2;
      // Update the variable (in-place).
      result_data[i] -= (learning_rate * m_hat) / (Math.sqrt(v_hat) + epsilon);
    }
    if (result_data.some(isNaN)) {
      throw new Error(
        "NaN in adam_moment_update(): tensor " +
          result.id +
          ", m_tensor: " +
          m_tensor.id +
          ", v_tensor: " +
          v_tensor.id +
          ", grad: " +
          grad.id +
          ", beta1: " +
          beta1 +
          ", beta2: " +
          beta2 +
          ", t: " +
          t +
          ", epsilon: " +
          epsilon +
          ", learning_rate: " +
          learning_rate
      );
    }
    Tensor.debug_log_tensor(result.id, "adam_moment_update");
  }

  static compile(store) {
    this.store = store;
  }

  static run() {
    const tensors = Tensor.pool;

    for (let i = 0; i < this.store.ops.length; i++) {
      const op = this.store.ops.get(i);
      const params_start = op.param_start;
      const op_name = op_type_names.get(op.type) ?? op.type;

      MLTrace.log("ops.cpu.op.begin", { index: i, type: op_name, result: op.result });

      switch (op.type) {
        case MLOpType.CREATE_ZERO_TENSOR:
          tensors[op.result].data.fill(0);
          break;
        case MLOpType.FUSED_MUL_ADD: {
          const result = tensors[op.result];
          const a = tensors[this.store.params.get_element(params_start)];
          const b = tensors[this.store.params.get_element(params_start + 1)];
          const c = tensors[this.store.params.get_element(params_start + 2)];
          if (a.batched_length !== b.batched_length || a.batched_length !== c.batched_length)
            throw new Error("Length mismatch in fused_mul_add()");
          const result_data = result.data,
            a_data = a.data,
            b_data = b.data,
            c_data = c.data;
          for (let j = 0; j < a.batched_length; j++)
            result_data[j] = a_data[j] * b_data[j] + c_data[j];
          break;
        }
        case MLOpType.INIT_RANDOM:
          this.init_random(tensors[op.result], this.store.params.get_element(params_start));
          break;
        case MLOpType.INIT_HE:
          this.init_he(tensors[op.result]);
          break;
        case MLOpType.INIT_GLOROT:
          this.init_glorot(tensors[op.result], this.store.params.get_element(params_start));
          break;
        case MLOpType.MAT_MUL:
          this.mat_mul(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.DENSE_BACKWARD:
          this.dense_backward(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            tensors[this.store.params.get_element(params_start + 2)],
            tensors[this.store.params.get_element(params_start + 3)]
          );
          break;
        case MLOpType.FILL:
          this.fill(
            tensors[op.result],
            this.store.params.get_element(params_start),
            this.store.params.get_element(params_start + 1),
            this.store.params.get_element(params_start + 2)
          );
          break;
        case MLOpType.EXTEND:
          const add_dim_count = this.store.params.get_element(params_start + 1);
          const add_dims = this.store.params.get(params_start + 2, add_dim_count);
          this.extend(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            add_dims,
            this.store.params.get_element(params_start + op.param_count - 1)
          );
          break;
        case MLOpType.RESHAPE:
          this.reshape(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            this.store.params.get(params_start + 1, op.param_count - 1)
          );
          break;
        case MLOpType.COPY:
          this.copy(
            tensors[this.store.params.get_element(params_start)],
            tensors[op.result],
            this.store.params.get_element(params_start + 1),
            this.store.params.get_element(params_start + 2),
            this.store.params.get_element(params_start + 3)
          );
          break;
        case MLOpType.CLONE:
          this.clone(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.TRANSPOSE:
          this.transpose(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;

        case MLOpType.ADD:
          this.add(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.SUB:
          this.sub(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.SUB_ASSIGN:
          this.sub_assign(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.DIV:
          this.div(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );

          break;
        case MLOpType.DOT:
          this.dot(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.SCALE:
          this.scale(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            this.store.params.get_element(params_start + 1)
          );
          break;
        case MLOpType.RELU:
          this.relu(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.RELU_BACKWARD:
          this.relu_backward(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.TANH:
          this.tanh(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.TANH_BACKWARD:
          this.tanh_backward(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.SIGMOID:
          this.sigmoid(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.SIGMOID_BACKWARD:
          this.sigmoid_backward(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.LOGITS_LOSS:
          this.logits_loss(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            tensors[this.store.params.get_element(params_start + 2)],
            this.store.params.get_element(params_start + 3),
            this.store.params.get_element(params_start + 4),
            this.store.params.get_element(params_start + 5)
          );
          break;
        case MLOpType.MSE_LOSS:
          this.mse_loss(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            this.store.params.get_element(params_start + 2),
            this.store.params.get_element(params_start + 3)
          );
          break;
        case MLOpType.MSE_LOSS_PRIME:
          this.mse_loss_prime(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.ATTENTION:
        case MLOpType.ATTENTION_BACKWARD: {
          const p = (i) => this.store.params.get_element(params_start + i);
          const tensor = (i) => (p(i) < 0 ? null : tensors[p(i)]);
          const backward = op.type === MLOpType.ATTENTION_BACKWARD;
          attention_cpu(
            tensors[op.result],
            tensor(0),
            tensor(1),
            tensor(2),
            p(3),
            tensor(4),
            tensor(5),
            backward ? tensor(6) : null,
            backward ? tensor(7) : null,
            backward ? tensor(8) : null,
            backward ? tensor(9) : null
          );
          break;
        }
        case MLOpType.SOFTMAX:
          this.softmax(tensors[op.result], tensors[this.store.params.get_element(params_start)]);
          break;
        case MLOpType.SOFTMAX_BACKWARD:
          this.softmax_backward(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.CROSS_ENTROPY_LOSS:
          this.cross_entropy_loss(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            this.store.params.get_element(params_start + 2),
            this.store.params.get_element(params_start + 3)
          );
          break;
        case MLOpType.CROSS_ENTROPY_LOSS_PRIME:
          this.cross_entropy_loss_prime(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.BINARY_CROSS_ENTROPY_LOSS:
          this.binary_cross_entropy_loss(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            this.store.params.get_element(params_start + 2),
            this.store.params.get_element(params_start + 3)
          );
          break;
        case MLOpType.BINARY_CROSS_ENTROPY_LOSS_PRIME:
          this.binary_cross_entropy_loss_prime(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)]
          );
          break;
        case MLOpType.CLIP_L2_NORM:
          this.clip_l2_norm(tensors[op.result], this.store.params.get_element(params_start));
          break;
        case MLOpType.BATCH_REDUCE_MEAN:
          this.batch_reduce_mean(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)]
          );
          break;
        case MLOpType.ADAM_MOMENT_UPDATE:
          this.adam_moment_update(
            tensors[op.result],
            tensors[this.store.params.get_element(params_start)],
            tensors[this.store.params.get_element(params_start + 1)],
            tensors[this.store.params.get_element(params_start + 2)],
            this.store.params.get_element(params_start + 3),
            this.store.params.get_element(params_start + 4),
            this.store.params.get_element(params_start + 5),
            this.store.params.get_element(params_start + 6),
            this.store.params.get_element(params_start + 7)
          );
          break;
        case MLOpType.WRITE_TENSOR: {
          const index = this.store.params.get_element(params_start);
          const tensor = tensors[op.result];
          if (!Number.isInteger(index) || index < 0 || index >= tensor.batched_length)
            throw new RangeError("Invalid tensor write index");
          tensor.data[index] = this.store.params.get_element(params_start + 1);
          break;
        }
        case MLOpType.READ_TENSOR: {
          const index = this.store.params.get_element(params_start + 1);
          const tensor = tensors[this.store.params.get_element(params_start)];
          if (!Number.isInteger(index) || index < 0 || index >= tensor.batched_length)
            throw new RangeError("Invalid tensor read index");
          tensors[op.result].data[0] = tensor.data[index];
          break;
        }
        default:
          throw new Error(`Unknown operation type: ${op.type}`);
      }
    }
    return tensors;
  }
}
