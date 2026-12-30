import { Tensor } from "../math/tensor.js";
import { MLOps } from "../ops/ops.js";
import { Layer } from "../layer.js";
import {
  DataChannel,
  DataProviderRegistry,
  get_provider_shape,
  normalize_provider_batch,
  require_positive_integer,
} from "../data/data_provider.js";
import "../data/providers/index.js";

const number_name = "number";
const input_layer_error = "InputLayer not initialized correctly.";

/**
 * A simple ring buffer for training batches.
 *
 * Each training batch is an object with "input" and "target" properties.
 * This fixed‑capacity queue avoids array shifting overhead.
 */
export class TrainingQueue {
  /**
   * @param {number} capacity - Maximum number of batches to hold.
   */
  constructor(capacity) {
    this.capacity = capacity;
    this.buffer = new Array(capacity);
    this.head = 0;
    this.tail = 0;
    this.count = 0;
  }

  /**
   * Adds a training batch to the queue.
   * If the queue is full, it overwrites the oldest batch.
   *
   * @param {Object} batch - An object with properties { input, target }.
   */
  push(batch) {
    if (this.count === this.capacity) {
      const oldest = this.buffer[this.tail];
      oldest.input?.dispose();
      oldest.target?.dispose();
      this.buffer[this.tail] = batch;
      this.tail = (this.tail + 1) % this.capacity;
      this.head = (this.head + 1) % this.capacity;
    } else {
      this.buffer[this.tail] = batch;
      this.tail = (this.tail + 1) % this.capacity;
      this.count++;
    }
  }

  /**
   * Removes and returns the oldest training batch.
   *
   * @returns {Object|null} The batch object or null if empty.
   */
  shift() {
    if (this.count === 0) return null;
    const batch = this.buffer[this.head];
    this.buffer[this.head] = null;
    this.head = (this.head + 1) % this.capacity;
    this.count--;
    return batch;
  }

  /**
   * Returns the oldest training batch without removing it.
   *
   * @returns {Object|null} The batch object or null if empty.
   */
  peek() {
    if (this.count === 0) return null;
    return this.buffer[this.head];
  }

  /**
   * Returns a batch of samples from the queue.
   *
   * @param {number} batch_size - The size of the batch to return.
   * @returns {Object} An object with properties { input, target }.
   */
  #next_return_value = { input: null, target: null };
  next(batch_size, dispose_original = true) {
    const samples = [];

    this.#next_return_value.input = null;
    this.#next_return_value.target = null;

    // Dequeue samples up to batch_size
    while (samples.length < batch_size && this.length > 0) {
      const batch = this.shift();
      if (batch) {
        samples.push(batch);
      }
    }

    if (samples.length === 0) {
      return this.#next_return_value;
    }

    const has_complete_batch = samples.every(
      (sample) => sample.input !== null && sample.target !== null
    );

    if (!has_complete_batch) {
      if (dispose_original) {
        for (let i = 0; i < samples.length; i++) {
          samples[i].input?.dispose();
          samples[i].target?.dispose();
        }
      }
      return this.#next_return_value;
    }

    // Stack samples into batches
    // Note: Tensors are marked persistent=true when added, so they are safe here.
    // We make the *new* stacked tensors immediate=true as they are transient for this step.
    const resident_input = samples.some(
      (s) => s.input.gpu_owner && (!s.input.host_valid || s.input.gpu_owner === MLOps.backend)
    );
    const resident_target = samples.some(
      (s) => s.target.gpu_owner && (!s.target.host_valid || s.target.gpu_owner === MLOps.backend)
    );
    const input_batch = Tensor.stack(
      samples.map((s) => s.input),
      null,
      !resident_input
    );
    const target_batch = Tensor.stack(
      samples.map((s) => s.target),
      null,
      !resident_target
    );

    if (dispose_original) {
      // Dispose consumed sample tensors now that they're batched or discarded.
      for (let i = 0; i < samples.length; i++) {
        if (samples[i].input !== null) {
          if (resident_input || (resident_target && samples[i].input === samples[i].target))
            MLOps.retire_after_run(samples[i].input);
          else samples[i].input.dispose();
        }
        if (samples[i].target !== null) {
          if (resident_target || (resident_input && samples[i].input === samples[i].target))
            MLOps.retire_after_run(samples[i].target);
          else samples[i].target.dispose();
        }
      }
    }

    this.#next_return_value.input = input_batch;
    this.#next_return_value.target = target_batch;

    return this.#next_return_value;
  }

  /**
   * @returns {number} The current number of items in the queue.
   */
  get length() {
    return this.count;
  }
}

/**
 * Input layer class for handling input data and targets.
 *
 * This layer serves as the entry point for data into a neural network. It manages:
 * - A queue of training samples (input/target tensor pairs)
 * - Batching of samples for mini-batch training
 * - Proper tensor lifecycle management (persistence, disposal)
 *
 * The Input layer doesn't transform data like other layers - instead it:
 * 1. Stores incoming training data in its queue
 * 2. During forward pass, dequeues batches of samples
 * 3. Makes the target tensors available to loss layers
 * 4. Passes the input tensors to subsequent layers
 *
 * Configuration properties:
 * - capacity: Maximum number of samples that can be stored in the queue
 * - batch_size: Number of samples to combine into a single batch
 *
 * This layer is typically used as the root of a neural network subnet.
 *
 * Note: inputs can still be provided as arguments to the forward pass from external sources, and they will be used instead of the training
 * data in the queue, unless the input is null. If the target is null, the target from the effective context will be used.
 */
export class Input {
  /**
   * Initializes the InputLayer, creating the internal training queue.
   * Properties expected: { capacity: number, batch_size: number }
   */
  static initialize(layer) {
    Input.ensure_training_queue(layer);
  }

  /**
   * Create the training queue that we use to push inputs + targets
   * through the network during training.
   */
  static ensure_training_queue(layer) {
    const props = layer?.properties;
    if (
      !props ||
      typeof props.capacity !== number_name ||
      typeof props.batch_size !== number_name
    ) {
      throw new Error(input_layer_error);
    }

    if (!layer.training_queue || layer.training_queue.capacity !== props.capacity) {
      layer.training_queue = new TrainingQueue(props.capacity);
      layer.current_input_batch = null;
      layer.current_target_batch = null;
      layer.pending_input_batch = null;
      layer.pending_target_batch = null;
    }

    layer.batch_size = props.batch_size;
    layer.data_providers ??= new Map();

    return layer.training_queue;
  }

  static resolve_provider(provider_or_kind, options = {}) {
    if (typeof provider_or_kind === "string") {
      return DataProviderRegistry.create(provider_or_kind, options);
    }

    if (provider_or_kind.next && provider_or_kind.describe) {
      return provider_or_kind;
    }

    throw new Error("Invalid input data provider.");
  }

  static set_data_provider(layer, channel, provider_or_kind, options = {}) {
    Input.ensure_training_queue(layer);

    if (!Object.values(DataChannel).includes(channel)) {
      throw new Error(`Invalid input data channel: ${channel}`);
    }

    if (provider_or_kind === null) {
      layer.data_providers.delete(channel);
      return null;
    }

    const provider = Input.resolve_provider(provider_or_kind, options);
    layer.data_providers.set(channel, provider);

    return provider;
  }

  static get_data_provider(layer, channel) {
    Input.ensure_training_queue(layer);
    return layer.data_providers.get(channel);
  }

  static get_input_shape(layer) {
    const input_provider = Input.get_data_provider(layer, DataChannel.INPUT);
    return get_provider_shape(input_provider);
  }

  static provider_batch_to_tensor(batch) {
    const normalized_batch = normalize_provider_batch(batch);
    if (!normalized_batch) {
      return null;
    }

    if (normalized_batch.tensor) {
      return normalized_batch.tensor;
    }

    return Tensor.create(
      normalized_batch.data,
      normalized_batch.shape,
      normalized_batch.batch_size,
      normalized_batch.ArrayType
    );
  }

  static pump_data_providers(layer) {
    Input.ensure_training_queue(layer);

    if (layer.training_queue.length > 0) {
      return false;
    }

    const input_provider = layer.data_providers.get(DataChannel.INPUT);
    if (!input_provider || input_provider.is_paused()) {
      return false;
    }

    const target_provider = layer.data_providers.get(DataChannel.TARGET);
    if (target_provider?.is_paused()) {
      return false;
    }

    const count = require_positive_integer(layer.properties.batch_size, "samples_per_step");
    const input_batch = input_provider.next(count, {
      channel: DataChannel.INPUT,
      input_layer: layer,
    });
    const input_tensor = Input.provider_batch_to_tensor(input_batch);

    if (!input_tensor) {
      return false;
    }

    let target_tensor = null;
    if (target_provider) {
      const target_batch = target_provider.next(count, {
        channel: DataChannel.TARGET,
        input_layer: layer,
        input_batch,
        input_tensor,
      });
      target_tensor = Input.provider_batch_to_tensor(target_batch);
    }

    // Treat as combined input/target when there is no target tensor batch
    if (!target_tensor) {
      target_tensor = input_tensor;
    }

    if (target_tensor) {
      Input.add_sample_batch(layer, input_tensor, target_tensor);
    } else {
      Input.add_input_batch(layer, input_tensor);
    }

    return true;
  }

  /**
   * Adds a single batch (input and target tensors) to the layer's queue.
   *
   * @param {LayerData} layer - The input layer instance.
   * @param {Tensor} input_batch - The input tensor for the batch.
   * @param {Tensor} target_batch - The target tensor for the batch.
   */
  static add_sample_batch(layer, input_batch, target_batch, mark_persistent = true) {
    const training_queue = Input.ensure_training_queue(layer);
    // Ensure tensors passed in won't be disposed prematurely
    input_batch.persistent = mark_persistent;
    target_batch.persistent = mark_persistent;
    training_queue.push({ input: input_batch, target: target_batch });
  }

  static add_input_batch(layer, input_batch, mark_persistent = true) {
    Input.ensure_training_queue(layer);
    input_batch.persistent = mark_persistent;

    if (layer.pending_target_batch) {
      const target_batch = layer.pending_target_batch;
      layer.pending_target_batch = null;
      Input.add_sample_batch(layer, input_batch, target_batch);
      return;
    }

    if (layer.pending_input_batch) {
      layer.pending_input_batch.dispose();
    }

    layer.pending_input_batch = input_batch;
  }

  static add_target_batch(layer, target_batch, mark_persistent = true) {
    Input.ensure_training_queue(layer);
    target_batch.persistent = mark_persistent;

    if (layer.pending_input_batch) {
      const input_batch = layer.pending_input_batch;
      layer.pending_input_batch = null;
      Input.add_sample_batch(layer, input_batch, target_batch);
      return;
    }

    if (layer.pending_target_batch) {
      layer.pending_target_batch.dispose();
    }

    layer.pending_target_batch = target_batch;
  }

  /**
   * Forward pass for the InputLayer.
   * Dequeues samples, creates a batch, stores target batch in context, returns input batch.
   */
  static forward(layer, input_tensor, target_tensor = null /* unused */) {
    const training_queue = Input.ensure_training_queue(layer);
    if (!input_tensor) Input.pump_data_providers(layer);

    let { input, target } = input_tensor
      ? { input: input_tensor, target: null }
      : training_queue.next(layer.batch_size);

    // Store batches for access by other layers/context
    layer.current_input_batch = input;
    layer.current_target_batch = target;

    // Store target batch in the effective training context for loss layers
    const context = Layer.get_effective_context(layer.id);
    context.target_batch = target;

    // Return the input batch to be passed to children
    return input;
  }

  /**
   * Backward pass for the InputLayer.
   * Input layers typically don't participate in backpropagation calculations, so this just forwards the gradient.
   */
  static backward(layer, grad_output_tensor, target_tensor = null /* unused */) {
    // Input layer is a source, gradient calculation stops here.
    // We just return the incoming gradient, signifying it's passed through unchanged
    // conceptually, though it won't actually be used by any parent.
    return grad_output_tensor;
  }
}
