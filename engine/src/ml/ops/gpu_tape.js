import { Tensor } from "../math/tensor.js";
import { attention_shape } from "../math/attention.js";
import { MLOpType as Op, op_type_names } from "./op_types.js";

export const GPU_TAPE_PARAM_WORDS = 32;
const elementwise = "elementwise";
const rowwise = "rowwise";
const reduce = "reduce";
const tiled = "matmul_tiled";

function require_shape(condition, message) {
  if (!condition) throw new Error(message);
}

function strides(shape) {
  const result = new Array(shape.length);
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    result[i] = stride;
    stride *= shape[i];
  }
  return result;
}

/** Compiles the same CPU operation tape into GPU dispatches and arena addresses. */
export class GPUTape {
  constructor(limits, next_seed, arena) {
    this.store = null;
    this.limits = limits;
    this.next_seed = next_seed;
    this.arena = arena;
    this.written_ranges = [];
    this.tensors = new Map();
    this.tensor_pool = [];
    this.dispatches = [];
    this.dispatch_pool = [];
    this.dimensions = [];
    this.logs = [];
    this.length = 0;
  }

  record(store) {
    this.store = store;
    this.arena.begin();
    this.tensors.clear();
    this.dispatches.length = this.dimensions.length = this.logs.length = this.length = 0;
    for (let i = 0; i < store.ops.length; i++) this.compile_op(store.ops.get(i));
    for (let i = this.tensors.size; i < this.tensor_pool.length; i++) {
      this.tensor_pool[i].tensor = this.tensor_pool[i].data = null;
    }
    this.add_validation();
    this.length = this.arena.end;
    this.store = null;
    return this;
  }

  allocate(length) {
    return this.arena.temporary(length);
  }

  tensor(id, access = "read") {
    const t = Tensor.pool[id];
    if (!t || !Tensor.allocated_flags[id] || t.array_type !== Float32Array)
      throw new Error("WebGPU ML requires a live Float32 tensor: " + id);
    let entry = this.tensors.get(id);
    if (!entry) {
      entry = this.tensor_pool[this.tensors.size] ??= {};
      entry.tensor = t;
      entry.generation = t.generation;
      entry.data = t._data;
      entry.slot = this.arena.tensor(t);
      entry.offset = entry.slot.offset;
      entry.written = false;
      entry.needs_initial = false;
      this.tensors.set(id, entry);
    }
    if (!entry.written && access !== "write") entry.needs_initial = true;
    if (access !== "read") entry.written = true;
    return entry;
  }

  add_validation() {
    const ranges = this.written_ranges;
    ranges.length = 0;
    for (const entry of this.tensors.values()) if (entry.written) ranges.push(entry);
    if (!ranges.length) return;
    ranges.sort((a, b) => a.offset - b.offset);
    const start = this.dimensions.length;
    let prefix = 0;
    let count = 0;
    for (const entry of ranges) {
      const length = entry.slot.length;
      const last = start + (count - 1) * 3;
      if (
        count > 0 &&
        this.dimensions[last] + this.dimensions[last + 2] - this.dimensions[last + 1] ===
          entry.offset
      ) {
        prefix += length;
        this.dimensions[last + 2] = prefix;
      } else {
        this.dimensions.push(entry.offset, prefix, prefix + length);
        prefix += length;
        count++;
      }
    }
    const cmd = this.dispatch(42, prefix, 0);
    cmd.words[8] = start;
    cmd.words[9] = count;
  }

  dispatch(type, count, dst, entry = elementwise) {
    if (!count) return null;
    let command = this.dispatch_pool[this.dispatches.length];
    if (!command) {
      const words = new Uint32Array(GPU_TAPE_PARAM_WORDS);
      command = { words, floats: new Float32Array(words.buffer), entry: null, x: 0, y: 0 };
      this.dispatch_pool[this.dispatches.length] = command;
    }
    const words = command.words;
    words.fill(0);
    words[0] = type;
    words[1] = count;
    words[2] = dst;
    const groups = entry === rowwise ? count : Math.ceil(count / 64);
    const limit = this.limits.maxComputeWorkgroupsPerDimension;
    const x = Math.min(limit, groups);
    const y = Math.ceil(groups / x);
    if (y > limit) throw new RangeError("ML dispatch exceeds GPU workgroup limits");
    command.entry = entry;
    command.x = x;
    command.y = y;
    this.dispatches.push(command);
    return command;
  }

  tiled_product(dst, a, b, rows, inner, cols, transpose_a = false, transpose_b = false) {
    const cmd = this.dispatch(Op.MAT_MUL, rows * cols, dst);
    cmd.entry = tiled;
    cmd.x = Math.ceil(cols / 8);
    cmd.y = Math.ceil(rows / 8);
    cmd.words.set([a, b], 3);
    cmd.words.set([rows, inner, cols, 1], 8);
    cmd.words.set([Number(transpose_a), Number(transpose_b)], 18);
  }

  reduction(type, count, dst, a, b, factor, norm = false) {
    const partials = Math.min(1024, Math.max(1, Math.ceil(count / 512)));
    const scratch = this.allocate(partials);
    const first = this.dispatch(type, count, scratch, reduce);
    first.words[3] = a;
    first.words[4] = b;
    first.words[8] = partials;
    first.x = partials;
    first.y = 1;
    const last = this.dispatch(40, partials, dst, reduce);
    last.words[3] = scratch;
    last.words[8] = 1;
    last.words[9] = norm ? 2 : 1;
    last.floats[12] = factor;
    last.x = last.y = 1;
  }

  compile_op(op) {
    const type = op.type;
    const p = (i) => this.store.params.get_element(op.param_start + i);
    const mutating =
      type === Op.FILL ||
      type === Op.COPY ||
      type === Op.SUB_ASSIGN ||
      type === Op.CLIP_L2_NORM ||
      type === Op.ADAM_MOMENT_UPDATE ||
      type === Op.WRITE_TENSOR;
    const output = this.tensor(op.result, mutating ? "mutate" : "write");
    const dst = output.offset;
    const result = output.tensor;
    const n = result.batched_length;
    const input = (i, access = "read") => this.tensor(p(i), access);
    const command = (count = n, entry = elementwise, target = dst) =>
      this.dispatch(type, count, target, entry);
    const binary = () => {
      const a = input(0);
      const b = input(1);
      require_shape(
        a.tensor.length === b.tensor.length &&
          (b.tensor.batch_size === 1 || a.tensor.batch_size === b.tensor.batch_size),
        "Incompatible binary tensor shapes"
      );
      require_shape(n === a.tensor.batched_length, "Invalid binary result shape");
      const cmd = command();
      cmd.words[3] = a.offset;
      cmd.words[4] = b.offset;
      cmd.words[6] = a.tensor.length;
      cmd.words[8] = b.tensor.batch_size;
      return cmd;
    };
    const unary = () => {
      const a = input(0);
      require_shape(a.tensor.batched_length === n, "Invalid unary tensor shape");
      const cmd = command();
      cmd.words[3] = a.offset;
      return cmd;
    };
    const matched = (a, b) =>
      require_shape(
        a.tensor.length === b.tensor.length && a.tensor.batch_size === b.tensor.batch_size,
        "Incompatible tensor shapes"
      );
    const same_elements = (a) =>
      require_shape(a.tensor.batched_length === n, "Incompatible tensor length");

    switch (type) {
      case Op.CREATE_ZERO_TENSOR:
        command();
        break;
      case Op.INIT_RANDOM:
      case Op.INIT_HE:
      case Op.INIT_GLOROT: {
        const cmd = command();
        cmd.words[8] = this.next_seed();
        cmd.floats[12] =
          type === Op.INIT_RANDOM
            ? p(0)
            : 2 * Math.sqrt(6 / (result.shape[0] + (type === Op.INIT_GLOROT ? p(0) : 0)));
        break;
      }
      case Op.MAT_MUL: {
        const a = input(0),
          b = input(1);
        const [m, inner] = a.tensor.shape,
          [other, cols] = b.tensor.shape;
        require_shape(
          a.tensor.shape.length === 2 &&
            b.tensor.shape.length === 2 &&
            inner === other &&
            (b.tensor.batch_size === 1 || b.tensor.batch_size === a.tensor.batch_size) &&
            n === m * cols * a.tensor.batch_size,
          "Incompatible matrix multiplication shapes"
        );
        const cmd = command();
        cmd.words.set([a.offset, b.offset], 3);
        cmd.words.set([m, inner, cols, b.tensor.batch_size], 8);
        const x = Math.ceil(cols / 8),
          y = Math.ceil((m * a.tensor.batch_size) / 8);
        if (
          b.tensor.batch_size === 1 &&
          x <= this.limits.maxComputeWorkgroupsPerDimension &&
          y <= this.limits.maxComputeWorkgroupsPerDimension
        ) {
          cmd.entry = tiled;
          cmd.x = x;
          cmd.y = y;
        }
        break;
      }
      case Op.DENSE_BACKWARD: {
        const a = input(0),
          b = input(1),
          c = input(2),
          weights_grad = input(3, "write");
        const [features, units] = b.tensor.shape;
        const rows = a.tensor.batch_size * a.tensor.shape[0];
        require_shape(
          b.tensor.batch_size === 1 &&
            a.tensor.shape[1] === features &&
            c.tensor.batch_size === a.tensor.batch_size &&
            c.tensor.shape[0] === a.tensor.shape[0] &&
            c.tensor.shape[1] === units &&
            n === rows * (features - 1) &&
            weights_grad.tensor.batched_length === features * units,
          "Incompatible dense backward shapes"
        );
        const limit = this.limits.maxComputeWorkgroupsPerDimension * 8;
        if (rows >= 64 && Math.max(rows, features, units) <= limit) {
          this.tiled_product(dst, c.offset, b.offset, rows, units, features - 1, false, true);
          this.tiled_product(
            weights_grad.offset,
            a.offset,
            c.offset,
            features,
            rows,
            units,
            true,
            false
          );
        } else {
          const cmd = command(n + weights_grad.tensor.batched_length);
          cmd.words.set(
            [a.offset, b.offset, c.offset, 0, weights_grad.offset, features, units, rows],
            3
          );
        }
        break;
      }
      case Op.TRANSPOSE: {
        const a = input(0);
        same_elements(a);
        require_shape(a.tensor.shape.length === 2, "Transpose requires a matrix");
        const cmd = command();
        cmd.words[3] = a.offset;
        cmd.words.set(a.tensor.shape, 8);
        break;
      }
      case Op.FILL: {
        require_shape(
          Number.isInteger(p(1)) &&
            Number.isInteger(p(2)) &&
            p(1) >= 0 &&
            p(2) >= 0 &&
            p(1) + p(2) <= n,
          "Invalid tensor fill range"
        );
        const cmd = command(p(2));
        if (cmd) {
          cmd.words[8] = p(1);
          cmd.floats[12] = p(0);
        }
        break;
      }
      case Op.EXTEND: {
        const a = input(0);
        const shape = a.tensor.shape;
        require_shape(
          a.tensor.batch_size === result.batch_size && result.shape.length === shape.length,
          "Invalid extend dimensions"
        );
        const rs = strides(result.shape),
          as = strides(shape),
          offset = this.dimensions.length;
        for (let i = 0; i < shape.length; i++) {
          require_shape(
            result.shape[i] === shape[i] + (i < p(1) ? p(i + 2) : 0),
            "Invalid extend shape"
          );
          this.dimensions.push(shape[i], rs[i], as[i]);
        }
        const cmd = command();
        cmd.words[3] = a.offset;
        cmd.words.set([a.tensor.length, result.length, offset, shape.length], 6);
        cmd.floats[12] = p(op.param_count - 1);
        break;
      }
      case Op.RESHAPE:
      case Op.CLONE:
        unary();
        break;
      case Op.COPY: {
        const a = input(0);
        const dest_offset = p(1),
          size = p(2),
          source_offset = p(3);
        require_shape(
          [dest_offset, size, source_offset].every(Number.isInteger) &&
            dest_offset >= 0 &&
            size >= 0 &&
            source_offset >= 0 &&
            source_offset + size <= a.tensor.batched_length &&
            dest_offset + size <= n,
          "Invalid tensor copy range"
        );
        const cmd = command(a.offset === dst ? Number(size > 0) : size);
        if (cmd) {
          cmd.words[3] = a.offset;
          cmd.words.set([size, source_offset, dest_offset], 8);
        }
        break;
      }
      case Op.ADD:
      case Op.SUB:
      case Op.DIV:
        binary();
        break;
      case Op.SUB_ASSIGN: {
        const b = input(0);
        require_shape(
          b.tensor.length === result.length &&
            (b.tensor.batch_size === 1 || b.tensor.batch_size === result.batch_size),
          "Invalid sub_assign shape"
        );
        const cmd = command();
        cmd.words[4] = b.offset;
        cmd.words[6] = result.length;
        cmd.words[8] = b.tensor.batch_size;
        break;
      }
      case Op.SCALE: {
        const cmd = unary();
        cmd.floats[12] = p(1);
        break;
      }
      case Op.FUSED_MUL_ADD: {
        const a = input(0),
          b = input(1),
          c = input(2);
        same_elements(a);
        same_elements(b);
        same_elements(c);
        command().words.set([a.offset, b.offset, c.offset], 3);
        break;
      }
      case Op.RELU:
      case Op.TANH:
      case Op.SIGMOID:
        unary();
        break;
      case Op.RELU_BACKWARD:
      case Op.TANH_BACKWARD:
      case Op.SIGMOID_BACKWARD:
      case Op.MSE_LOSS_PRIME:
      case Op.CROSS_ENTROPY_LOSS_PRIME:
      case Op.BINARY_CROSS_ENTROPY_LOSS_PRIME: {
        const a = input(0),
          b = input(1);
        matched(a, b);
        same_elements(a);
        const cmd = command();
        cmd.words.set([a.offset, b.offset], 3);
        cmd.words[8] = b.tensor.shape.at(-1);
        break;
      }
      case Op.ATTENTION:
      case Op.ATTENTION_BACKWARD: {
        const q = input(0),
          k = input(1),
          v = input(2);
        const mask = p(4) < 0 ? null : input(4);
        const bias = p(5) < 0 ? null : input(5);
        const backward = type === Op.ATTENTION_BACKWARD;
        const grad = backward ? input(6) : null;
        const shape = attention_shape(
          q.tensor,
          k.tensor,
          v.tensor,
          p(3),
          mask?.tensor,
          bias?.tensor,
          grad?.tensor
        );
        const { queries, keys, heads, head_width, value_head, batches } = shape;
        const rows = queries * heads * batches;
        const weights = this.allocate(rows * keys);
        const initialize = (cmd) => {
          cmd.words.set(
            [
              q.offset,
              k.offset,
              v.offset,
              mask?.offset ?? 0,
              bias?.offset ?? 0,
              queries,
              keys,
              heads,
              head_width,
              value_head,
              batches,
            ],
            3
          );
          cmd.words.set(
            [
              mask?.tensor.shape.length === 3 ? queries * keys : 0,
              mask?.tensor.batch_size > 1 ? mask.tensor.size : 0,
              bias?.tensor.shape.length === 3 ? queries * keys : 0,
              bias?.tensor.batch_size > 1 ? bias.tensor.size : 0,
            ],
            14
          );
          cmd.words[22] = weights;
          cmd.words[28] = Number(Boolean(mask)) | (Number(Boolean(bias)) << 1);
          return cmd.words;
        };
        initialize(this.dispatch(43, rows, 0, rowwise));
        if (!backward) {
          initialize(this.dispatch(44, n, dst));
          break;
        }
        const grad_k = input(7, "write");
        const grad_v = input(8, "write");
        const grad_bias = p(9) < 0 ? null : input(9, "write");
        const score_grad = this.allocate(rows * keys);
        const g_words = initialize(this.dispatch(45, rows, 0, rowwise));
        g_words[18] = grad.offset;
        g_words[23] = score_grad;
        const counts = [
          n,
          grad_k.tensor.batched_length,
          grad_v.tensor.batched_length,
          grad_bias?.tensor.batched_length ?? 0,
        ];
        const words = initialize(
          this.dispatch(
            46,
            counts.reduce((a, b) => a + b),
            dst
          )
        );
        words.set([grad.offset, grad_k.offset, grad_v.offset, grad_bias?.offset ?? 0], 18);
        words[23] = score_grad;
        words.set(counts, 24);
        break;
      }
      case Op.SOFTMAX:
      case Op.SOFTMAX_BACKWARD: {
        const a = input(0);
        same_elements(a);
        const width = a.tensor.shape.at(-1);
        const cmd = command(n / width, rowwise);
        cmd.words[3] = a.offset;
        if (type === Op.SOFTMAX_BACKWARD) {
          const b = input(1);
          matched(a, b);
          cmd.words[4] = b.offset;
        }
        cmd.words[8] = width;
        break;
      }
      case Op.DOT: {
        const a = input(0),
          b = input(1);
        require_shape(
          a.tensor.length === b.tensor.length &&
            (b.tensor.batch_size === 1 || a.tensor.batch_size === b.tensor.batch_size) &&
            n === a.tensor.batch_size,
          "Incompatible dot shapes"
        );
        const cmd = command(a.tensor.batch_size, rowwise);
        cmd.words.set([a.offset, b.offset], 3);
        cmd.words.set([a.tensor.length, b.tensor.batch_size], 8);
        break;
      }
      case Op.MSE_LOSS:
      case Op.CROSS_ENTROPY_LOSS:
      case Op.BINARY_CROSS_ENTROPY_LOSS: {
        const a = input(0),
          b = input(1);
        matched(a, b);
        const length = a.tensor.batched_length;
        const factor = type === Op.CROSS_ENTROPY_LOSS ? b.tensor.shape.at(-1) / length : 1 / length;
        this.reduction(type, length, dst, a.offset, b.offset, factor);
        if (p(2)) this.logs.push({ output, name: p(3), type: op_type_names.get(type) });
        break;
      }
      case Op.LOGITS_LOSS: {
        const a = input(0),
          b = input(1),
          grad = input(2, "write");
        matched(a, b);
        matched(a, grad);
        const width = p(3) ? 1 : a.tensor.shape.at(-1);
        const rows = a.tensor.batched_length / width;
        const scratch = this.allocate(rows);
        const cmd = command(rows, rowwise, scratch);
        cmd.words.set([a.offset, b.offset, grad.offset], 3);
        cmd.words.set([width, Number(Boolean(p(3)))], 8);
        this.reduction(40, rows, dst, scratch, 0, 1 / rows);
        if (p(4)) this.logs.push({ output, name: p(5), type: "LOGITS_LOSS" });
        break;
      }
      case Op.CLIP_L2_NORM: {
        const scratch = this.allocate(1);
        this.reduction(type, n, scratch, dst, 0, p(0), true);
        this.dispatch(41, n, dst).words[3] = scratch;
        break;
      }
      case Op.BATCH_REDUCE_MEAN: {
        const a = input(0);
        require_shape(a.tensor.length === n, "Invalid batch mean shape");
        const cmd = command();
        cmd.words[3] = a.offset;
        cmd.words[8] = a.tensor.batch_size;
        break;
      }
      case Op.ADAM_MOMENT_UPDATE: {
        const m = input(0, "mutate"),
          v = input(1, "mutate"),
          grad = input(2);
        same_elements(m);
        same_elements(v);
        same_elements(grad);
        const cmd = command();
        cmd.words.set([m.offset, v.offset, grad.offset], 3);
        cmd.floats.set(
          [p(3), p(4), 1 - Math.pow(p(3), p(5)), 1 - Math.pow(p(4), p(5)), p(6), p(7)],
          12
        );
        break;
      }
      case Op.WRITE_TENSOR: {
        require_shape(
          Number.isInteger(p(0)) && p(0) >= 0 && p(0) < n,
          "Invalid tensor write index"
        );
        const cmd = command(1);
        cmd.words[8] = p(0);
        cmd.floats[12] = p(1);
        break;
      }
      case Op.READ_TENSOR: {
        const a = input(0);
        require_shape(
          Number.isInteger(p(1)) && p(1) >= 0 && p(1) < a.tensor.batched_length,
          "Invalid tensor read index"
        );
        const cmd = command(1);
        cmd.words[3] = a.offset;
        cmd.words[8] = p(1);
        break;
      }
      default:
        throw new Error("Unsupported WebGPU ML operation: " + (op_type_names.get(type) ?? type));
    }
  }
}
