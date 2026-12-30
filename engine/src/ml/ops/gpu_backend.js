import { GPUTape, GPU_TAPE_PARAM_WORDS } from "./gpu_tape.js";
import { GPUArena } from "./gpu_arena.js";
import { Tensor } from "../math/tensor.js";
import { Name } from "../names.js";
import { logger } from "../logger.js";

const entry_points = ["elementwise", "matmul_tiled", "rowwise", "reduce"];
const next_capacity = (size) => Math.max(256, 2 ** Math.ceil(Math.log2(Math.max(1, size))));
const live = (tensor, generation) =>
  Tensor.allocated_flags[tensor.id] && tensor.generation === generation;
const list = (tensors) => (Array.isArray(tensors) ? tensors : [tensors]);

/** Generation-keyed resident f32 tape executor. Only inputs that need initialization
 * and explicitly requested CPU observations cross the GPU/host boundary. */
export class MLOpsGPU {
  constructor(device, layout, pipelines, seed, readback_all) {
    this.device = device;
    this.layout = layout;
    this.pipelines = pipelines;
    this.seed = seed >>> 0;
    this.resident = true;
    this.readback_all = readback_all;
    this.param_stride =
      Math.ceil((GPU_TAPE_PARAM_WORDS * 4) / device.limits.minUniformBufferOffsetAlignment) *
      device.limits.minUniformBufferOffsetAlignment;
    this.pending = null;
    this.tape = null;
    this.arena = null;
    this.readback = null;
    this.params = null;
    this.dimensions = null;
    this.status = null;
    this.binding = null;
    this.retired_buffers = [];
    this.host_params = new Uint32Array(0);
    this.host_dimensions = new Uint32Array(0);
    this.dynamic_offset = new Uint32Array(1);
    this.storage = new GPUArena(device.limits);
    this.compiler = new GPUTape(device.limits, () => this.next_seed(), this.storage);
    this.requests = new Map();
    this.readback_entries = [];
    this.stats = {
      dispatches: 0,
      upload_bytes: 0,
      tensor_upload_bytes: 0,
      readback_bytes: 0,
      arena_bytes: 0,
    };
    this.disposed = false;
    this.failed = null;
  }

  /** Reuse the renderer device and cooked shader cache without coupling ML to frame graph scheduling. */
  static async from_renderer(options = {}) {
    const { Renderer } = await import("../../renderer/renderer.js");
    const { Shader } = await import("../../renderer/shader.js");
    const { ResourceCache } = await import("../../renderer/resource_cache.js");
    const { CacheTypes } = await import("../../renderer/renderer_types.js");
    const id = Shader.create("ml/tape.wgsl");
    const shader = ResourceCache.get().fetch(CacheTypes.SHADER, id);
    return MLOpsGPU.create(Renderer.get().device, shader.module, options);
  }

  static async create(device, shader_module, { seed = 0x12345678, readback_all = false } = {}) {
    const info = await shader_module.getCompilationInfo();
    const errors = info.messages.filter((message) => message.type === "error");
    if (errors.length)
      throw new Error(
        "ML shader compilation: " + errors.map((message) => message.message).join("\n")
      );
    const layout = device.createBindGroupLayout({
      label: "ML tape bindings",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          buffer: {
            type: "uniform",
            hasDynamicOffset: true,
            minBindingSize: GPU_TAPE_PARAM_WORDS * 4,
          },
        },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });
    const pipeline_layout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipelines = new Map();
    await Promise.all(
      entry_points.map(async (name) => {
        const pipeline = await device.createComputePipelineAsync({
          label: "ML " + name,
          layout: pipeline_layout,
          compute: { module: shader_module, entryPoint: name },
        });
        pipelines.set(name, pipeline);
      })
    );
    return new MLOpsGPU(device, layout, pipelines, seed, readback_all);
  }

  next_seed() {
    this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0;
    return this.seed;
  }

  assert_available() {
    if (this.disposed) throw new Error("GPU ML backend is disposed");
    if (this.failed) throw new Error("GPU ML backend failed: " + this.failed.message);
  }

  compile(store) {
    this.assert_available();
    if (this.pending)
      throw new Error("Await the previous GPU ML submission before recording another tape");
    this.tape = null;
    this.tape = this.compiler.record(store);
  }

  /** Schedule CPU observation in the same submission as the tape. */
  request_readback(tensors) {
    this.assert_available();
    if (this.pending)
      throw new Error("Cannot change readback targets while a GPU tape is in flight");
    for (const tensor of list(tensors)) {
      if (!tensor || !live(tensor, tensor.generation))
        throw new Error("Invalid GPU readback tensor");
      this.requests.set(tensor.id, tensor.generation);
    }
  }

  ensure_buffer(name, size, usage, limit = this.device.limits.maxBufferSize) {
    if (this[name] && this[name].size >= size) return false;
    const capacity = Math.min(limit, next_capacity(size));
    if (capacity < size) throw new RangeError("ML buffer exceeds device limit: " + name);
    this[name]?.destroy();
    this[name] = this.device.createBuffer({ label: "ML " + name, size: capacity, usage });
    return true;
  }

  grow_arena(size) {
    if (this.arena && this.arena.size >= size) return;
    const old = this.arena;
    const capacity = Math.min(this.storage.limit * 4, next_capacity(size));
    if (capacity < size) throw new RangeError("ML GPU arena exceeds device storage limit");
    this.arena = this.device.createBuffer({
      label: "ML resident arena",
      size: capacity,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.binding = null;
    if (old) {
      const encoder = this.device.createCommandEncoder({ label: "ML arena growth" });
      encoder.copyBufferToBuffer(old, 0, this.arena, 0, old.size);
      this.device.queue.submit([encoder.finish()]);
      this.retired_buffers.push(old);
    }
  }

  reserve(tape, readback_bytes) {
    this.grow_arena(tape.length * 4);
    const storage_limit = this.storage.limit * 4;
    let changed = this.ensure_buffer(
      "params",
      this.param_stride * tape.dispatches.length,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    changed =
      this.ensure_buffer(
        "dimensions",
        Math.max(4, tape.dimensions.length * 4),
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        storage_limit
      ) || changed;
    changed =
      this.ensure_buffer(
        "status",
        4,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      ) || changed;
    this.ensure_buffer(
      "readback",
      readback_bytes,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    );
    if (changed || !this.binding) {
      this.binding = this.device.createBindGroup({
        label: "ML tape bind group",
        layout: this.layout,
        entries: [
          { binding: 0, resource: { buffer: this.arena } },
          { binding: 1, resource: { buffer: this.params, size: GPU_TAPE_PARAM_WORDS * 4 } },
          { binding: 2, resource: { buffer: this.dimensions } },
          { binding: 3, resource: { buffer: this.status, size: 4 } },
        ],
      });
    }
    const words = (this.param_stride / 4) * tape.dispatches.length;
    if (this.host_params.length < words) this.host_params = new Uint32Array(this.params.size / 4);
    if (this.host_dimensions.length < tape.dimensions.length)
      this.host_dimensions = new Uint32Array(this.dimensions.size / 4);
  }

  /** Preserve stable GPU state; a fresh CPU source or an explicit mutable host view needs upload. */
  initialize_slot(encoder, tensor, slot) {
    if (tensor.gpu_owner === this && slot.initialized && !tensor.host_dirty) return 0;
    if (!tensor.host_valid)
      throw new Error("GPU tensor belongs to another backend or has no initialized storage");
    if (tensor._data) {
      if (!(tensor._data instanceof Float32Array) || tensor._data.length !== slot.length)
        throw new Error("Invalid GPU tensor host mirror");
      this.device.queue.writeBuffer(this.arena, slot.offset * 4, tensor._data);
      return slot.length * 4;
    }
    encoder.clearBuffer(this.arena, slot.offset * 4, slot.length * 4);
    return 0;
  }

  add_readback(tensor, slot) {
    let entry = this.readback_entries.find(
      (e) => e.tensor === tensor && e.generation === tensor.generation
    );
    if (!entry)
      this.readback_entries.push({ tensor, slot, generation: tensor.generation, index: 0 });
  }

  select_readbacks(tape) {
    this.readback_entries.length = 0;
    for (const entry of tape.tensors.values()) {
      if (
        (entry.written && this.readback_all) ||
        (this.requests.get(entry.tensor.id) === entry.generation &&
          (entry.written || !entry.tensor.host_valid))
      )
        this.add_readback(entry.tensor, entry.slot);
    }
    for (const { output } of tape.logs) this.add_readback(output.tensor, output.slot);
    for (const [id, generation] of this.requests) {
      const tensor = Tensor.pool[id];
      if (live(tensor, generation) && !tensor.host_valid && !tape.tensors.has(id)) {
        const slot = this.storage.slots.get(id);
        if (!slot || slot.generation !== generation || tensor.gpu_owner !== this)
          throw new Error("Cannot read back a foreign GPU tensor");
        this.add_readback(tensor, slot);
      }
    }
    this.requests.clear();
    return this.layout_readbacks(1);
  }

  layout_readbacks(first_word) {
    this.readback_entries.sort((a, b) => a.slot.offset - b.slot.offset);
    let end = first_word;
    for (const entry of this.readback_entries) {
      entry.index = end;
      end += entry.slot.length;
    }
    return end * 4;
  }

  encode_readbacks(encoder) {
    let source = 0,
      dest = 0,
      count = 0;
    for (const entry of this.readback_entries) {
      if (count && source + count === entry.slot.offset && dest + count === entry.index)
        count += entry.slot.length;
      else {
        if (count)
          encoder.copyBufferToBuffer(this.arena, source * 4, this.readback, dest * 4, count * 4);
        source = entry.slot.offset;
        dest = entry.index;
        count = entry.slot.length;
      }
    }
    if (count)
      encoder.copyBufferToBuffer(this.arena, source * 4, this.readback, dest * 4, count * 4);
  }

  async publish_readbacks(bytes, check_finite = false, logs = null) {
    await this.readback.mapAsync(GPUMapMode.READ, 0, bytes);
    try {
      const mapped = this.readback.getMappedRange(0, bytes);
      if (check_finite && new Uint32Array(mapped, 0, 1)[0])
        throw new Error("Non-finite WebGPU ML tensor");
      const values = new Float32Array(mapped);
      if (!this.disposed) {
        for (const entry of this.readback_entries) {
          if (live(entry.tensor, entry.generation) && entry.tensor.gpu_owner === this)
            entry.tensor.publish_gpu_data(
              values.subarray(entry.index, entry.index + entry.slot.length)
            );
        }
        if (logs)
          for (const { output, name, type } of logs) {
            const entry = this.readback_entries.find(
              (e) => e.tensor === output.tensor && e.generation === output.generation
            );
            if (entry) logger.log(`${Name.string(name)} ${type}: ${values[entry.index]}`);
          }
      }
    } finally {
      this.readback.unmap();
      this.readback_entries.length = 0;
    }
  }

  encode_dispatches(encoder, tape) {
    const pass = encoder.beginComputePass({ label: "ML forward/backward/optimizer" });
    let current = null;
    for (let i = 0; i < tape.dispatches.length; i++) {
      const command = tape.dispatches[i];
      if (current !== command.entry) {
        current = command.entry;
        pass.setPipeline(this.pipelines.get(current));
      }
      this.dynamic_offset[0] = i * this.param_stride;
      pass.setBindGroup(0, this.binding, this.dynamic_offset, 0, 1);
      pass.dispatchWorkgroups(command.x, command.y);
    }
    pass.end();
  }

  track(work) {
    this.pending = work
      .catch((error) => {
        this.failed = error;
        throw error;
      })
      .finally(() => {
        for (const buffer of this.retired_buffers) buffer.destroy();
        this.retired_buffers.length = 0;
        this.pending = null;
        if (this.disposed) this.release_buffers();
      });
    return this.pending;
  }

  run() {
    this.assert_available();
    if (this.pending) throw new Error("GPU ML submission already in flight");
    const tape = this.tape;
    if (!tape) throw new Error("Compile the GPU ML tape before running");
    this.tape = null;
    if (!tape.dispatches.length) {
      const tensors = [];
      for (const [id, generation] of this.requests)
        if (live(Tensor.pool[id], generation)) tensors.push(Tensor.pool[id]);
      this.requests.clear();
      return this.download(tensors).then(() => Tensor.pool);
    }
    return this.track(this.execute(tape));
  }

  async execute(tape) {
    const bytes = this.select_readbacks(tape);
    const device = this.device;
    const stride = this.param_stride / 4;
    device.pushErrorScope("validation");
    let validation;
    let uploads = 0;
    try {
      this.reserve(tape, bytes);
      const encoder = device.createCommandEncoder({ label: "ML resident tape" });
      for (const entry of tape.tensors.values()) {
        const tensor = entry.tensor;
        if (!live(tensor, entry.generation))
          throw new Error("Tensor recycled before GPU tape submission");
        if (entry.needs_initial) uploads += this.initialize_slot(encoder, tensor, entry.slot);
      }
      for (let i = 0; i < tape.dispatches.length; i++)
        this.host_params.set(tape.dispatches[i].words, i * stride);
      device.queue.writeBuffer(
        this.params,
        0,
        this.host_params,
        0,
        stride * tape.dispatches.length
      );
      if (tape.dimensions.length) {
        this.host_dimensions.set(tape.dimensions);
        device.queue.writeBuffer(
          this.dimensions,
          0,
          this.host_dimensions,
          0,
          tape.dimensions.length
        );
      }
      encoder.clearBuffer(this.status, 0, 4);
      this.encode_dispatches(encoder, tape);
      encoder.copyBufferToBuffer(this.status, 0, this.readback, 0, 4);
      this.encode_readbacks(encoder);
      device.queue.submit([encoder.finish()]);
      for (const entry of tape.tensors.values()) {
        if (entry.written || entry.needs_initial) entry.slot.initialized = true;
        if (entry.written) {
          entry.tensor.gpu_owner = this;
          entry.tensor.host_valid = false;
          entry.tensor.host_dirty = false;
        } else if (entry.tensor.gpu_owner === this) entry.tensor.host_dirty = false;
      }
      this.stats.dispatches = tape.dispatches.length;
      this.stats.tensor_upload_bytes = uploads;
      this.stats.upload_bytes =
        uploads + stride * tape.dispatches.length * 4 + tape.dimensions.length * 4;
      this.stats.readback_bytes = bytes;
      this.stats.arena_bytes = this.arena.size;
    } finally {
      validation = device.popErrorScope();
    }
    const gpu_error = await validation;
    if (gpu_error) throw new Error("WebGPU ML validation: " + gpu_error.message);
    await this.publish_readbacks(bytes, true, tape.logs);
    return Tensor.pool;
  }

  /** Make unchanged input tensors resident (e.g. a fixed dataset) before recording tapes. */
  async upload(tensors) {
    while (this.pending) await this.pending;
    this.assert_available();
    if (this.tape) throw new Error("Upload before compiling the GPU tape");
    const inputs = list(tensors);
    this.storage.begin();
    for (const tensor of inputs) {
      if (
        !live(tensor, tensor.generation) ||
        tensor.array_type !== Float32Array ||
        !tensor.host_valid
      )
        throw new Error("Upload requires a live synchronized Float32 tensor");
      this.storage.tensor(tensor);
    }
    await this.track(this.upload_impl(inputs));
    return tensors;
  }

  async upload_impl(inputs) {
    const device = this.device;
    device.pushErrorScope("validation");
    let validation;
    try {
      this.grow_arena(this.storage.end * 4);
      const encoder = device.createCommandEncoder({ label: "ML resident input upload" });
      for (const tensor of inputs) {
        const slot = this.storage.slots.get(tensor.id);
        // An explicit upload is also the contract for edits through retained host arrays.
        tensor.host_dirty = true;
        this.initialize_slot(encoder, tensor, slot);
        slot.initialized = true;
        tensor.gpu_owner = this;
        tensor.host_dirty = false;
      }
      device.queue.submit([encoder.finish()]);
    } finally {
      validation = device.popErrorScope();
    }
    const error = await validation;
    if (error) throw new Error("WebGPU ML upload: " + error.message);
    await device.queue.onSubmittedWorkDone();
  }

  /** Synchronize retained tensors outside a training tape, e.g. checkpoints or inference outputs. */
  async download(tensors) {
    while (this.pending) await this.pending;
    this.assert_available();
    if (this.tape) throw new Error("Download before compiling a tape or after running it");
    this.readback_entries.length = 0;
    for (const tensor of list(tensors)) {
      if (!live(tensor, tensor.generation)) throw new Error("Invalid download tensor");
      if (tensor.host_valid) continue;
      const slot = this.storage.slots.get(tensor.id);
      if (tensor.gpu_owner !== this || !slot?.initialized || slot.generation !== tensor.generation)
        throw new Error("Cannot download a foreign or uninitialized GPU tensor");
      this.add_readback(tensor, slot);
    }
    if (this.readback_entries.length) await this.track(this.download_impl());
    return tensors;
  }

  async download_impl() {
    const bytes = this.layout_readbacks(0);
    this.device.pushErrorScope("validation");
    let validation;
    try {
      this.ensure_buffer("readback", bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
      const encoder = this.device.createCommandEncoder({ label: "ML selective download" });
      this.encode_readbacks(encoder);
      this.device.queue.submit([encoder.finish()]);
    } finally {
      validation = this.device.popErrorScope();
    }
    const error = await validation;
    if (error) throw new Error("WebGPU ML download: " + error.message);
    await this.publish_readbacks(bytes);
  }

  release_buffers() {
    this.arena?.destroy();
    this.readback?.destroy();
    this.params?.destroy();
    this.dimensions?.destroy();
    this.status?.destroy();
    for (const buffer of this.retired_buffers) buffer.destroy();
    this.retired_buffers.length = 0;
    this.arena =
      this.readback =
      this.params =
      this.dimensions =
      this.status =
      this.binding =
      this.tape =
        null;
    this.host_params = new Uint32Array(0);
    this.host_dimensions = new Uint32Array(0);
    this.requests.clear();
    this.readback_entries.length = 0;
    this.compiler = this.storage = null;
  }

  dispose() {
    this.disposed = true;
    if (!this.pending) this.release_buffers();
  }
}
