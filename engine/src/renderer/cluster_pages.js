import { read_file_range_async } from "../streaming/streaming_io.js";

const stride = 20;
const unavailable = 0x80000000;
export const max_page_meshlets = 128;
const block_vertices = max_page_meshlets * 64;
export const block_indices = block_vertices * 3;
const max_reads = 8;

// Parent IDs and bounds never move. Only index payloads occupy the bounded cache.
// A block fits one maximum-sized page or multiple small primitive tails.
export class ClusterPages {
  pages = [];
  blocks = [];
  ready = [];
  dirty = new Set();
  frame = 0;
  last_change = 0;
  pending = 0;
  resident = 0;

  constructor(data, max_blocks = 128, read = read_file_range_async) {
    this.data = data;
    this.max_blocks = max_blocks;
    this.read = read;
  }

  // Sample rapidly while populating the cache, then reduce steady-state readbacks.
  get sample_due() {
    return (
      this.resident < this.pages.length &&
      this.frame % (this.frame - this.last_change < 32 ? 4 : 16) === 0
    );
  }

  get feedback_size() {
    return Math.ceil(this.pages.length / 32) * 16;
  }

  register(upload, mesh_base, transition_base, vertex_base) {
    this.last_change = this.frame;
    const words = new Uint32Array(this.data.meshlet_data.buffer);
    for (const run of upload.cluster_runs) {
      const range = run.range;
      const dag = { first: transition_base + run.group_base, count: range.meshletGroupCount };
      let first = 0;
      let group = 0;
      if (!run.path || !Array.isArray(range.pages))
        throw new Error("Missing cluster page directory");
      for (const entry of range.pages) {
        const end = first + entry.count;
        if (
          !Number.isSafeInteger(entry.offset) ||
          entry.offset < 0 ||
          entry.offset % 4 ||
          !Number.isInteger(entry.count) ||
          entry.count <= 0 ||
          entry.count > max_page_meshlets ||
          end > range.meshletCount
        )
          throw new Error(`Invalid cluster page in ${run.path}`);
        const page = {
          dag,
          path: run.path,
          offset: entry.offset,
          first: mesh_base + run.parent_base + first,
          count: entry.count,
          vertex_base: vertex_base + run.vertex_base,
          vertex_count: run.vertex_count,
          vertices: 0,
          indices: 0,
          block: null,
          loading: false,
          payload: null,
          retry: 0,
        };
        let next_group = first;
        for (let i = first; i < end; i++) {
          const record = upload.meshlets[run.parent_base + i];
          if (
            record.vertex_offset !== page.vertices ||
            record.triangle_offset !== page.indices ||
            !record.vertex_count ||
            record.vertex_count > 64 ||
            !record.triangle_count ||
            record.triangle_count > 124
          )
            throw new Error(`Invalid parent layout in ${run.path}`);
          page.vertices += record.vertex_count;
          page.indices += record.triangle_count * 3;
          if (i !== next_group) continue;
          const node = upload.transitions[run.group_base + group];
          if (
            group >= dag.count ||
            node.meshlet_offset !== run.parent_base + i ||
            !node.meshlet_count
          )
            throw new Error(`Invalid transition in ${run.path}`);
          const base = (dag.first + group) * stride;
          words[base] = unavailable | (this.pages.length + 1);
          words[base + 1] = node.meshlet_count;
          words[base + 2] = mesh_base + node.meshlet_offset;
          next_group += node.meshlet_count;
          group++;
        }
        if (page.indices > block_indices || next_group !== end)
          throw new Error(`Invalid transition page in ${run.path}`);
        this.pages.push(page);
        first = end;
      }
      if (first !== range.meshletCount || group !== dag.count)
        throw new Error(`Incomplete cluster pages in ${run.path}`);
    }
  }

  // Each view writes one bit per page into the spare lane of a list suffix.
  feedback(words) {
    for (let i = 3; i < words.length; i += 4) {
      let bits = words[i];
      while (bits) {
        const id = (i >> 2) * 32 + 31 - Math.clz32(bits & -bits);
        bits &= bits - 1;
        const page = this.pages[id];
        if (page.block) page.block.used = this.frame;
        else if (!page.loading && this.pending < max_reads && this.frame >= page.retry) {
          if (this.blocks.length === this.max_blocks && !this.find_block(page))
            page.retry = this.frame + 32;
          else void this.load(page);
        }
      }
    }
  }

  async load(page) {
    page.loading = true;
    this.pending++;
    try {
      const size = page.vertices * 4 + Math.ceil(page.indices / 4) * 4;
      const payload = await this.read(page.path, page.offset, page.offset + size - 1);
      if (payload?.length !== size) throw new Error("Missing or truncated cluster payload");
      const vertices = new Uint32Array(payload.buffer, payload.byteOffset, page.vertices);
      for (let i = 0; i < vertices.length; i++)
        if (vertices[i] >= page.vertex_count) throw new Error("Parent vertex out of bounds");
      const words = new Uint32Array(this.data.meshlet_data.buffer);
      let cursor = page.vertices * 4;
      for (let i = 0; i < page.count; i++) {
        const base = (page.first + i) * stride;
        const count = words[base + 1] & 65535;
        const end = cursor + words[base + 3] * 3;
        while (cursor < end)
          if (payload[cursor++] >= count) throw new Error("Parent triangle out of bounds");
      }
      page.payload = payload;
      this.ready.push(page);
    } catch (error) {
      page.retry = this.frame + 300;
      page.loading = false;
      this.pending--;
      console.error(`Cluster page ${page.path} at ${page.offset} failed`, error);
    }
  }

  find_block(page) {
    let oldest = null;
    for (const block of this.blocks) {
      if (
        block.vertices + page.vertices <= block_vertices &&
        block.indices + page.indices <= block_indices
      )
        return block;
      if (!oldest || block.used < oldest.used) oldest = block;
    }
    return this.blocks.length === this.max_blocks && oldest && oldest.used + 32 < this.frame
      ? oldest
      : null;
  }

  allocate(page) {
    const available = this.find_block(page);
    if (!available && this.blocks.length < this.max_blocks) {
      const data = this.data;
      const block = {
        vertex: data.meshlet_vertex_buffer_head,
        index: data.meshlet_triangle_buffer_head,
        vertices: 0,
        indices: 0,
        pages: [],
        used: this.frame,
      };
      data._resize_meshlet_vertex_data(block.vertex + block_vertices);
      data._resize_meshlet_triangle_data(block.index + block_indices);
      data.meshlet_vertex_buffer_head += block_vertices;
      data.meshlet_triangle_buffer_head += block_indices;
      this.blocks.push(block);
      return block;
    }
    if (
      !available ||
      (available.vertices + page.vertices <= block_vertices &&
        available.indices + page.indices <= block_indices)
    )
      return available;
    for (const evicted of available.pages) {
      evicted.block = null;
      this.dirty.add(evicted.dag);
      this.resident--;
    }
    available.pages.length = available.vertices = available.indices = 0;
    return available;
  }

  install(page, block) {
    const data = this.data;
    const vertex = block.vertex + block.vertices;
    const index = block.index + block.indices;
    const vertices = new Uint32Array(page.payload.buffer, page.payload.byteOffset, page.vertices);
    for (let i = 0; i < page.vertices; i++)
      data.meshlet_vertex_data[vertex + i] = vertices[i] + page.vertex_base;
    data.meshlet_triangle_data.set(
      page.payload.subarray(page.vertices * 4, page.vertices * 4 + page.indices),
      index
    );
    data.meshlet_vertex_buffer.write_raw(
      data.meshlet_vertex_data,
      vertex * 4,
      page.vertices,
      vertex
    );
    data.meshlet_triangle_buffer.write_raw(
      data.meshlet_triangle_data,
      index * 4,
      page.indices,
      index
    );
    const words = new Uint32Array(data.meshlet_data.buffer);
    for (let i = 0; i < page.count; i++) {
      const base = (page.first + i) * stride;
      words[base] = block.vertex + block.vertices;
      words[base + 2] = block.index + block.indices;
      block.vertices += words[base + 1] & 65535;
      block.indices += words[base + 3] * 3;
    }
    data.meshlet_buffer.write_raw(
      words,
      page.first * stride * 4,
      page.count * stride,
      page.first * stride
    );
    block.used = this.frame;
    block.pages.push(page);
    page.block = block;
    this.last_change = this.frame;
    this.resident++;
    this.dirty.add(page.dag);
  }

  // Regrouping can merge outputs from several pages. Propagate missing inputs in
  // topological order so all siblings (including retired lanes) stop at the same cut.
  publish(dag) {
    const words = new Uint32Array(this.data.meshlet_data.buffer);
    const start = dag.first * stride;
    const end = start + dag.count * stride;
    for (let base = start; base < end; base += stride) words[base] &= ~unavailable;
    for (let base = start; base < end; base += stride) {
      if (!(words[base] & unavailable) && this.pages[words[base] - 1].block) continue;
      words[base] |= unavailable;
      for (let i = 0; i < words[base + 1]; i++) {
        const next = words[(words[base + 2] + i) * stride + 11];
        if (next) words[(next - 1) * stride] |= unavailable;
      }
    }
    this.data.meshlet_buffer.write_raw(words, start * 4, end - start, start);
  }

  // Commit between frames, before the graph captures any potentially resized buffers.
  update(frame) {
    this.frame = frame;
    if (!this.ready.length) return;
    for (const page of this.ready) {
      const block = this.allocate(page);
      if (block) this.install(page, block);
      else page.retry = frame + 32;
      page.loading = false;
      page.payload = null;
      this.pending--;
    }
    this.ready.length = 0;
    for (const dag of this.dirty) this.publish(dag);
    this.dirty.clear();
  }
}

// Each view owns one staging buffer. Mapping is deferred until after graph submission;
// a busy buffer skips the sample instead of delaying rendering.
export class ClusterFeedback {
  buffer = null;
  busy = false;
  size = 0;

  constructor(cache) {
    this.cache = cache;
    this.consume = this.consume.bind(this);
  }

  capture(device, encoder, source, offset, size) {
    if (!this.buffer || this.buffer.size < size) {
      this.buffer?.destroy();
      this.buffer = device.createBuffer({
        label: "Cluster page feedback",
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
    this.busy = true;
    this.size = size;
    encoder.copyBufferToBuffer(source, offset, this.buffer, 0, size);
    queueMicrotask(this.consume);
  }

  async consume() {
    try {
      await this.buffer.mapAsync(GPUMapMode.READ, 0, this.size);
      this.cache.feedback(new Uint32Array(this.buffer.getMappedRange(0, this.size)));
    } finally {
      this.buffer.unmap();
      this.busy = false;
    }
  }
}
