import { MAX_BUFFERED_FRAMES } from "../core/minimal.js";

const capacity = 1024;
const byte_capacity = capacity * BigInt64Array.BYTES_PER_ELEMENT;

/** Keep pass labels and timestamps together even when the graph changes during readback. */
export class GPUTimeQuery {
  static query_set = null;
  static query_buffer = null;
  static slots = [];
  static current = null;
  static serial = 0;
  static latest_serial = 0;
  static latest_results = new BigInt64Array(capacity);
  static latest_names = new Array(capacity / 2);
  static latest_count = 0;
  static span_ms = 0;

  static init(device) {
    if (this.query_set) return;
    this.query_set = device.createQuerySet({ type: "timestamp", count: capacity });
    this.query_buffer = device.createBuffer({
      label: "query_buffer",
      size: byte_capacity,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.QUERY_RESOLVE,
    });
    for (let i = 0; i < MAX_BUFFERED_FRAMES; i++) {
      this.slots.push({
        buffer: device.createBuffer({
          label: `query_readback_${i}`,
          size: byte_capacity,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
        names: new Array(capacity / 2),
        count: 0,
        serial: 0,
      });
    }
    this.reset();
  }

  /** Skip profiling rather than blocking a frame when all readbacks are busy. */
  static reset() {
    this.current = null;
    for (let i = 0; i < this.slots.length; i++) {
      const slot = this.slots[i];
      if (slot.buffer.mapState !== "unmapped") continue;
      slot.count = 0;
      slot.serial = ++this.serial;
      this.current = slot;
      break;
    }
  }

  static allocate(name) {
    const slot = this.current;
    if (slot.count >= capacity / 2) throw new Error("GPU timestamp query capacity exceeded");
    slot.names[slot.count] = name;
    return slot.count++ * 2;
  }

  /** Resolve before copying, and transfer only the written pairs. */
  static resolve(encoder) {
    const slot = this.current;
    if (!slot?.count) return;
    encoder.resolveQuerySet(this.query_set, 0, slot.count * 2, this.query_buffer, 0);
    encoder.copyBufferToBuffer(this.query_buffer, 0, slot.buffer, 0, slot.count * 16);
  }

  static async read() {
    const slot = this.current;
    if (!slot?.count) return;
    const size = slot.count * 16;
    await slot.buffer.mapAsync(GPUMapMode.READ, 0, size);
    try {
      if (slot.serial <= this.latest_serial) return;
      const results = new BigInt64Array(slot.buffer.getMappedRange(0, size));
      let start = results[0];
      let end = results[1];
      for (let i = 0; i < results.length; i += 2) {
        if (results[i] === 0n || results[i + 1] < results[i]) return;
        if (results[i] < start) start = results[i];
        if (results[i + 1] > end) end = results[i + 1];
      }
      this.latest_results.set(results);
      for (let i = 0; i < slot.count; i++) this.latest_names[i] = slot.names[i];
      this.latest_count = slot.count;
      this.latest_serial = slot.serial;
      this.span_ms = Number(end - start) / 1e6;
    } finally {
      slot.buffer.unmap();
    }
  }

  static get_results() {
    return this.latest_results;
  }
}
