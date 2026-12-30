import { Tensor } from "../math/tensor.js";

/** One stable storage address per live tensor generation; temporaries and dead slots are recycled. */
export class GPUArena {
  constructor(limits) {
    this.limit = Math.floor(Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) / 4);
    this.end = 0;
    this.slots = new Map();
    this.free = [];
    this.scratch = [];
  }

  begin() {
    for (const span of this.scratch) this.release(span.offset, span.length);
    this.scratch.length = 0;
    for (const [id, slot] of this.slots) {
      const tensor = Tensor.pool[id];
      if (!Tensor.allocated_flags[id] || tensor.generation !== slot.generation) {
        this.release(slot.offset, slot.length);
        this.slots.delete(id);
      }
    }
  }

  allocate(length) {
    if (!Number.isSafeInteger(length) || length <= 0)
      throw new RangeError("Invalid GPU tensor size");
    let best = -1;
    for (let i = 0; i < this.free.length; i++) {
      const span = this.free[i];
      if (span.length >= length && (best === -1 || span.length < this.free[best].length)) best = i;
    }
    if (best !== -1) {
      const span = this.free[best];
      const offset = span.offset;
      span.offset += length;
      span.length -= length;
      if (!span.length) this.free.splice(best, 1);
      return offset;
    }
    if (this.end + length > this.limit)
      throw new RangeError("ML GPU arena exceeds device storage limits");
    const offset = this.end;
    this.end += length;
    return offset;
  }

  release(offset, length) {
    let i = 0;
    while (i < this.free.length && this.free[i].offset < offset) i++;
    const previous = this.free[i - 1];
    if (previous && previous.offset + previous.length === offset) {
      offset = previous.offset;
      length += previous.length;
      this.free.splice(--i, 1);
    }
    const next = this.free[i];
    if (next && offset + length === next.offset) {
      length += next.length;
      this.free.splice(i, 1);
    }
    if (offset + length === this.end) this.end = offset;
    else this.free.splice(i, 0, { offset, length });
  }

  tensor(tensor) {
    let slot = this.slots.get(tensor.id);
    if (slot && slot.generation !== tensor.generation) {
      this.release(slot.offset, slot.length);
      this.slots.delete(tensor.id);
      slot = null;
    }
    if (!slot) {
      slot = {
        offset: this.allocate(tensor.batched_length),
        length: tensor.batched_length,
        generation: tensor.generation,
        initialized: false,
      };
      this.slots.set(tensor.id, slot);
    }
    return slot;
  }

  temporary(length) {
    const offset = this.allocate(length);
    this.scratch.push({ offset, length });
    return offset;
  }
}
