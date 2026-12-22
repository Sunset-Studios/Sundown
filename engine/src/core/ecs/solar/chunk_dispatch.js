import { Buffer } from "../../../renderer/buffer.js";
import { Chunk } from "./chunk.js";
import { DEFAULT_CHUNK_CAPACITY } from "./types.js";

const workgroup_size = 128;

/** One sparse base row per workgroup avoids scanning the largest scene ever loaded. */
export class ChunkDispatch {
  static occupied = new ChunkDispatch("occupied_row_bases");
  static lights = new ChunkDispatch("light_row_bases");

  revision = -1;
  count = 0;
  buffer = null;
  bases = new Uint32Array(1);

  constructor(name) {
    this.name = name;
  }

  update(fragment = null) {
    if (this.revision === Chunk.occupancy_revision) return this;
    const chunks = Chunk.all_chunks;
    let count = 0;
    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      if (!chunk || chunk.is_empty() || (fragment && !chunk.fragment_views[fragment.id])) continue;
      for (let offset = 0; offset < DEFAULT_CHUNK_CAPACITY; offset += workgroup_size) {
        if (count === this.bases.length) {
          const larger = new Uint32Array(count * 2);
          larger.set(this.bases);
          this.bases = larger;
        }
        this.bases[count++] = i * DEFAULT_CHUNK_CAPACITY + offset;
      }
    }
    if (!this.buffer) {
      this.buffer = Buffer.create({
        name: this.name,
        size: this.bases.length,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
    } else {
      this.buffer.resize(this.bases.length, false);
    }
    if (count) this.buffer.write_raw(this.bases, 0, count);
    this.count = count;
    this.revision = Chunk.occupancy_revision;
    return this;
  }
}
