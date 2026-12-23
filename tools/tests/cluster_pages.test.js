import test from "node:test";
import assert from "node:assert/strict";
import { pack_cluster_pages } from "../cluster_lod.js";
import { ClusterPages } from "../../engine/src/renderer/cluster_pages.js";

test("page boundaries preserve transition groups, alignment and local offsets", () => {
  const archive = { chunks: [], size: 0 };
  const parents = Array.from({ length: 129 }, (_, i) => ({
    global_vertices: [i, 2, 3],
    local_indices: [0, 1, 2],
  }));
  const groups = [
    { local_meshlet_offset: 0, meshlet_count: 127 },
    { local_meshlet_offset: 127, meshlet_count: 2 },
  ];
  const pages = pack_cluster_pages(parents, groups, archive);
  assert.deepEqual(pages, [
    { offset: 0, count: 127 },
    { offset: 1908, count: 2 },
  ]);
  assert.equal(parents[127].vertex_offset, 0);
  assert.equal(parents[128].triangle_offset, 3);
  assert.equal(archive.chunks[1].readUInt32LE(12), 128);
  assert.deepEqual([...archive.chunks[1].subarray(24)], [0, 1, 2, 0, 1, 2, 0, 0]);
});

// Two transitions on separate pages feed one regrouped transition. Include nonzero
// mesh, vertex and group bases to exercise the GPU record links used by publish().
function fixture(max_blocks = 2) {
  const words = new Uint32Array(10 * 20);
  const writes = [];
  const buffer = {
    write_raw(_data, offset, size) {
      writes.push([offset, size]);
    },
  };
  const data = {
    meshlet_data: words,
    meshlet_buffer: buffer,
    meshlet_vertex_buffer: buffer,
    meshlet_triangle_buffer: buffer,
    meshlet_vertex_buffer_head: 11,
    meshlet_triangle_buffer_head: 21,
    _resize_meshlet_vertex_data(n) {
      this.meshlet_vertex_data = new Uint32Array(n);
    },
    _resize_meshlet_triangle_data(n) {
      this.meshlet_triangle_data = new Uint32Array(n);
    },
  };
  const reads = [];
  const archive = { chunks: [], size: 0 };
  const meshlets = [],
    transitions = [],
    pages = [];
  for (let i = 0; i < 3; i++) {
    const [entry] = pack_cluster_pages(
      [{ global_vertices: [i, 1, 2], local_indices: [2, 0, 1] }],
      [{ local_meshlet_offset: 0, meshlet_count: 1 }],
      archive
    );
    pages.push(entry);
    meshlets.push({ vertex_count: 3, triangle_count: 1, vertex_offset: 0, triangle_offset: 0 });
    transitions.push({ meshlet_offset: i, meshlet_count: 1 });
    const base = (i + 2) * 20;
    words[base + 1] = 3;
    words[base + 3] = 1;
    words[base + 11] = i < 2 ? 10 : 0;
  }
  const bytes = Buffer.concat(archive.chunks);
  const cache = new ClusterPages(data, max_blocks, async (path, start, end) => {
    reads.push([path, start, end]);
    return bytes.subarray(start, end + 1);
  });
  const range = { meshletGroupCount: 3, meshletCount: 3, pages };
  cache.register(
    {
      meshlets,
      transitions,
      cluster_runs: [
        { range, path: "model", group_base: 0, parent_base: 0, vertex_base: 5, vertex_count: 3 },
      ],
    },
    2,
    7,
    100
  );
  const mask = () => [7, 8, 9].map((i) => words[i * 20] >>> 31);
  return { cache, words, reads, mask, data, writes, bytes };
}

test("only requested ranges are read, deduplicated and published after all inputs arrive", async () => {
  const { cache, reads, mask, data, writes } = fixture();
  assert.deepEqual(mask(), [1, 1, 1]);
  assert.equal(reads.length, 0);
  cache.feedback([0, 0, 0, 5]);
  cache.feedback([0, 0, 0, 5]);
  await Promise.resolve();
  assert.deepEqual(reads, [
    ["model", 0, 15],
    ["model", 32, 47],
  ]);
  assert.equal(writes.length, 0);
  cache.update(1);
  assert.deepEqual(mask(), [0, 1, 1]);
  assert.deepEqual([...data.meshlet_vertex_data.slice(11, 14)], [105, 106, 107]);
  assert.deepEqual([...data.meshlet_triangle_data.slice(21, 24)], [2, 0, 1]);
  assert.deepEqual(writes.at(-1), [7 * 80, 60]);
  cache.feedback([0, 0, 0, 7]);
  await Promise.resolve();
  cache.update(2);
  assert.deepEqual(mask(), [0, 0, 0]);
  assert.equal(reads.length, 3);
});

test("pressure protects active pages and reuses cold storage without stale dependencies", async () => {
  const { cache, mask, data, reads } = fixture(1);
  cache.feedback([0, 0, 0, 3]);
  await Promise.resolve();
  cache.update(1);
  const head = data.meshlet_vertex_buffer_head;
  cache.blocks[0].vertices = 8192;
  cache.feedback([0, 0, 0, 4]);
  assert.equal(reads.length, 2);
  cache.update(40);
  cache.feedback([0, 0, 0, 4]);
  await Promise.resolve();
  cache.update(41);
  assert.equal(cache.resident, 1);
  assert.equal(data.meshlet_vertex_buffer_head, head);
  assert.deepEqual(mask(), [1, 1, 1]);
});

test("invalid triangle indices never reach GPU and failures back off", async (t) => {
  const { cache, bytes, mask, reads, writes } = fixture();
  const errors = t.mock.method(console, "error", () => {});
  bytes[12] = 3;
  cache.feedback([0, 0, 0, 1]);
  await Promise.resolve();
  cache.update(2);
  cache.feedback([0, 0, 0, 1]);
  assert.equal(errors.mock.calls.length, 1);
  assert.equal(cache.pending, 0);
  assert.equal(reads.length, 1);
  assert.equal(writes.length, 0);
  assert.deepEqual(mask(), [1, 1, 1]);
});
