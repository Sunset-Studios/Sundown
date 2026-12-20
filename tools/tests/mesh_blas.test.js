import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import { patch_sbvh_child_indices } from "../../engine/src/acceleration/sbvh_builder.js";

// Exercise the allocator and upload path without loading the browser renderer.
function create_blas() {
  const source = readFileSync(
    new URL("../../engine/src/acceleration/mesh_blas.js", import.meta.url),
    "utf8"
  );
  return runInNewContext(
    source.replace(/^import .*;$/gm, "").replace("export class", "class") + "\nMeshBLAS",
    {
      patch_sbvh_child_indices,
      GPUBufferUsage: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 },
      MeshData: {},
      Buffer: {
        create() {
          return {
            writes: [],
            write(data, offset) {
              this.writes.push({ data, offset });
            },
            write_raw() {},
          };
        },
      },
    }
  );
}

function mesh(id, marker = id) {
  const node_data = new Float32Array(8);
  node_data[0] = marker;
  node_data[7] = -1;
  return {
    mesh_data_index: id,
    index_count: 3,
    cooked_sbvh: { primitive_count: 1, reference_count: 1, node_count: 1, node_data },
  };
}

test("first ray consumer uploads all live meshes once, even across buffer growth", () => {
  const blas = create_blas();
  blas.build_from_mesh(mesh(0));
  const initial = blas.to_gpu_data().bvh2_nodes_buffer;
  for (let id = 1; id <= 600; id++) blas.build_from_mesh(mesh(id));
  const nodes = blas.to_gpu_data().bvh2_nodes_buffer;
  assert.notEqual(nodes, initial);
  assert.equal(initial.writes.length, 1);
  assert.equal(nodes.writes.length, 601);
  assert.equal(new Set(nodes.writes.map((write) => write.offset)).size, 601);
  for (const { data, offset } of nodes.writes) {
    assert.equal(offset, blas.get_mesh_meta(data[0]).bvh2_base_node_index * 32);
  }
  blas.to_gpu_data();
  assert.equal(nodes.writes.length, 601);
});

test("updates coalesce and released pages never receive stale uploads", () => {
  const blas = create_blas();
  blas.build_from_mesh(mesh(1));
  blas.build_from_mesh(mesh(2));
  blas.build_from_mesh(mesh(2, 42));
  blas.release(1);
  blas.build_from_mesh(mesh(3));
  const { writes } = blas.to_gpu_data().bvh2_nodes_buffer;
  assert.equal(writes.length, 2);
  assert.equal(writes.find((write) => write.offset === 0).data[0], 3);
  assert.equal(writes.find((write) => write.offset !== 0).data[0], 42);
});
