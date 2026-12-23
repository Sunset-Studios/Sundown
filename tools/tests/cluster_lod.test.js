import assert from "node:assert/strict";
import test from "node:test";
import { MeshoptClusterizer } from "meshoptimizer/clusterizer";
import { build_cluster_dag } from "../cluster_lod.js";
import { initialize_mesh_lod_simplifier, resolve_mesh_lod_settings } from "../mesh_lod_utils.js";
import {
  build_meshlets,
  sort_meshlets_spatially,
  compute_position_bounds,
} from "../../engine/src/renderer/meshlet_utils.js";

const settings = {
  max_vertices: 64,
  min_triangles: 24,
  max_triangles: 124,
  fill_weight: 0.5,
  cluster_group_size: 8,
};

function build_grid(size) {
  const positions = [],
    indices = [],
    uv = [],
    normals = [];
  for (let y = 0; y <= size; y++)
    for (let x = 0; x <= size; x++) {
      const i = positions.length / 3;
      positions.push(x, y, 0);
      uv.push(x / size, y / size);
      normals.push(0, 0, 1);
      if (x < size && y < size)
        indices.push(i, i + 1, i + size + 1, i + size + 1, i + 1, i + size + 2);
    }
  const points = Float32Array.from(positions);
  const leaves = sort_meshlets_spatially(
    build_meshlets(Uint32Array.from(indices), points, settings),
    compute_position_bounds(points)
  );
  const dag = build_cluster_dag(
    leaves,
    points,
    Float32Array.from(normals),
    Float32Array.from(uv),
    settings,
    resolve_mesh_lod_settings({}, {})
  );
  return { leaves, ...dag };
}

// An internal edge must have exactly two owners. The entire perimeter must retain
// the original vertex IDs, so a T-junction also fails this comparison.
function boundary(meshlets) {
  const counts = new Map();
  for (const { global_vertices, local_indices } of meshlets) {
    for (let i = 0; i < local_indices.length; i++) {
      const a = global_vertices[local_indices[i]];
      const b = global_vertices[local_indices[i % 3 === 2 ? i - 2 : i + 1]];
      const key = `${Math.min(a, b)}:${Math.max(a, b)}`;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  for (const [key, count] of counts) {
    assert.ok(count <= 2);
    if (count === 2) counts.delete(key);
  }
  return counts;
}

function select_cut({ leaves, parents, groups }, distance) {
  const selected = [];
  for (let meshlet of leaves) {
    while (meshlet?.transition) {
      const group = groups[meshlet.transition - 1];
      const depth = distance + group.bounds_min[0];
      if (group.error * 600 > depth * 0.5) break;
      meshlet = parents[meshlet.replacement - 1];
    }
    if (meshlet) selected.push(meshlet);
  }
  return selected;
}

test("mixed projected DAG cuts are unique and crack-free across regrouped clusters", async () => {
  await Promise.all([MeshoptClusterizer.ready, initialize_mesh_lod_simplifier()]);
  const dag = build_grid(96);
  const { leaves, parents, groups } = dag;
  const perimeter = boundary(leaves);
  assert.equal(perimeter.size, 96 * 4);
  assert.ok(
    groups.some(
      (group) =>
        new Set(parents.filter((p) => p.source_group === group).map((p) => p.transition)).size > 1
    )
  );
  for (const parent of parents) {
    if (!parent.transition) continue;
    const next = groups[parent.transition - 1];
    assert.ok(next.error > parent.source_group.error);
    for (let axis = 0; axis < 3; axis++) {
      assert.ok(next.bounds_min[axis] <= parent.source_group.bounds_min[axis]);
      assert.ok(next.bounds_max[axis] >= parent.source_group.bounds_max[axis]);
    }
  }
  assert.deepEqual(select_cut(dag, -100), leaves);
  let mixed = false;
  for (const distance of [0, 10, 25, 50, 100, 1000]) {
    const cut = select_cut(dag, distance);
    assert.equal(new Set(cut).size, cut.length);
    assert.deepEqual(boundary(cut), perimeter);
    mixed ||= cut.some((m) => !m.source_group) && cut.some((m) => m.source_group);
  }
  assert.ok(mixed);
  assert.ok(select_cut(dag, 1000).length < leaves.length / 2);
});
