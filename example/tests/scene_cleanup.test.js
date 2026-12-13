import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

globalThis.__DEV__ = true;
globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4 };

/** Keep Solar, the scene graph, and the glTF hierarchy builder real without opening a GPU device. */
const stubs = new Map([
  ["renderer.js", "export class Renderer {}"],
  ["buffer.js", "export class Buffer {} export class BufferSync {}"],
  [
    "mesh.js",
    `export class Mesh {
    static from_parsed_gltf_mesh(path) { return { name: path }; }
    static finalize_prepared_gltf_mesh() {}
  }`,
  ],
  ["mesh_data.js", "export class MeshData { static get_index_by_name_hash() { return 7; } }"],
  ["render_task_queue.js", "export class RenderTaskQueue { static mark_meshes_dirty() {} }"],
  [
    "gltf_loader.js",
    `export class glTFLoader {
    static loads = [];
    load(path, callback) { glTFLoader.loads.push(callback); }
  }`,
  ],
]);
const hooks = registerHooks({
  load(url, context, next_load) {
    const source = stubs.get(url.split("/").pop());
    return source ? { source, format: "module", shortCircuit: true } : next_load(url, context);
  },
});
const { GLTFSceneLoader } = await import("../../engine/src/renderer/gltf_scene_loader.js");
const { glTFLoader } = await import("../../engine/src/utility/gltf_loader.js");
const { EntityManager } = await import("../../engine/src/core/ecs/entity.js");
const { delete_entity } = await import("../../engine/src/core/ecs/entity_utils.js");
const { StaticMeshFragment } =
  await import("../../engine/src/core/ecs/fragments/static_mesh_fragment.js");
const { VisibilityFragment } =
  await import("../../engine/src/core/ecs/fragments/visibility_fragment.js");
hooks.deregister();

test("switching scenes releases nested glTF meshes and ignores late loads on reused roots", async () => {
  const model = { scenes: [{ nodes: [{ children: [{ mesh: { meshID: 1 } }] }] }] };
  let callbacks = 0;
  const load = () =>
    GLTFSceneLoader.load_scene(
      "model",
      undefined,
      undefined,
      undefined,
      null,
      null,
      () => callbacks++
    );
  const persistent = EntityManager.create_entity([VisibilityFragment]);
  const persistent_id = persistent.id;

  for (let i = 0; i < 20; i++) {
    const old_root = load();
    const late_load = glTFLoader.loads.shift();
    delete_entity(old_root);
    EntityManager.process_pending_deletes();
    const root = load();
    assert.equal(root, old_root);
    late_load(model);
    assert.equal(EntityManager.get_entity_count(), 2);
    glTFLoader.loads.shift()(model);
    assert.equal(EntityManager.get_entity_count(), 4);
    if (i % 2 === 0) await Promise.resolve();
    delete_entity(root, i % 2 !== 0);
    EntityManager.process_pending_deletes();
    await Promise.resolve();
    assert.equal(EntityManager.get_entity_count(), 1);
    assert.equal(EntityManager.get_entity_from_id(persistent_id), persistent);
  }
  assert.equal(callbacks, 10);
  delete_entity(persistent);
  EntityManager.process_pending_deletes();
});

test("resizing and releasing multi-chunk meshes clears all rows and restores defaults", () => {
  const mesh = EntityManager.create_entity([StaticMeshFragment], 300);
  const original_id = mesh.id;
  const original_segments = mesh.segments;
  for (const { chunk, slot, count } of original_segments) {
    const fields = chunk.get_fragment_view(StaticMeshFragment);
    fields.mesh.fill(123n, slot, slot + count);
    fields.material_slots.fill(42n, slot * 16, (slot + count) * 16);
    fields.mesh_asset_id.fill(7, slot, slot + count);
  }
  EntityManager.set_entity_instance_count(mesh, 512);
  for (const { chunk, slot } of original_segments) {
    assert.equal(EntityManager.get_entity_for(chunk, slot), null);
    assert.equal(chunk.icnt_meta[slot], 0);
    assert.equal(chunk.flags_meta[slot], 0);
  }
  EntityManager.add_fragment(mesh, VisibilityFragment);
  for (const { chunk, slot } of mesh.segments) {
    assert.equal(EntityManager.get_entity_for(chunk, slot), mesh);
  }
  delete_entity(mesh);
  EntityManager.process_pending_deletes();
  assert.equal(EntityManager.sector.alloc.row_to_entity_id.size, 0);
  const replacement = EntityManager.create_entity([StaticMeshFragment], 300);
  assert.notEqual(replacement.id, original_id);
  assert.equal(EntityManager.get_entity_from_id(original_id), null);
  for (const { chunk, slot, count } of replacement.segments) {
    const fields = chunk.get_fragment_view(StaticMeshFragment);
    assert.equal(fields.mesh[slot], 0n);
    assert.equal(fields.material_slots[(slot + count) * 16 - 1], 0n);
    assert.equal(fields.mesh_asset_id[slot], 0xffffffff);
  }
  delete_entity(replacement);
  EntityManager.process_pending_deletes();
});
