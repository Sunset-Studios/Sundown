import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

globalThis.__DEV__ = true;
globalThis.GPUBufferUsage = { STORAGE: 1, COPY_SRC: 2, COPY_DST: 4 };

/** Keep Solar, the scene graph, and the glTF hierarchy builder real without opening a GPU device. */
const stubs = new Map([
  [
    "renderer.js",
    `export class Renderer {
    static callbacks = new Set();
    static get() { return this; }
    static on_post_render(fn) { this.callbacks.add(fn); }
    static remove_post_render(fn) { this.callbacks.delete(fn); }
    static refresh_global_shader_bindings() {}
  }`,
  ],
  [
    "buffer.js",
    `export class Buffer {
    static create(config) {
      return {
        config: { ...config, size: config.raw_data?.byteLength ?? config.size * 4 },
        writes: [],
        resize(count) { this.config.size = Math.max(this.config.size, count * 4); },
        write_raw(data, offset) { this.writes.push({data: data.slice(), offset}); }
      };
    }
  }
  export class BufferSync { static request_readback() {} }`,
  ],
  [
    "compute_task_queue.js",
    `export class ComputeTaskQueue {
    static tasks = [];
    static new_task(name, path, inputs, outputs, count) { this.tasks.push({name, inputs, count}); }
  }`,
  ],
  ["bvh_processor.js", "export class BVHProcessor {}"],
  ["bvh_raycast.js", "export class BVHRaycast {}"],
  [
    "mesh.js",
    `export class Mesh {
    static from_parsed_gltf_mesh(path) { return { name: path }; }
    static finalize_prepared_gltf_mesh() {}
  }`,
  ],
  [
    "mesh_data.js",
    "export const vertex_stride = 32; export class MeshData { static get_index_by_name_hash() { return 7; } }",
  ],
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
const { TransformFragment } =
  await import("../../engine/src/core/ecs/fragments/transform_fragment.js");
const { TransformProcessor } =
  await import("../../engine/src/core/subsystems/transform_processor.js");
const { BVHEntityAdapter } = await import("../../engine/src/core/subsystems/bvh_entity_adapter.js");
const { EntityPreprocessor } =
  await import("../../engine/src/core/subsystems/entity_preprocessor.js");
const { ComputeTaskQueue } =
  await import("../../engine/src/renderer/task_queues/compute_task_queue.js");
const { Renderer } = await import("../../engine/src/renderer/renderer.js");
const { SceneGraph } = await import("../../engine/src/core/scene_graph.js");
const { FragmentGpuBuffer } = await import("../../engine/src/core/ecs/solar/memory.js");
const { EntityFlags } = await import("../../engine/src/core/minimal.js");
const { get_current_world_position } = await import("../../engine/src/utility/transform_utils.js");
hooks.deregister();

test("switching scenes releases nested glTF meshes and ignores late loads on reused roots", async () => {
  const model = { scenes: [{ nodes: [{ children: [{ mesh: { meshID: 1 } }] }] }] };
  let callbacks = 0;
  const load = (path) =>
    GLTFSceneLoader.load_scene(
      path,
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
    const old_root = load(`model-${i}`);
    const late_load = glTFLoader.loads.shift();
    delete_entity(old_root);
    EntityManager.process_pending_deletes();
    const root = load(`model-${i}`);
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

test("revisiting a glTF reuses local transforms but not live entities or stale callbacks", async () => {
  const path = "warm-scene";
  const load = (x, callback) =>
    GLTFSceneLoader.load_scene(path, [x, 0, 0], undefined, undefined, null, null, callback);
  const root = load(10);
  glTFLoader.loads.shift()({
    scenes: [
      {
        nodes: [
          { translation: [2, 0, 0], children: [{ mesh: { meshID: 1 }, translation: [3, 0, 0] }] },
        ],
      },
    ],
  });
  await Promise.resolve();
  const child = EntityManager.get_entity_children(root)[0];
  EntityManager.get_fragment(child, TransformFragment).position = [999, 0, 0];
  delete_entity(root);
  EntityManager.process_pending_deletes();

  const stale = load(20, () => assert.fail("stale callback"));
  delete_entity(stale);
  EntityManager.process_pending_deletes();
  let spawned;
  const replacement = load(30, (root, entities) => {
    spawned = entities;
  });
  assert.equal(spawned, undefined);
  await Promise.resolve();
  assert.equal(glTFLoader.loads.length, 0);
  assert.equal(EntityManager.get_entity_count(), 3);
  assert.equal(spawned[0], replacement);
  assert.equal(EntityManager.get_entity_parent(spawned[2]), spawned[1]);
  assert.equal(get_current_world_position(spawned[2])[0], 35);
  delete_entity(replacement);
  EntityManager.process_pending_deletes();

  for (const [index, options] of [
    [0, {}],
    [null, { blend_material_mode: "MASK" }],
  ]) {
    const variant = GLTFSceneLoader.load_scene(
      path,
      undefined,
      undefined,
      undefined,
      index,
      null,
      null,
      options
    );
    assert.equal(typeof glTFLoader.loads.shift(), "function");
    delete_entity(variant);
    EntityManager.process_pending_deletes();
  }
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

test("scene teardown releases every post-render listener", () => {
  for (let i = 0; i < 20; i++) {
    const adapter = new BVHEntityAdapter();
    const preprocessor = new EntityPreprocessor();
    adapter.init();
    preprocessor.init();
    assert.equal(Renderer.callbacks.size, 2);
    adapter.cleanup();
    preprocessor.cleanup();
    assert.equal(Renderer.callbacks.size, 0);
  }
});

test("late GPU completions cannot discard streamed transforms or restore flags on reused rows", () => {
  EntityManager.setup([TransformFragment, StaticMeshFragment, VisibilityFragment]);
  const processor = new TransformProcessor();
  const preprocessor = new EntityPreprocessor();
  processor.init();
  preprocessor.init();
  const old = GLTFSceneLoader.load_scene("old", [1, 2, 3]);
  glTFLoader.loads.shift()({ scenes: [{ nodes: [] }] });
  EntityManager.set_entity_flags(old, EntityFlags.ALIVE | EntityFlags.INTERACTIVE);
  processor.post_update(0);
  EntityManager.get_fragment(old, TransformFragment).position = [41, 42, 43];
  EntityManager.flush_gpu_buffers();
  assert.ok(EntityManager.get_entity_flags(old) & EntityFlags.TRANSFORM_DIRTY);
  processor.post_update(0);
  assert.equal(EntityManager.get_fragment(old, TransformFragment).world_position[0], 41);
  const old_chunk = old.segments[0].chunk;
  const old_slot = old.segments[0].slot;
  delete_entity(old);
  EntityManager.process_pending_deletes();
  const root = GLTFSceneLoader.load_scene("replacement", [21, 22, 23]);
  assert.equal(root.segments[0].chunk, old_chunk);
  assert.equal(root.segments[0].slot, old_slot);
  glTFLoader.loads.shift()({
    scenes: [{ nodes: Array.from({ length: 2200 }, () => ({ translation: [7, 8, 9] })) }],
  });
  preprocessor.on_post_render();
  assert.equal(old_chunk.dirty, true);
  ComputeTaskQueue.tasks.length = 0;
  processor.post_update(0);
  const positions = EntityManager.get_fragment_gpu_buffer(TransformFragment, "position").buffer;
  const writes = positions.writes;
  const root_upload = writes.findLast((write) => write.offset === old_chunk.chunk_index * 256 * 16);
  assert.deepEqual(
    Array.from(root_upload.data.subarray(old_slot * 4, old_slot * 4 + 3)),
    [21, 22, 23]
  );
  assert.equal(FragmentGpuBuffer.entity_flags_buffer.cpu_readback, false);
  assert.equal(EntityManager.get_entity_flags(root) & EntityFlags.INTERACTIVE, 0);
  const compact = ComputeTaskQueue.tasks.find(
    (task) => task.name === "compact_transform_processing"
  );
  assert.ok(compact.inputs[2].config.size >= compact.count * 4);
  const child_task = ComputeTaskQueue.tasks.find((task) => task.name === "transform_processing1");
  assert.equal(child_task.count, 9);
  assert.equal(child_task.inputs[0], positions);
  assert.equal(child_task.inputs[5], SceneGraph.scene_graph_buffer);
  assert.equal(child_task.inputs[6], SceneGraph.scene_graph_uniforms[1]);
  const upload_count = writes.length;
  EntityManager.flush_gpu_buffers();
  assert.equal(writes.length, upload_count);
  EntityManager.get_fragment(root, TransformFragment).position = [31, 32, 33];
  preprocessor.on_post_render();
  EntityManager.flush_gpu_buffers();
  assert.equal(writes.length, upload_count + 1);
  assert.equal(writes.at(-1).data[old_slot * 4], 31);
  delete_entity(root);
  processor.cleanup();
  preprocessor.cleanup();
});
