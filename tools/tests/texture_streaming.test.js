import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import { SimulationLayer } from "../../engine/src/core/simulation_layer.js";
import { FrameQueueAllocator, RandomAccessAllocator } from "../../engine/src/memory/allocator.js";
import { StreamProvider, StreamUpdateStatus } from "../../engine/src/streaming/stream_provider.js";

// Isolate the real scheduling code from Vite worker imports and WebGPU.
function load_module(path, names, globals) {
  const source = readFileSync(new URL(`../../engine/src/${path}`, import.meta.url), "utf8");
  return runInNewContext(
    source.replace(/^import .*;$/gm, "").replace(/^export /gm, "") + `\n({${names}})`,
    globals
  );
}

class JobWorker {
  postMessage(message) {
    this.message = message;
  }
}
const { JobSystem, JobStatus } = load_module("utility/job_system.js", "JobSystem,JobStatus", {
  SimulationLayer,
  FrameQueueAllocator,
  RandomAccessAllocator,
  JobWorker,
});
const { TextureStreamingProvider } = load_module(
  "streaming/providers/texture_streaming_provider.js",
  "TextureStreamingProvider",
  { StreamProvider, StreamUpdateStatus, JobStatus }
);

test("a free worker takes the next queued decode without another simulation update", () => {
  const jobs = new JobSystem();
  jobs.init();
  const first = jobs.submit("load_texture_bitmaps");
  const second = jobs.submit("load_texture_bitmaps");
  jobs.update(0);
  const worker = jobs.workers.get(0).worker;
  worker.onmessage({ data: { kind: "progress", job_id: first.job_id } });
  assert.equal(second.status, JobStatus.PENDING);
  worker.onmessage({ data: { kind: "complete", job_id: first.job_id } });
  assert.equal(first.status, JobStatus.COMPLETED);
  assert.equal(worker.message.job_id, second.job_id);
  assert.equal(second.status, JobStatus.RUNNING);
});

function drain(options, compressed, count = 64) {
  const provider = new TextureStreamingProvider(options);
  const chain = Array.from({ length: 11 }, (_, level) => {
    const width = 1024 >> level;
    const blocks = Math.ceil(width / 4);
    return {
      width,
      height: width,
      data: true,
      bytes_per_row: compressed ? blocks * 16 : width * 4,
      rows_per_image: compressed ? blocks : width,
    };
  });
  provider.submit_load_request = () => ({
    status: JobStatus.COMPLETED,
    result: { width: 1024, height: 1024, mip_levels: chain.length, mip_chains: [chain] },
  });
  const requests = Array.from({ length: count }, () => {
    let next = 0;
    const target = {
      config: { paths: ["test.ktx2"] },
      _upload_texture_data(layer, mip) {
        assert.equal(layer, 0);
        assert.equal(mip, next++);
      },
    };
    const state = provider.begin_stream({ target, options: { reload_only: true } });
    return { target, state };
  });
  let frames = 0;
  while (requests.length) {
    assert.ok(++frames <= count * chain.length);
    const context = { frame: provider.begin_frame() };
    for (let i = requests.length - 1; i >= 0; i--) {
      const request = requests[i];
      if (provider.update_stream(request, context).status === StreamUpdateStatus.COMPLETE) {
        assert.equal(request.state.next_layer, 1);
        requests.splice(i, 1);
      }
    }
  }
  return frames;
}

test("full 1K mip chains share the frame budget at physical upload cost", () => {
  assert.equal(drain({}, true), 11);
  assert.equal(drain({}, false), 22);
});

test("explicit upload and pixel limits still apply and oversized mips make progress", () => {
  assert.equal(drain({ uploads_per_frame: 8 }, true), 88);
  assert.equal(drain({ pixels_per_frame: 4 * 1024 * 1024 }, true), 22);
  assert.equal(drain({ pixels_per_frame: 1 }, true, 1), 11);
});

test("deferred texture pool growth preserves uploads into previously unused layers", () => {
  const commands = [];
  const renderer = {
    device: { limits: { maxTextureArrayLayers: 256 } },
    enqueue_pre_commands: (_, callback) => commands.push(callback),
    execution_queue: { push_execution() {} },
    mark_bind_groups_dirty() {},
  };
  const { TextureArrayPool } = load_module("renderer/texture_pool.js", "TextureArrayPool", {
    Renderer: { get: () => renderer },
    Texture: {
      create(config) {
        return {
          layers: new Uint32Array(config.depth),
          rename() {},
          copy_texture(_, source, count) {
            this.layers.set(source.layers.subarray(0, count));
          },
        };
      },
    },
    GPUTextureUsage: {},
    global_dispatcher: { dispatch() {} },
    Name: { from: (name) => name },
    MAX_BUFFERED_FRAMES: 3,
  });
  const pool = new TextureArrayPool({ pool_key: "albedo" });
  pool.texture.layers[pool.allocate()] = 1;
  pool.ensure_capacity(16);
  pool.texture.layers[pool.allocate()] = 2;
  pool.ensure_capacity(32);
  pool.texture.layers[pool.allocate()] = 3;

  for (const command of commands) command();
  assert.deepEqual([...pool.texture.layers.subarray(0, 3)], [1, 2, 3]);
});

test("KTX2 color tails preserve the parent average in RGBA8 and BC7 without changing data maps", async () => {
  const parent = new Uint8Array([
    30, 40, 164, 255, 32, 40, 168, 255, 32, 40, 168, 0, 34, 40, 176, 0,
  ]);
  const gray = new Uint8Array([33, 33, 33, 255]);
  const transcoder = {
    init: () => true,
    getHeader: () => ({ width: 2, height: 2, levels: 2, faces: 1, layers: 1 }),
    startTranscoding: () => true,
    transcodeImageLevel({ level, format }) {
      const data = format === "bc7" ? new Uint8Array(16) : level === 0 ? parent : gray;
      return { width: 2 >> level, height: 2 >> level, data };
    },
    dispose() {},
  };
  const { transcode_ktx2 } = load_module("renderer/ktx2_transcoder.js", "transcode_ktx2", {
    BasisUniversal: { getInstance: () => ({ createKTX2Transcoder: () => transcoder }) },
    TranscoderTextureFormat: { cTFBC7_RGBA: "bc7", cTFRGBA32: "rgba8" },
  });
  const input = new Uint8Array();
  const color = await transcode_ktx2(input, { texture_usage: "color" });
  assert.deepEqual([...color.mip_chain[1].data], [32, 40, 169, 128]);
  const bc = await transcode_ktx2(input, { texture_usage: "color", supports_bc: true });
  const block = bc.mip_chain[1].data;
  assert.equal(block.length, 16);
  const bits = new DataView(block.buffer).getBigUint64(0, true);
  assert.equal(bits, 32n | (16n << 8n) | (20n << 22n) | (84n << 36n) | (128n << 50n));
  assert.ok(block.subarray(8).every((byte) => byte === 0));
  const data = await transcode_ktx2(input, { texture_usage: "data" });
  assert.deepEqual(data.mip_chain[1].data, gray);
});
