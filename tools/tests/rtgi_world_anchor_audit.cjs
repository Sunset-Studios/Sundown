// Optional GPU audit, using the cooked production shader without substitutes.
// node tools/shader_preprocessor.js && electron tools/tests/rtgi_world_anchor_audit.cjs
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { inflateSync } = require("node:zlib");
const { pathToFileURL } = require("node:url");
app.commandLine.appendSwitch("enable-unsafe-webgpu");
const shaderRoot = path.join(__dirname, "../../assets/engine/shaders");
const manifest = JSON.parse(fs.readFileSync(path.join(shaderRoot, "shaders.cooked.json"), "utf8"));
const variant = manifest.variants["gi/src_world_pack.wgsl|f32|[]"];
const binary = fs.readFileSync(path.join(shaderRoot, "shaders.cooked.bin"));
const start = manifest.sections.code.offset + variant.codeOffset;
const code = inflateSync(binary.subarray(start, start + variant.codeLength)).toString("utf8");

async function audit(code) {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw Error("No WebGPU adapter");
  const d = await adapter.requestDevice({ requiredFeatures: ["subgroups"] });
  const errors = [];
  d.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const shader = d.createShaderModule({ code });
  const info = await shader.getCompilationInfo();
  if (info.messages.some((m) => m.type === "error")) throw Error(JSON.stringify(info.messages));
  const pipeline = d.createComputePipeline({
    layout: "auto",
    compute: { module: shader, entryPoint: "cs" },
  });
  const offsets = [0, 65536, 81920, 86016],
    sizes = [262144, 65536, 16384, 8192],
    hOffsets = [0, 262144, 327680, 344064];
  const count = new Uint32Array(12),
    stage = new Uint32Array(4),
    capacity = new Uint32Array(12),
    packets = new Uint32Array(2);
  const anchors = new Float32Array(88064 * 4),
    probes = new Int32Array(88064 * 4),
    hashmaps = new Uint32Array(352256 * 2);
  const hash = (x) => {
    let y = x >>> 0;
    y = Math.imul(y ^ (y >>> 16), 0x85ebca6b) >>> 0;
    y = Math.imul(y ^ (y >>> 13), 0xc2b2ae35) >>> 0;
    return (y ^ (y >>> 16)) >>> 0;
  };
  function publish(level, local, grid, key, anchor) {
    const index = offsets[level] + local;
    probes.set([...grid, key], index * 4);
    anchors.set(anchor, index * 4);
    const [x, y, z] = grid;
    const h0 = hash(x ^ hash(y ^ hash(z ^ hash((Math.imul(key, 0x9e3779b9) + 0x7f4a7c15) >>> 0))));
    const h1 =
      hash(
        Math.imul(x, 0x27d4eb2d) ^
          Math.imul(y, 0x165667b1) ^
          Math.imul(z, 0xd3a2646c) ^
          Math.imul(key, 0x85ebca6b)
      ) | 1;
    for (let n = 0; n < 32; n++) {
      const slot = 2 * (hOffsets[level] + ((h0 + n) & (sizes[level] - 1)));
      if (hashmaps[slot] !== 0) continue;
      hashmaps[slot] = h1;
      hashmaps[slot + 1] = local + 1;
      return;
    }
    throw Error("Fixture hash overflow");
  }
  const arrays = [count, stage, anchors, packets, probes, hashmaps, capacity];
  const buffers = arrays.map((a, i) =>
    d.createBuffer({
      size: a.byteLength,
      usage:
        ([0, 1, 6].includes(i) ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    })
  );
  const influence = new Uint32Array(8192);
  const influenceTexture = d.createTexture({
    size: [256, 32],
    format: "r32uint",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const bind = d.createBindGroup({
    layout: pipeline.getBindGroupLayout(1),
    entries: buffers
      .map((buffer, binding) => ({ binding, resource: { buffer } }))
      .concat([{ binding: 7, resource: influenceTexture.createView() }]),
  });
  const blank = d.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [] });
  const cases = [];
  async function run(name, level, mode, key, grid, want, initial = [0, 0, 0, 0]) {
    count[0] = 1;
    stage[0] = level;
    capacity[0] = mode;
    packets.fill(0);
    const index = offsets[level];
    probes.set([...grid, key], index * 4);
    anchors.set(initial, index * 4);
    arrays.forEach((a, i) => d.queue.writeBuffer(buffers[i], 0, a));
    d.queue.writeTexture(
      { texture: influenceTexture },
      influence,
      { bytesPerRow: 1024 },
      [256, 32]
    );
    const rd = d.createBuffer({
      size: 24,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = d.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, blank);
    pass.setBindGroup(1, bind);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(buffers[2], index * 16, rd, 0, 16);
    enc.copyBufferToBuffer(buffers[3], 0, rd, 16, 8);
    d.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const mapped = rd.getMappedRange();
    const got = new Float32Array(mapped).slice(0, 4);
    const packet = new Uint32Array(mapped).slice(4, 6);
    rd.destroy();
    if (
      got.some((v, i) => Math.abs(v - want[i]) > 1e-5) ||
      packet[0] !== Number(want[3] > 0) ||
      packet[1] !== 0
    )
      throw Error(name + " expected " + want + " got " + [...got] + " packets " + [...packet]);
    cases.push(name);
  }
  const key = (23 << 7) | (3 << 4) | 1;
  publish(0, 4, [0, 0, 11], key, [0.075, 0.075, 1.75, 1]);
  publish(0, 1, [1, 0, 11], key, [0.225, 0.075, 1.75, 1]);
  publish(0, 7, [0, 1, 11], key ^ 64, [0.15, 0.15, 1.75, 1]);
  publish(0, 8, [0, 1, 12], key + 128, [0.15, 0.15, 1.8, 1]);
  publish(0, 9, [2, 0, 11], key, [0.3, 0.15, 1.75, 1]);
  await run("tie independent of dense slot", 1, 1, key, [0, 0, 5], [0.075, 0.075, 1.75, 1]);
  await run(
    "retain exact center",
    1,
    1,
    key,
    [0, 0, 5],
    [0.15, 0.15, 1.75, 1],
    [0.15, 0.15, 1.75, 1]
  );
  await run("native mode", 1, 2, key, [0, 0, 5], [0, 0, 0, 0]);
  await run("hybrid distant LOD", 1, 1, key + 1, [0, 0, 2], [0, 0, 0, 0]);
  await run("C0 stays unowned", 0, 1, key, [0, 0, 11], [0, 0, 0, 0]);
  await run("no containing child", 1, 1, key, [4, 0, 5], [0, 0, 0, 0]);
  anchors.set([0.16, 0.075, 1.75, 1], 1 * 4);
  await run("choose nearer", 1, 1, key, [0, 0, 5], [0.16, 0.075, 1.75, 1]);
  const neg = (-23 << 7) | (3 << 4) | 64 | 1;
  publish(0, 12, [-2, 0, -12], neg, [-0.225, 0.075, -1.75, 1]);
  await run("negative signed layer", 1, 1, neg, [-1, 0, -6], [-0.225, 0.075, -1.75, 1]);
  publish(1, 4, [0, 0, 5], key, [0.075, 0.075, 1.75, 1]);
  await run("recurse into higher interval", 2, 1, key, [0, 0, 2], [0.075, 0.075, 1.75, 1]);
  await run("reject opposite sign/layer", 1, 1, key ^ 64, [1, 0, 5], [0, 0, 0, 0]);
  // Optional LOD3 uses the exact same dual-hash influence qualification
  // as the anchor dispatch; a disabled retry or missing bit cannot inherit.
  const refined = (key & ~15) | 3;
  publish(0, 15, [0, 0, 2], refined, [0.3, 0.075, 1.75, 1]);
  await run("refined absent influence", 1, 1, refined, [0, 0, 1], [0, 0, 0, 0]);
  const ih = hash(hash(0x9e3779b9) ^ hash(0x85ebca6b) ^ hash(0xc2b2ae35));
  const bit0 = ih & 262143,
    bit1 = hash(ih ^ 0x916ab5cf) & 262143;
  influence[bit0 >>> 5] |= 1 << (bit0 & 31);
  await run("refined single hash is insufficient", 1, 1, refined, [0, 0, 1], [0, 0, 0, 0]);
  influence[bit1 >>> 5] |= 1 << (bit1 & 31);
  await run("refined containing child", 1, 1, refined, [0, 0, 1], [0.3, 0.075, 1.75, 1]);
  capacity[3] = 1;
  await run("refined disabled by capacity", 1, 1, refined, [0, 0, 1], [0, 0, 0, 0]);
  await d.queue.onSubmittedWorkDone();
  influenceTexture.destroy();
  buffers.forEach((b) => b.destroy());
  if (errors.length) throw Error(errors.join("\n"));
  return { verified: cases.length, cases, errors: errors.length };
}
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "sundown-world-anchor-audit-"));
const html = path.join(dir, "audit.html");
fs.writeFileSync(html, "<!doctype html><title>World anchor audit</title>");
app
  .whenReady()
  .then(async () => {
    const win = new BrowserWindow({ show: false, webPreferences: { backgroundThrottling: false } });
    await win.loadURL(pathToFileURL(html).href);
    win.webContents.on("console-message", (e) => console.error(e.message));
    const result = await win.webContents.executeJavaScript(
      "(" +
        audit.toString() +
        ")(" +
        JSON.stringify(code) +
        ").catch(e=>({failure:String(e),stack:e.stack}))"
    );
    if (result.failure) throw Error(JSON.stringify(result));
    console.log(JSON.stringify(result));
    fs.rmSync(dir, { recursive: true, force: true });
    app.exit(0);
  })
  .catch((e) => {
    console.error(e);
    fs.rmSync(dir, { recursive: true, force: true });
    app.exit(1);
  });
