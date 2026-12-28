const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const { pathToFileURL } = require("node:url");

app.commandLine.appendSwitch("enable-unsafe-webgpu");
function sources(root) {
  const dir = path.join(root, "assets/engine/shaders");
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, "shaders.cooked.json")));
  const binary = fs.readFileSync(path.join(dir, "shaders.cooked.bin"));
  return Object.fromEntries(
    ["tlas_reuse_check", "tlas_reuse", "tlas_reuse_parents", "tlas_refit_levels", "tlas_refit"].map(
      (name) => {
        const variant = manifest.variants["acceleration/" + name + ".wgsl|f32|[]"];
        const offset = manifest.sections.code.offset + variant.codeOffset;
        return [
          name,
          zlib.inflateSync(binary.subarray(offset, offset + variant.codeLength)).toString(),
        ];
      }
    )
  );
}

async function audit(code) {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice({ requiredFeatures: ["subgroups"] });
  const errors = [];
  device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
  const pipelines = {};
  for (const [name, entries] of Object.entries({
    tlas_reuse_check: ["cs"],
    tlas_reuse: ["prepare"],
    tlas_reuse_parents: ["cs"],
    tlas_refit_levels: ["classify", "scan", "scatter"],
    tlas_refit: ["cs"],
  })) {
    const module = device.createShaderModule({ code: code[name] });
    const info = await module.getCompilationInfo();
    if (info.messages.some((m) => m.type === "error")) throw Error(JSON.stringify(info.messages));
    for (const entryPoint of entries)
      pipelines[name + ":" + entryPoint] = device.createComputePipeline({
        layout: "auto",
        compute: { module, entryPoint },
      });
  }
  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const make = (array, extra = 0) => {
    const buffer = device.createBuffer({ size: array.byteLength, usage: storage | extra });
    device.queue.writeBuffer(buffer, 0, array);
    return buffer;
  };
  async function read(buffer, type = Uint32Array) {
    const staging = device.createBuffer({
      size: buffer.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const result = new type(staging.getMappedRange()).slice();
    staging.destroy();
    return result;
  }
  function launch(encoder, name, entry, bindings, threads, indirect = null) {
    const pipeline = pipelines[name + ":" + entry];
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [] })
    );
    pass.setBindGroup(
      1,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(1),
        entries: bindings.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      })
    );
    if (indirect) pass.dispatchWorkgroupsIndirect(indirect[0], indirect[1]);
    else pass.dispatchWorkgroups(threads);
    pass.end();
  }
  const B = (a) => a.map((buffer, binding) => [binding, buffer]);
  let seed = 0x12345678;
  function rng() {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return seed >>> 0;
  }
  const cases = [];
  const EF_IGNORE_TLAS = 1 << 9;
  const EF_MOVED = 1 << 6;
  for (const fixture of [
    "balanced",
    "sparse",
    "singleton",
    "empty",
    "deep",
    "swap",
    "ignore",
    "periodic",
    "large_motion",
    "force",
  ]) {
    const slots = 256;
    const bounds = new Float32Array(slots * 2 * 8);
    for (let i = 0; i < slots; ++i) bounds.set([0, 0, 0, -1, 0, 0, 0, -1], i * 8);
    const admitted = [];
    const flags = new Uint32Array(slots);
    const lookup = Uint32Array.from({ length: slots }, (_, i) => i);
    for (let i = 0; i < slots; ++i) {
      if (
        fixture === "empty" ||
        (fixture === "singleton" && i !== 73) ||
        ((fixture === "sparse" || fixture === "swap") && i % 3 === 0) ||
        (fixture === "deep" && i >= 48)
      )
        continue;
      const pos = [(i % 16) * 4, Math.floor(i / 16) * 4, (rng() % 64) / 4];
      bounds.set([...pos, i % 5, ...pos.map((v) => v + 1), -1 - i], i * 8);
      admitted.push(i);
    }
    const unions = [];
    function merge(left, right) {
      const index = slots + unions.length;
      unions.push([index, left, right]);
      const offset = index * 8;
      for (let axis = 0; axis < 3; axis++) {
        bounds[offset + axis] = Math.min(bounds[left * 8 + axis], bounds[right * 8 + axis]);
        bounds[offset + axis + 4] = Math.max(
          bounds[left * 8 + axis + 4],
          bounds[right * 8 + axis + 4]
        );
      }
      bounds[offset + 3] = left;
      bounds[offset + 7] = right;
      return index;
    }
    let nodes = admitted.slice();
    if (fixture === "deep") {
      while (nodes.length > 1) nodes.splice(0, 2, merge(nodes[0], nodes[1]));
    } else {
      while (nodes.length > 1) {
        const next = [];
        for (let i = 0; i < nodes.length; i += 2)
          next.push(i + 1 < nodes.length ? merge(nodes[i], nodes[i + 1]) : nodes[i]);
        nodes = next;
      }
    }
    const info = make(
      new Uint32Array([admitted.length, nodes.length ? nodes[0] + 1 : 0, slots, 0, 0, 0]),
      GPUBufferUsage.UNIFORM
    );
    const boundsBuffer = make(bounds);
    const parents = make(new Uint32Array(slots * 2).fill(0xffffffff));
    const identities = make(new Uint32Array(slots * 4).fill(0xffffffff));
    const levels = make(new Uint32Array(65));
    const order = make(new Uint32Array(slots));
    const flagsBuffer = make(flags);
    const lookupBuffer = make(lookup);
    const state = make(new Uint32Array(5));
    const args = make(new Uint32Array(111), GPUBufferUsage.INDIRECT);
    const params = Array.from({ length: 32 }, (_, depth) =>
      make(new Uint32Array([depth, 0, 0, 0]), GPUBufferUsage.UNIFORM)
    );

    const init = device.createCommandEncoder();
    launch(init, "tlas_reuse_parents", "cs", B([info, boundsBuffer, parents, identities]), 2);
    launch(init, "tlas_refit_levels", "classify", B([info, parents, identities, levels]), 2);
    launch(
      init,
      "tlas_refit_levels",
      "scan",
      [
        [0, info],
        [3, levels],
      ],
      1
    );
    launch(
      init,
      "tlas_refit_levels",
      "scatter",
      [
        [0, info],
        [2, identities],
        [3, levels],
        [4, order],
      ],
      2
    );
    device.queue.submit([init.finish()]);
    const levelData = await read(levels);
    if (
      fixture === "deep"
        ? levelData[64] !== 1
        : levelData[64] !== 0 || levelData.slice(0, 32).reduce((a, b) => a + b, 0) !== unions.length
    )
      throw Error("Incorrect level coverage " + fixture + " " + Array.from(levelData));

    async function decide(force = 0, periodic = 0, execute = true) {
      device.queue.writeBuffer(state, 0, new Uint32Array([force, 0, slots, 1, periodic]));
      device.queue.writeBuffer(flagsBuffer, 0, flags);
      device.queue.writeBuffer(boundsBuffer, 0, bounds.subarray(0, slots * 8));
      const encoder = device.createCommandEncoder();
      launch(
        encoder,
        "tlas_reuse_check",
        "cs",
        B([info, boundsBuffer, parents, identities, flagsBuffer, lookupBuffer, state]),
        1
      );
      launch(encoder, "tlas_reuse", "prepare", B([state, info, args, levels]), 1);
      if (execute)
        for (let depth = 31; depth >= 0; depth--)
          launch(encoder, "tlas_refit", "cs", B([boundsBuffer, order, levels, params[depth]]), 0, [
            args,
            (15 + depth * 3) * 4,
          ]);
      device.queue.submit([encoder.finish()]);
      return { state: await read(state), args: await read(args) };
    }
    const same = await decide();
    if (
      same.args[0] !== 0 ||
      same.args
        .slice(15)
        .filter((_, i) => i % 3 === 0)
        .some(Boolean)
    )
      throw Error("Static case rebuilt/refit " + fixture);
    if (["swap", "ignore", "periodic", "large_motion", "force"].includes(fixture)) {
      const leaf = admitted[0];
      if (fixture === "swap") {
        bounds.set(bounds.subarray(leaf * 8, leaf * 8 + 8), 0);
        bounds[7] = -1;
        bounds.set([0, 0, 0, -1, 0, 0, 0, -1], leaf * 8);
      } else if (fixture === "ignore") flags[leaf] |= EF_IGNORE_TLAS;
      else if (fixture === "periodic") flags[leaf] |= EF_MOVED;
      else if (fixture === "large_motion") {
        bounds[leaf * 8] += 1000;
        bounds[leaf * 8 + 4] += 1000;
      }
      const result = await decide(
        Number(fixture === "force"),
        Number(fixture === "periodic"),
        false
      );
      if (
        !result.args[0] ||
        result.args
          .slice(15)
          .filter((_, i) => i % 3 === 0)
          .some(Boolean)
      )
        throw Error("Fallback failed " + fixture);
      cases.push(fixture + " fallback");
      [
        info,
        boundsBuffer,
        parents,
        identities,
        levels,
        order,
        flagsBuffer,
        lookupBuffer,
        state,
        args,
        ...params,
      ].forEach((b) => b.destroy());
      continue;
    }
    for (let frame = 0; frame < 8; frame++) {
      const active = admitted.length ? admitted[frame % admitted.length] : 73;
      if (fixture === "empty") {
        bounds.set([1, 1, 1, 0, 2, 2, 2, -1 - active], active * 8);
        const result = await decide();
        if (!result.args[0]) throw Error("New first leaf did not rebuild");
        cases.push("empty to nonempty rebuild");
        break;
      }
      for (const leaf of admitted) {
        const delta = ((rng() % 20) - 10) / 1024;
        bounds[leaf * 8 + 1] += delta;
        bounds[leaf * 8 + 5] += delta;
        flags[leaf] = EF_MOVED;
      }
      const result = await decide();
      if (fixture === "deep") {
        if (!result.args[0]) throw Error("Deep topology did not fall back");
        cases.push("deep topology fallback");
        break;
      }
      if (result.args[0])
        throw Error(
          "Small motion unnecessarily rebuilt " + fixture + " " + Array.from(result.state)
        );
      for (const [index, left, right] of unions) {
        for (let axis = 0; axis < 3; axis++) {
          bounds[index * 8 + axis] = Math.min(bounds[left * 8 + axis], bounds[right * 8 + axis]);
          bounds[index * 8 + axis + 4] = Math.max(
            bounds[left * 8 + axis + 4],
            bounds[right * 8 + axis + 4]
          );
        }
      }
      const actual = await read(boundsBuffer, Float32Array);
      for (let i = 0; i < bounds.length; i++)
        if (actual[i] !== bounds[i])
          throw Error(
            "Refit union mismatch " +
              fixture +
              " " +
              frame +
              " " +
              i +
              " " +
              actual[i] +
              " " +
              bounds[i]
          );
      cases.push(fixture + " exact moving frame " + frame);
    }
    if (fixture === "balanced" || fixture === "sparse" || fixture === "singleton") {
      const leaf = admitted[0];
      bounds[leaf * 8 + 3] += 1;
      const result = await decide(0, 0, false);
      if (!result.args[0]) throw Error("Equal-bounds mesh replacement did not rebuild");
      cases.push(fixture + " equal-AABB mesh change");
    }
    [
      info,
      boundsBuffer,
      parents,
      identities,
      levels,
      order,
      flagsBuffer,
      lookupBuffer,
      state,
      args,
      ...params,
    ].forEach((b) => b.destroy());
  }
  if (errors.length) throw Error(errors.join("\n"));
  return { cases, errors };
}
const root = process.argv[2] || path.resolve(__dirname, "../..");
const file = path.join(require("node:os").tmpdir(), "sundown-tlas-refit-audit.html");
fs.writeFileSync(file, "<!doctype html><title>TLAS refit audit</title>");
app
  .whenReady()
  .then(async () => {
    const win = new BrowserWindow({ show: false, webPreferences: { backgroundThrottling: false } });
    await win.loadURL(pathToFileURL(file).href);
    const result = await win.webContents.executeJavaScript(
      "(" +
        audit.toString() +
        ")(" +
        JSON.stringify(sources(root)) +
        ").catch(e=>({error:String(e),stack:e.stack}))"
    );
    console.log(JSON.stringify(result));
    app.exit(result.error ? 1 : 0);
  })
  .catch((error) => {
    console.error(error);
    app.exit(1);
  });
