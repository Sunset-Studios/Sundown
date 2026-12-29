// Native GPU audit of the production SSR depth reduction and continuous traversal.
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const dir = path.join(__dirname, "../../assets/engine/shaders/reflections");
const trace = fs.readFileSync(path.join(dir, "ssr.wgsl"), "utf8");
const common = fs.readFileSync(path.join(dir, "ssr_common.wgsl"), "utf8");
const reduction = fs
  .readFileSync(path.join(dir, "ssr_depth_mip.wgsl"), "utf8")
  .replaceAll("@group(1)", "@group(0)");
const reduce = (base) =>
  reduction.replace(/#if SSR_DEPTH_BASE([\s\S]*?)#else([\s\S]*?)#endif/, (_, a, b) =>
    base ? a : b
  );
const shader =
  `
struct View { view_projection_matrix: mat4x4<f32>, projection_matrix: mat4x4<f32> }
@group(0) @binding(0) var nearest_depth: texture_2d<f32>;
@group(0) @binding(1) var depth_texture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> view_buffer: array<View, 1>;
@group(0) @binding(3) var<storage, read> rays: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> results: array<vec4<f32>>;
` +
  trace.match(/const SSR_MAX_STEPS[^;]+;/)[0] +
  "\n" +
  common.slice(common.indexOf("fn ssr_depth_tolerance")) +
  "\n" +
  trace.slice(trace.indexOf("fn clip_to_projected_sample"), trace.indexOf("fn ssr_prepare")) +
  `
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&results) { return; }
    let ray = rays[id.x * 2u];
    let hit = trace_hiz(ray.xyz, rays[id.x * 2u + 1u].xyz, 0u, ray.w, textureDimensions(depth_texture));
    results[id.x] = vec4<f32>(hit, 0.0);
}
`;

async function audit(shader, base, mip) {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  async function pipeline(code, entries) {
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    if (info.messages.some((m) => m.type === "error")) throw Error(JSON.stringify(info.messages));
    const layout = device.createBindGroupLayout({ entries });
    return [
      device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module, entryPoint: "cs" },
      }),
      layout,
    ];
  }
  const entry = (binding, resource) => ({
    binding,
    visibility: GPUShaderStage.COMPUTE,
    ...resource,
  });
  const sampled = (binding) => entry(binding, { texture: { sampleType: "unfilterable-float" } });
  const storage = (binding, type) => entry(binding, { buffer: { type } });
  const reduceEntries = [
    sampled(0),
    entry(1, { storageTexture: { access: "write-only", format: "r32float" } }),
  ];
  const reducers = [await pipeline(base, reduceEntries), await pipeline(mip, reduceEntries)];
  const tracer = await pipeline(shader, [
    sampled(0),
    sampled(1),
    storage(2, "uniform"),
    storage(3, "read-only-storage"),
    storage(4, "storage"),
  ]);
  function launch(encoder, [p, layout], resources, x, y = 1) {
    const pass = encoder.beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout,
        entries: resources.map((resource, binding) => ({ binding, resource })),
      })
    );
    pass.dispatchWorkgroups(x, y);
    pass.end();
  }
  function buffer(data, usage) {
    const b = device.createBuffer({
      size: data.byteLength,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(b, 0, data);
    return b;
  }
  const reports = [];
  for (const [w, h] of [
    [320, 192],
    [317, 181],
    [65, 33],
  ]) {
    for (const perspective of [true, false]) {
      const a = -100 / 99.9,
        b = -10 / 99.9;
      const p = perspective
        ? [1.3, 0, 0, 0, 0, 1.7, 0, 0, 0, 0, a, -1, 0, 0, b, 0]
        : [0.2, 0, 0, 0, 0, 0.2, 0, 0, 0, 0, 0.05, 0, 0, 0, 0, 1];
      const unproject = (u, v, z) => {
        if (!perspective) return [(2 * u - 1) / p[0], (1 - 2 * v) / p[5], z / p[10]];
        const wz = -b / (z + a);
        return [((2 * u - 1) * -wz) / p[0], ((1 - 2 * v) * -wz) / p[5], wz];
      };
      const plane = (u, v) => (perspective ? 0.966 : 0.55) + 0.012 * (u - 0.5) - 0.008 * (v - 0.5);
      for (const fixture of ["plane", "sky", "single_texel"]) {
        const depths = new Float32Array(w * h).fill(1);
        if (fixture === "plane") {
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) depths[y * w + x] = plane((x + 0.5) / w, (y + 0.5) / h);
        }
        const targetX = w - 3,
          targetY = Math.floor(h * 0.49);
        const tu = (targetX + 0.5) / w,
          tv = (targetY + 0.5) / h;
        const targetDepth = plane(tu, tv);
        if (fixture === "single_texel") depths[targetY * w + targetX] = targetDepth;
        const near = device.createTexture({
          size: [Math.max(1, w >> 1), Math.max(1, h >> 1)],
          mipLevelCount: Math.min(6, Math.floor(Math.log2(Math.max(w >> 1, h >> 1))) + 1),
          format: "r32float",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
        });
        const full = device.createTexture({
          size: [w, h],
          format: "r32float",
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        device.queue.writeTexture(
          { texture: full },
          depths,
          { bytesPerRow: w * 4, rowsPerImage: h },
          [w, h]
        );
        const rays = [],
          expected = [];
        function add(u0, v0, z0, u1, v1, z1, hitU, hitV, hitZ, miss = false) {
          const start = unproject(u0, v0, z0),
            end = unproject(u1, v1, z1);
          const delta = end.map((v, i) => v - start[i]),
            len = Math.hypot(...delta);
          const hit = unproject(hitU, hitV, hitZ);
          rays.push(...start, 0, ...delta.map((v) => v / len), 0);
          expected.push(
            miss ? null : { uv: [hitU, hitV], t: Math.hypot(...hit.map((v, i) => v - start[i])) }
          );
        }
        if (fixture === "single_texel") {
          for (let i = 0; i < 32; i++) {
            let u0 = 0.07 + i * 0.004,
              v0 = tv - 0.15 + i * 0.008,
              z0 = targetDepth - 0.015;
            // A line from the origin through the exact center of the one visible texel.
            add(u0, v0, z0, tu, tv, targetDepth, tu, tv, targetDepth);
          }
        } else {
          for (let i = 0; i < 192; i++) {
            let u0 = 0.1 + 0.16 * ((i % 13) / 12),
              v0 = 0.12 + 0.7 * ((i % 31) / 30),
              u1 = 0.72 + 0.16 * ((i % 11) / 10),
              v1 = 0.2 + 0.55 * ((i % 17) / 16);
            if (i & 1) {
              [u0, u1] = [u1, u0];
              [v0, v1] = [v1, v0];
            }
            const front = 0.009 + 0.008 * ((i % 7) / 6),
              back = 0.009 + 0.004 * ((i % 5) / 4);
            const q = front / (front + back),
              hu = u0 + (u1 - u0) * q,
              hv = v0 + (v1 - v0) * q;
            add(
              u0,
              v0,
              plane(u0, v0) - front,
              u1,
              v1,
              plane(u1, v1) + back,
              hu,
              hv,
              plane(hu, hv),
              fixture === "sky"
            );
          }
          // Back-to-front crossings cannot be a front-face screen hit.
          add(
            0.2,
            0.3,
            plane(0.2, 0.3) + 0.01,
            0.8,
            0.7,
            plane(0.8, 0.7) - 0.01,
            0.5,
            0.5,
            plane(0.5, 0.5),
            true
          );
        }
        const uniform = buffer(new Float32Array([...p, ...p]), GPUBufferUsage.UNIFORM);
        const input = buffer(new Float32Array(rays), GPUBufferUsage.STORAGE);
        const output = device.createBuffer({
          size: expected.length * 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        const staging = device.createBuffer({
          size: output.size,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const enc = device.createCommandEncoder();
        for (let i = 0; i < near.mipLevelCount; i++) {
          const v = near.createView({ baseMipLevel: i, mipLevelCount: 1 });
          const src =
            i === 0
              ? full.createView()
              : near.createView({ baseMipLevel: i - 1, mipLevelCount: 1 });
          launch(
            enc,
            reducers[i === 0 ? 0 : 1],
            [src, v],
            Math.ceil(Math.max(1, near.width >> i) / 8),
            Math.ceil(Math.max(1, near.height >> i) / 8)
          );
        }
        launch(
          enc,
          tracer,
          [
            near.createView(),
            full.createView(),
            { buffer: uniform },
            { buffer: input },
            { buffer: output },
          ],
          Math.ceil(expected.length / 64)
        );
        enc.copyBufferToBuffer(output, 0, staging, 0, output.size);
        device.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(staging.getMappedRange());
        let maxError = 0,
          missed = 0;
        for (let i = 0; i < expected.length; i++) {
          const hit = Array.from(values.slice(i * 4, i * 4 + 3)),
            ref = expected[i];
          if (!ref) {
            if (hit[2] !== 0)
              throw Error("False hit " + JSON.stringify({ w, h, perspective, fixture, i, hit }));
            continue;
          }
          if (hit[2] === 0) {
            missed++;
            continue;
          }
          const error = Math.abs(hit[2] - ref.t);
          maxError = Math.max(maxError, error);
          if (error > 0.004 || Math.hypot(hit[0] - ref.uv[0], hit[1] - ref.uv[1]) > 0.001)
            throw Error(
              "Inaccurate hit " + JSON.stringify({ w, h, perspective, fixture, i, hit, ref, error })
            );
        }
        if (missed)
          throw Error(
            "Expected crossings missed " +
              JSON.stringify({ w, h, perspective, fixture, missed, total: expected.length })
          );
        reports.push({ w, h, perspective, fixture, validated: expected.length, maxError });
        staging.destroy();
        output.destroy();
        input.destroy();
        uniform.destroy();
        full.destroy();
        near.destroy();
      }
    }
  }
  if (errors.length) throw Error(errors.join("\n"));
  return { reports, validated: reports.reduce((n, r) => n + r.validated, 0), errors: 0 };
}
app.commandLine.appendSwitch("enable-unsafe-webgpu");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sundown-ssr-audit-")),
  html = path.join(tmp, "audit.html");
fs.writeFileSync(html, "<!doctype html><title>SSR traversal audit</title>");
app
  .whenReady()
  .then(async () => {
    const win = new BrowserWindow({ show: false });
    await win.loadURL(pathToFileURL(html).href);
    const result = await win.webContents.executeJavaScript(
      "(" +
        audit.toString() +
        ")(" +
        [shader, reduce(true), reduce(false)].map(JSON.stringify).join(",") +
        ")"
    );
    console.log(JSON.stringify(result));
    fs.rmSync(tmp, { recursive: true, force: true });
    app.exit(0);
  })
  .catch((e) => {
    console.error(e);
    fs.rmSync(tmp, { recursive: true, force: true });
    app.exit(1);
  });
