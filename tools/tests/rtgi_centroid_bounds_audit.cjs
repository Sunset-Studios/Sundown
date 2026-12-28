// Native WebGPU audit of the production centroid mask and bound helpers.
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs"),
  path = require("node:path"),
  os = require("node:os");
const { pathToFileURL } = require("node:url");
app.commandLine.appendSwitch("enable-unsafe-webgpu");
const source = fs.readFileSync(
  path.join(__dirname, "../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl"),
  "utf8"
);
const helpers = source.slice(source.indexOf("fn rtgi_centroid_slices"));
const shader =
  helpers +
  `
@group(0) @binding(0) var<storage,read> fixtures:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> result:array<u32>;
@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id:vec3<u32>) {
  if id.x >= arrayLength(&result) {return;}
  let p = fixtures[id.x*2u];
  let q = fixtures[id.x*2u+1u];
  let width = p.w;
  let cell = vec3<i32>(floor(p.xyz/width));
  let mask = rtgi_centroid_slices(p.xyz,width) | rtgi_centroid_slices(q.xyz,width);
  let bounds = rtgi_centroid_bounds(cell,width,mask);
  let empty = rtgi_centroid_bounds(cell,width,0u);
  result[id.x] = u32(all(p.xyz>=bounds[0])&&all(p.xyz<=bounds[1])&&all(p.xyz>=empty[0])&&all(p.xyz<=empty[1]));
}
`;
async function run(code) {
  const adapter = await navigator.gpu.requestAdapter(),
    device = await adapter.requestDevice(),
    errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const module = device.createShaderModule({ code }),
    info = await module.getCompilationInfo();
  if (info.messages.some((m) => m.type === "error"))
    throw Error(info.messages.map((m) => m.message).join("\n"));
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "cs" },
  });
  const n = 16384,
    fixtures = new Float32Array(n * 8);
  let state = 1337;
  const rand = () => ((state = (Math.imul(state, 1664525) + 1013904223) | 0) >>> 0) / 4294967296;
  for (let i = 0; i < n; i++) {
    const width = i & 1 ? 6 : 32,
      pos = Array.from({ length: 3 }, () => Math.floor((rand() - 0.5) * 333333) * width);
    for (let k = 0; k < 3; k++) {
      fixtures[i * 8 + k] = Math.fround(
        pos[k] + (i % 7 === 0 ? ((i % 9) * width) / 8 : rand() * width)
      );
      fixtures[i * 8 + 4 + k] = Math.fround((rand() - 0.5) * 1000000);
    }
    fixtures[i * 8 + 3] = fixtures[i * 8 + 7] = width;
  }
  const input = device.createBuffer({
    size: fixtures.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const output = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  device.queue.writeBuffer(input, 0, fixtures);
  const encoder = device.createCommandEncoder(),
    pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(
    0,
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [input, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    })
  );
  pass.dispatchWorkgroups(n / 64);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, read, 0, n * 4);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const values = new Uint32Array(read.getMappedRange());
  for (let i = 0; i < n; i++)
    if (values[i] !== 1)
      throw Error("centroid escaped bound: " + i + " " + fixtures.slice(i * 8, i * 8 + 8));
  read.destroy();
  input.destroy();
  output.destroy();
  if (errors.length) throw Error(errors.join("\n"));
  return { validated: n, errors: errors.length };
}
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sundown-centroid-audit-")),
  html = path.join(tmp, "audit.html");
fs.writeFileSync(html, "<!doctype html><title>Centroid bounds audit</title>");
app
  .whenReady()
  .then(async () => {
    const win = new BrowserWindow({ show: false });
    await win.loadURL(pathToFileURL(html).href);
    const result = await win.webContents.executeJavaScript(
      "(" + run.toString() + ")(" + JSON.stringify(shader) + ").catch(e=>({failure:String(e)}))"
    );
    if (result.failure) throw Error(result.failure);
    console.log(JSON.stringify(result));
    fs.rmSync(tmp, { recursive: true, force: true });
    app.exit(0);
  })
  .catch((error) => {
    console.error(error);
    fs.rmSync(tmp, { recursive: true, force: true });
    app.exit(1);
  });
