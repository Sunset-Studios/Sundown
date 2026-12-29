// Verify the compensated unit-conductor shortcut using the actual cooked reflection shader.
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs"),
  os = require("node:os"),
  path = require("node:path"),
  zlib = require("node:zlib");
const { pathToFileURL } = require("node:url");
const shader_dir = path.join(__dirname, "../../assets/engine/shaders");
const manifest = JSON.parse(fs.readFileSync(path.join(shader_dir, "shaders.cooked.json")));
const bytes = fs.readFileSync(path.join(shader_dir, "shaders.cooked.bin"));
const variant = manifest.variants["reflections/rtgi_reflection_shade.wgsl|f32|[]"];
const start = manifest.sections.code.offset + variant.codeOffset;
const shader =
  zlib.inflateSync(bytes.subarray(start, start + variant.codeLength)).toString() +
  `
@group(2) @binding(0) var<storage,read_write> results:array<vec4<f32>>;
@compute @workgroup_size(64)
fn audit(@builtin(global_invocation_id) gid:vec3<u32>) {
    if gid.x>=arrayLength(&results){return;}
    let rough=f32(gid.x%129u)/128.0;
    let nv=f32(gid.x/129u)/128.0;
    let surface=prepare_surface(vec3<f32>(1.0),vec4<f32>(0.5,rough,1.0,1.0),nv,0u);
    let broad=smoothstep(0.5,0.7,rough);
    let model=surface.diffuse*(1.0-surface.reflected)+broad*surface.reflected;
    results[gid.x]=vec4<f32>(model,broad);
}
@compute @workgroup_size(1)
fn source_partition_audit() {
    let tri = mat3x3<f32>(vec3<f32>(-2,-2,60),vec3<f32>(2,-2,60),vec3<f32>(0,2,60));
    let near = mat3x3<f32>(vec3<f32>(-2,-2,20),vec3<f32>(2,-2,20),vec3<f32>(0,2,20));
    let edge = mat3x3<f32>(vec3<f32>(3,-1,4),vec3<f32>(3,1,4),vec3<f32>(5,0,4));
    let vertex = mat3x3<f32>(vec3<f32>(3,2,4),vec3<f32>(4,3,4),vec3<f32>(5,2,4));
    let outside = mat3x3<f32>(vec3<f32>(-2,-2,130),vec3<f32>(2,-2,130),vec3<f32>(0,2,130));
    let screen_reach = mix(50.0,16.0,0.5);
    let seam = mat3x3<f32>(vec3<f32>(-2,-2,screen_reach+1.0),vec3<f32>(2,-2,screen_reach+1.0),vec3<f32>(0,2,screen_reach+1.0));
    results[0]=vec4<f32>(reflection_triangle_distance(tri),reflection_triangle_distance(edge),reflection_triangle_distance(vertex),reflection_far_weight(tri,0.5,128.0));
    results[1]=vec4<f32>(reflection_far_weight(near,0.5,128.0),reflection_far_weight(tri,0.1,128.0),reflection_far_weight(outside,0.5,128.0),reflection_far_weight(seam,0.5,128.0));
}
@compute @workgroup_size(64)
fn angular_audit(@builtin(global_invocation_id) gid:vec3<u32>) {
    if gid.x>=256u{return;}
    let parity=gid.x&3u;
    let visit=gid.x>>2u;
    let key=vec4<i32>(-2+i32(parity&1u),-2+i32(parity>>1u),-7,13);
    let uv=surface_cache_interleaved_direction_bits(key,visit);
    let light=surface_cache_light_bits(37u,visit);
    results[gid.x]=vec4<f32>(f32(uv.x>>29u),f32(uv.y>>29u),f32(light>>30u),0.0);
}
`;
async function audit(code) {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice({ requiredFeatures: ["subgroups"] });
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  if (info.messages.some((m) => m.type === "error")) throw Error(JSON.stringify(info.messages));
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "audit" },
  });
  const count = 129 * 129,
    size = count * 16;
  const output = device.createBuffer({
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder(),
    pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  for (let i = 0; i < 2; i++)
    pass.setBindGroup(
      i,
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(i), entries: [] })
    );
  pass.setBindGroup(
    2,
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(2),
      entries: [{ binding: 0, resource: { buffer: output } }],
    })
  );
  pass.dispatchWorkgroups(Math.ceil(count / 64));
  pass.end();
  encoder.copyBufferToBuffer(output, 0, read, 0, size);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const values = new Float32Array(read.getMappedRange());
  let max_error = 0;
  for (let i = 0; i < count; i++)
    for (let k = 0; k < 3; k++) {
      let error = Math.abs(values[i * 4 + k] - values[i * 4 + 3]);
      if (!Number.isFinite(error) || error > 2e-6)
        throw Error("Compensated conductor mismatch " + i + " " + error);
      max_error = Math.max(max_error, error);
    }
  read.unmap();
  const angularPipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "angular_audit" },
  });
  const angularEncoder = device.createCommandEncoder(),
    angularPass = angularEncoder.beginComputePass();
  angularPass.setPipeline(angularPipeline);
  for (let i = 0; i < 2; i++)
    angularPass.setBindGroup(
      i,
      device.createBindGroup({ layout: angularPipeline.getBindGroupLayout(i), entries: [] })
    );
  angularPass.setBindGroup(
    2,
    device.createBindGroup({
      layout: angularPipeline.getBindGroupLayout(2),
      entries: [{ binding: 0, resource: { buffer: output } }],
    })
  );
  angularPass.dispatchWorkgroups(4);
  angularPass.end();
  angularEncoder.copyBufferToBuffer(output, 0, read, 0, 256 * 16);
  device.queue.submit([angularEncoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const angular = new Float32Array(read.getMappedRange());
  for (let block = 0; block < 4; block++) {
    const all = new Set();
    for (let parity = 0; parity < 4; parity++) {
      const coarse = new Set(),
        lightX = new Set(),
        lightY = new Set();
      for (let i = 0; i < 16; i++) {
        const j = (block * 64 + i * 4 + parity) * 4,
          x = angular[j],
          y = angular[j + 1],
          light = angular[j + 2];
        all.add(x | (y << 3));
        coarse.add((x >> 1) | ((y >> 1) << 2));
        lightX.add((x >> 1) | (light << 2));
        lightY.add((y >> 1) | (light << 2));
      }
      if (coarse.size !== 16 || lightX.size !== 16 || lightY.size !== 16)
        throw Error("Cache strata coverage lost");
    }
    if (all.size !== 64) throw Error("Complementary cache strata coverage lost");
  }
  read.unmap();
  const sourcePipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "source_partition_audit" },
  });
  const sourceEncoder = device.createCommandEncoder();
  const sourcePass = sourceEncoder.beginComputePass();
  sourcePass.setPipeline(sourcePipeline);
  for (let i = 0; i < 2; i++) {
    sourcePass.setBindGroup(
      i,
      device.createBindGroup({ layout: sourcePipeline.getBindGroupLayout(i), entries: [] })
    );
  }
  sourcePass.setBindGroup(
    2,
    device.createBindGroup({
      layout: sourcePipeline.getBindGroupLayout(2),
      entries: [{ binding: 0, resource: { buffer: output } }],
    })
  );
  sourcePass.dispatchWorkgroups(1);
  sourcePass.end();
  sourceEncoder.copyBufferToBuffer(output, 0, read, 0, 32);
  device.queue.submit([sourceEncoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const partition = Array.from(new Float32Array(read.getMappedRange(0, 32)));
  const expected = [60, 5, Math.sqrt(29), 1, 0, 0, 0, 0.5];
  for (let i = 0; i < expected.length; i++) {
    if (Math.abs(partition[i] - expected[i]) > 1e-5)
      throw Error("Specular source partition mismatch " + JSON.stringify(partition));
  }
  read.destroy();
  output.destroy();
  if (errors.length) throw Error(errors.join("\n"));
  return {
    validated: count,
    angular_validated: 256,
    source_partition_validated: 8,
    max_error,
    errors: errors.length,
  };
}
app.commandLine.appendSwitch("enable-unsafe-webgpu");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "sundown-reflection-material-audit-")),
  html = path.join(tmp, "audit.html");
fs.writeFileSync(html, "<!doctype html><title>Reflection material audit</title>");
app
  .whenReady()
  .then(async () => {
    const win = new BrowserWindow({ show: false });
    await win.loadURL(pathToFileURL(html).href);
    const result = await win.webContents.executeJavaScript(
      "(" + audit.toString() + ")(" + JSON.stringify(shader) + ")"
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
