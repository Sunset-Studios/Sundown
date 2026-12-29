const { app, BrowserWindow } = require("electron"),
  fs = require("node:fs"),
  http = require("node:http"),
  path = require("node:path");
app.commandLine.appendSwitch("enable-unsafe-webgpu");
const s = fs.readFileSync(
  path.resolve(__dirname, "../../assets/engine/shaders/gi/rtgi_far_receiver.wgsl"),
  "utf8"
);
const helpers = s.slice(s.indexOf("const FAR_POLY_CAP"), s.indexOf("fn far_blocker_clip"));
const source = `
fn safe_normalize(v:vec3<f32>)->vec3<f32>{return v/max(length(v),1e-9);}
struct EmitterTriangle{v0:vec3<f32>,v1:vec3<f32>,v2:vec3<f32>,v3:vec3<f32>,quad:bool};
${helpers}
@group(0) @binding(0) var<storage,read_write> result:array<f32>;
@compute @workgroup_size(1) fn cs(){
let a=vec3<f32>(-1.0,-1.0,4.0);let b=vec3<f32>(1.0,-1.0,4.0);let c=vec3<f32>(1.0,1.0,4.0);let d=vec3<f32>(-1.0,1.0,4.0);let n=vec3<f32>(0.0,0.0,1.0);
let q=EmitterTriangle(a,b,c,d,true);
far_polygon_begin(q,n);result[0]=far_integral(n);
far_polygon_begin(EmitterTriangle(a,b,c,d,false),n);result[1]=far_integral(n);
far_polygon_begin(EmitterTriangle(a,c,d,b,false),n);result[1]+=far_integral(n);
far_polygon_begin(EmitterTriangle(a,b,d,c,false),n);result[2]=far_integral(n);
far_polygon_begin(EmitterTriangle(b,c,d,a,false),n);result[2]+=far_integral(n);
far_polygon_begin(q,n);far_clip(vec3<f32>(1.0,0.0,0.0),0.0);result[3]=far_integral(n);
far_polygon_begin(q,n);far_clip(n,5.0);result[4]=far_integral(n);
far_polygon_begin(q,n);far_clip(n,3.0);result[5]=far_integral(n);
far_polygon_begin(q,n);far_clip(vec3<f32>(1.0,0.0,0.0),0.05);far_clip(vec3<f32>(-1.0,0.0,0.0),-0.15);result[6]=far_integral(n);
}`;
const server = http.createServer((q, r) => r.end("<html>test</html>"));
app
  .whenReady()
  .then(async () => {
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const w = new BrowserWindow({ show: false });
    await w.loadURL("http://127.0.0.1:" + server.address().port);
    const result = await w.webContents.executeJavaScript(
      `(async()=>{const adapter=await navigator.gpu.requestAdapter(),d=await adapter.requestDevice();const m=d.createShaderModule({code:${JSON.stringify(source)}});const p=await d.createComputePipelineAsync({layout:'auto',compute:{module:m,entryPoint:'cs'}});const o=d.createBuffer({size:28,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),r=d.createBuffer({size:28,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});const e=d.createCommandEncoder(),pass=e.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,d.createBindGroup({layout:p.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:o}}]}));pass.dispatchWorkgroups(1);pass.end();e.copyBufferToBuffer(o,0,r,0,28);d.queue.submit([e.finish()]);await r.mapAsync(GPUMapMode.READ);return Array.from(new Float32Array(r.getMappedRange()))})()`
    );
    console.log(JSON.stringify(result));
    if (
      ![1, 2, 5].every((k) => Math.abs(result[k] - result[0]) < 1e-5) ||
      Math.abs(result[3] - result[0] * 0.5) > 1e-5 ||
      result[4] !== 0 ||
      !(result[6] > 0 && result[6] < result[3])
    )
      throw Error("polygon invariants");
    app.exit(0);
  })
  .catch((e) => {
    console.error(e);
    app.exit(1);
  });
