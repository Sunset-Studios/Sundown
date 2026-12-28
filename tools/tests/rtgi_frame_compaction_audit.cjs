// Optional real-device regression audit: electron tools/tests/rtgi_frame_compaction_audit.cjs
// Execute the production subgroup compaction entry points with deterministic input.
const { app, BrowserWindow } = require("electron");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

app.commandLine.appendSwitch("enable-unsafe-webgpu");
const shaderRoot = path.join(__dirname, "../../assets/engine/shaders");
const read = (file) => fs.readFileSync(path.join(shaderRoot, file), "utf8");
const ssr = read("reflections/ssr.wgsl");
const reflectionEntry = ssr.slice(ssr.lastIndexOf("@compute @workgroup_size(128, 1, 1)"), ssr.lastIndexOf("#else"));
const scanEntry = read("system_compute/scan_emissive_materials.wgsl").replace(/^#include.*$/gm, "");
const frustum = read("visibility/cull_meshlet_frustum.wgsl");
const occlusion = read("visibility/cull_meshlet_occlusion.wgsl");
const reflection = `enable subgroups;
struct RTGIBatch { start:u32, size:u32, cache_mode:u32, reflection_mode:u32 };
struct Record { a:vec4<u32>, direction_or_level:u32, light_scale:u32, trace_index:u32, sequence:u32 };
@group(0) @binding(0) var<uniform> batch:RTGIBatch;
@group(0) @binding(1) var<storage,read_write> ray_work:array<Record>;
@group(0) @binding(2) var<storage,read_write> reflection_dispatch:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> fixture:array<u32>;
var<workgroup> active_rays:atomic<u32>;
var<workgroup> active_base:u32;
fn ssr_prepare(invocation:vec3<u32>)->bool {
 if invocation.x>=batch.size {return false;} return fixture[invocation.x]!=0u;
}
${reflectionEntry}`;
const scan = `enable subgroups;
struct StandardMaterialParams { emission_roughness_metallic_tiling:vec4<f32> };
${scanEntry}`.replaceAll("@group(1)", "@group(0)");
const cullHeader = `enable subgroups;
struct Command { instance_count:atomic<u32> };
struct FrustumResult { command:Command };
struct Entry { draw:vec3<u32>, requests:atomic<u32> };
@group(0) @binding(0) var<storage,read> fixture:array<u32>;
`;
const frustumSource = cullHeader + `
@group(0) @binding(1) var<storage,read_write> frustum_result:FrustumResult;
@group(0) @binding(2) var<storage,read_write> out_visible_meshlets:array<Entry>;
fn evaluate_frustum_meshlet(i:u32)->vec4<u32> {
 if i>=arrayLength(&fixture) {return vec4<u32>(0u);}
 return vec4<u32>(i, i+3u, i+5u, fixture[i]);
}
` + frustum.slice(frustum.lastIndexOf("@compute @workgroup_size(64)"));
const occlusionSource = cullHeader + `
@group(0) @binding(1) var<storage,read_write> out_draw_command:array<Command>;
@group(0) @binding(2) var<storage,read_write> out_visible_meshlets:array<vec4<u32>>;
fn evaluate_occlusion_meshlet(i:u32, entry:ptr<function,vec4<u32>>)->bool {
 if i>=arrayLength(&fixture) || fixture[i]==0u {return false;}
 *entry=vec4<u32>(i,i+3u,i+5u,17u); return true;
}
` + occlusion.slice(occlusion.lastIndexOf("@compute @workgroup_size(64)"));

async function audit(sources) {
 const adapter = await navigator.gpu.requestAdapter();
 if (!adapter) throw Error("No WebGPU adapter");
 const device = await adapter.requestDevice({requiredFeatures:["subgroups"]});
 const errors = [];
 device.addEventListener("uncapturederror", e => errors.push(e.error.message));
 async function pipeline(code) {
   const shader = device.createShaderModule({code});
   const info = await shader.getCompilationInfo();
   if(info.messages.some(m=>m.type==="error")) throw Error(JSON.stringify(info.messages));
   return device.createComputePipeline({layout:"auto",compute:{module:shader,entryPoint:"cs"}});
 }
 const [reflect, scan, frustum, occlusion] = await Promise.all(sources.map(pipeline));
 const make=(size, usage)=>device.createBuffer({size,usage});
 const cases=[];
 async function run(p,buffers,groups,copies,outputSize){
   const bg=device.createBindGroup({layout:p.getBindGroupLayout(0),entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
   const result=make(outputSize,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
   const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();
   pass.setPipeline(p);pass.setBindGroup(0,bg);pass.dispatchWorkgroups(groups);pass.end();
   let offset=0;for(const [buffer,size] of copies){encoder.copyBufferToBuffer(buffer,0,result,offset,size);offset+=size;}
   device.queue.submit([encoder.finish()]);await result.mapAsync(GPUMapMode.READ);
   const data=new Uint32Array(result.getMappedRange()).slice();
   result.unmap();result.destroy();for(const b of buffers)b.destroy();
   return data;
 }
 const fixture=(size,pattern)=>{
    const mask=new Uint32Array(size);
    for(let i=0;i<size;i++)mask[i]=pattern==="full"||pattern==="one"&&i===size-1||pattern==="sparse"&&((i*2654435761>>>0)%7<2)?1:0;
    return mask;
 };
 const expected=(mask)=>Array.from(mask.entries()).filter(x=>x[1]).map(x=>x[0]);
 const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
 for(const size of [1,63,64,65,127,128,129,1025,262144])for(const pattern of ["none","one","sparse","full"]){
    const mask=fixture(size,pattern), want=expected(mask);
    const buf=make(size*3*32,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const params=make(16,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const args=make(16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC);
    const bits=make(size*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(params,0,new Uint32Array([0,size,0,1]));
    device.queue.writeBuffer(args,0,new Uint32Array([0,0,1,1]));
    device.queue.writeBuffer(bits,0,mask);
    const v=await run(reflect,[params,buf,args,bits],Math.ceil(size/128),[[args,16],[buf,size*3*32]],16+size*3*32);
    const header=Array.from(v.slice(0,4)), got=[];
    for(let i=0;i<header[0];i++)got.push(v[4+(size*2+i)*8+6]);
    got.sort((a,b)=>a-b);
    if(!same(header,[want.length,Math.ceil(want.length/64),1,1])||!same(got,want)||v.slice(4,4+size*2*8).some(x=>x!==0))throw Error("Reflection queue mismatch "+size+" "+pattern);
    cases.push("reflection:"+size+":"+pattern);
 }
 for(const emissions of [[0,-1,-0],[0,-1,0.001],[0,NaN,-1],[0,Infinity,-1]]){
    const data=new Float32Array(emissions.length*4);emissions.forEach((v,i)=>data[i*4]=v);
    const materials=make(data.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    const header=make(16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    device.queue.writeBuffer(materials,0,data);
    const got=await run(scan,[materials,header],Math.ceil(emissions.length/128),[[header,16]],16);
    const flag=Number(emissions.some(x=>!(x<=0)));
    if(!same([...got],[0,0,0,flag]))throw Error("Emissive gate mismatch "+emissions);
    cases.push("emissive:"+emissions);
 }
 for(const [name,p] of [["frustum",frustum],["occlusion",occlusion]])for(const size of [1,65,1025,262144])for(const pattern of ["none","one","sparse","full"]){
    const mask=fixture(size,pattern), want=expected(mask);
    const bits=make(size*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    const count=make(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const output=make(size*16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    device.queue.writeBuffer(bits,0,mask);
    const got=await run(p,[bits,count,output],Math.ceil(size/64),[[count,4],[output,size*16]],4+size*16);
    const ids=[];
    if(got[0]!==want.length)throw Error(name+" count mismatch");
    for(let i=0;i<got[0];i++){const idx=got[1+4*i];ids.push(idx);if(got[2+4*i]!==idx+3||got[3+4*i]!==idx+5)throw Error(name+" payload mismatch");}
    ids.sort((a,b)=>a-b);
    if(!same(ids,want))throw Error(name+" permutation mismatch "+size+" "+pattern);
    cases.push(name+":"+size+":"+pattern);
 }
 await device.queue.onSubmittedWorkDone();
 if(errors.length)throw Error(errors.join("\n"));
 return {validated:cases.length,errors:errors.length,reflection:36,emissive:4,culling:32};
}
const dir=fs.mkdtempSync(path.join(os.tmpdir(),"sundown-frame-audit-"));
const html=path.join(dir,"audit.html");fs.writeFileSync(html,"<!doctype html><title>Sundown GPU audit</title>");
app.whenReady().then(async()=>{
 const w=new BrowserWindow({show:false,webPreferences:{backgroundThrottling:false}});
 await w.loadURL(pathToFileURL(html).href);
 const result=await w.webContents.executeJavaScript("("+audit.toString()+")("+JSON.stringify([reflection,scan,frustumSource,occlusionSource])+")");
 console.log(JSON.stringify(result));fs.rmSync(dir,{recursive:true,force:true});app.exit(0);
}).catch(e=>{console.error(e);fs.rmSync(dir,{recursive:true,force:true});app.exit(1)});
