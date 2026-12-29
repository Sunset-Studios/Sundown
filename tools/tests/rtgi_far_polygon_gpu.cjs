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
const proof_start = s.indexOf("fn angular_proves_hit");
const contour =
  "const ANGULAR_WITNESS_CAP=16u;\n" +
  s.slice(s.indexOf("var<private> angular_witnesses"), s.indexOf("fn angular_prepare")) +
  s.slice(s.indexOf("fn angular_prepare_geometry"), s.indexOf("fn angular_union_integral")) +
  s.slice(proof_start, s.indexOf("// Reproject each shared actual triangle", proof_start));
const residual = s.slice(
  s.indexOf("fn far_residual_visibility"),
  s.indexOf("// Integrate the independently reconstructed RC geometry")
);
const neighbor = fs.readFileSync(
  path.resolve(__dirname, "../../assets/engine/shaders/gi/src_far_opaque_geometry.wgsl"),
  "utf8"
);
const emitterCommon = fs.readFileSync(path.resolve(__dirname,"../../assets/engine/shaders/gi/rtgi_emissive_common.wgsl"),"utf8");
const identity = emitterCommon.slice(emitterCommon.indexOf("fn rtgi_far_identity_before"));
const source = `
const INVALID_IDX=0xffffffffu;
struct MeshDirectoryEntry{first_vertex:u32,first_index:u32,primitive_count:u32};
const blas_directory=array<MeshDirectoryEntry,3>(MeshDirectoryEntry(0u,0u,2u),MeshDirectoryEntry(0u,6u,2u),MeshDirectoryEntry(0u,12u,2u));
const index_buffer=array<u32,18>(0u,1u,2u,0u,2u,3u,0u,1u,2u,4u,5u,6u,0u,1u,2u,0u,2u,7u);
const vertex_buffer=array<vec3<f32>,8>(vec3<f32>(-1,-1,0),vec3<f32>(1,-1,0),vec3<f32>(1,1,0),vec3<f32>(-1,1,0),vec3<f32>(3,0,0),vec3<f32>(4,0,0),vec3<f32>(4,1,0),vec3<f32>(0,0,1));
fn vertex_position(v:vec3<f32>)->vec3<f32>{return v;}
${neighbor}
fn safe_normalize(v:vec3<f32>)->vec3<f32>{return v/max(length(v),1e-9);}
struct EmitterTriangle{v0:vec3<f32>,v1:vec3<f32>,v2:vec3<f32>,v3:vec3<f32>,quad:bool};
${helpers}
${contour}
${residual}
${identity}
fn add_triangle(a:vec3<f32>,b:vec3<f32>,c:vec3<f32>){
 let i=angular_count*4u;angular_count++;
 let ab=cross(a,b);let bc=cross(b,c);let ca=cross(c,a);let det=dot(ab,c);
 let orient=select(-1.0,1.0,det>0.0);let pn=cross(b-a,c-a);let plane=pn*select(-1.0,1.0,dot(pn,a)>0.0);
 angular_planes[i]=angular_plane(ab*orient,0.0);angular_planes[i+1u]=angular_plane(bc*orient,0.0);angular_planes[i+2u]=angular_plane(ca*orient,0.0);angular_planes[i+3u]=angular_plane(plane,dot(plane,a)/0.9999);
}
fn strip(lo:f32,hi:f32,reverse:bool){
 let a=vec3<f32>(lo*.5,-.5,2.0);let b=vec3<f32>(hi*.5,-.5,2.0);let c=vec3<f32>(hi*.5,.5,2.0);let d=vec3<f32>(lo*.5,.5,2.0);
 if reverse{add_triangle(a,b,d);add_triangle(b,c,d);}else{add_triangle(a,b,c);add_triangle(a,c,d);}
}
fn half_at(lo:f32,hi:f32,z:f32,receiver_x:f32,reverse:bool){
 let scale=z/4.0;
 let a=vec3<f32>(lo*scale-receiver_x,-scale,z);let b=vec3<f32>(hi*scale-receiver_x,-scale,z);
 let c=vec3<f32>(hi*scale-receiver_x,scale,z);let d=vec3<f32>(lo*scale-receiver_x,scale,z);
 if reverse{add_triangle(a,b,d);add_triangle(b,c,d);}else{add_triangle(a,b,c);add_triangle(a,c,d);}
}
fn span(q:EmitterTriangle,n:vec3<f32>,lo:f32,hi:f32)->f32{far_polygon_begin(q,n);far_clip(vec3<f32>(1.0,0.0,0.0),lo);far_clip(vec3<f32>(-1.0,0.0,0.0),-hi);return far_integral(n);}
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
angular_count=0u;strip(-1.0,-0.7,false);strip(-0.3,0.1,false);strip(0.6,1.0,false);result[7]=result[0]-angular_union_prepared(q,n,63u);
result[8]=span(q,n,-0.7,-0.3)+span(q,n,0.1,0.6);
angular_count=0u;strip(0.6,1.0,true);strip(-0.3,0.1,true);strip(-1.0,-0.7,true);result[9]=result[0]-angular_union_prepared(q,n,63u);
angular_count=0u;strip(-0.5,0.4,false);strip(-0.1,0.7,true);strip(-0.5,0.4,true);result[10]=result[0]-angular_union_prepared(q,n,63u);
result[11]=span(q,n,-1.0,-0.5)+span(q,n,0.7,1.0);
angular_count=0u;strip(-1.0,1.0,true);result[12]=result[0]-angular_union_prepared(q,n,3u);
angular_count=0u;add_triangle(vec3<f32>(-2.0,-2.0,5.0),vec3<f32>(2.0,-2.0,5.0),vec3<f32>(2.0,2.0,5.0));result[13]=result[0]-angular_union_prepared(q,n,1u);
// Conservative witness reuse must not reject an unblocked ray or one that
// terminates before the blocker. A boundary ray is deliberately unresolved.
angular_count=0u;add_triangle(vec3<f32>(-1.0,-1.0,2.0),vec3<f32>(1.0,-1.0,2.0),vec3<f32>(0.0,1.0,2.0));
result[14]=f32(angular_proves_hit(vec3<f32>(0.0,0.0,4.0),4.0,0u));
result[15]=f32(angular_proves_hit(vec3<f32>(3.0,0.0,4.0),5.0,0u));
result[16]=f32(angular_proves_hit(vec3<f32>(0.0,0.0,1.0),1.0,0u));
result[17]=f32(angular_proves_hit(vec3<f32>(0.0,2.0,4.0),sqrt(20.0),0u));
// Same-direction transmittance must compose before averaging. The same
// average half coverage in two intervals gives different union visibility.
angular_count=0u;half_at(-1.0,0.0,2.0,0.0,false);half_at(-1.0,0.0,3.0,0.0,true);
result[18]=result[0]-angular_union_prepared(q,n,15u);
angular_count=0u;half_at(-1.0,0.0,2.0,0.0,false);half_at(0.0,1.0,3.0,0.0,true);
result[19]=result[0]-angular_union_prepared(q,n,15u);
// Repartition/reorder the same actual geometry, leaving the receiver and
// emitter unchanged. A behind-emitter blocker contributes no coverage.
angular_count=0u;half_at(0.0,1.0,3.0,0.0,false);half_at(-1.0,0.0,2.0,0.0,true);half_at(-1.0,1.0,5.0,0.0,false);
result[20]=result[0]-angular_union_prepared(q,n,63u);
// Actual triangle reprojection at a moved receiver, not reuse of the
// neighboring probe's angular mask. Expected projected edge moves to -0.5.
let shift=vec3<f32>(0.25,0.0,0.0);
let shifted=EmitterTriangle(a-shift,b-shift,c-shift,d-shift,true);
angular_count=0u;half_at(-1.0,0.0,2.0,0.25,false);
far_polygon_begin(shifted,n);let shifted_total=far_integral(n);
result[21]=shifted_total-angular_union_prepared(shifted,n,3u);
far_polygon_begin(shifted,n);far_clip(vec3<f32>(1.0,0.0,0.0),-0.5);result[22]=far_integral(n);
result[23]=f32(all(src_far_neighbor(7u,0u,0u,vec3<u32>(0u,1u,2u))==vec4<u32>(7u,0u,2u,3u)));
result[24]=f32(src_far_neighbor(7u,1u,0u,vec3<u32>(0u,1u,2u)).x==INVALID_IDX);
result[25]=f32(src_far_neighbor(7u,2u,0u,vec3<u32>(0u,1u,2u)).x==INVALID_IDX);
// Nearly coincident rectangles with different triangulations and depths.

angular_count=0u;let q26=EmitterTriangle(vec3<f32>(-6.6878398615,-6.6878398615,88.6584478468),vec3<f32>(6.6878398615,-6.6878398615,88.6584478468),vec3<f32>(6.6878398615,6.6878398615,88.6584478468),vec3<f32>(-6.6878398615,6.6878398615,88.6584478468),true);
add_triangle(vec3<f32>(-0.2769760037,0.0677457894,4.3453776324),vec3<f32>(-0.2533930019,0.0677457894,4.3453776324),vec3<f32>(-0.2533930019,0.3040864741,4.3453776324));
add_triangle(vec3<f32>(-0.2769760037,0.0677457894,4.3453776324),vec3<f32>(-0.2533930019,0.3040864741,4.3453776324),vec3<f32>(-0.2769760037,0.3040864741,4.3453776324));
add_triangle(vec3<f32>(-0.9353690319,0.2287833167,14.6747113934),vec3<f32>(-0.8557272208,0.2287833167,14.6747113934),vec3<f32>(-0.9353690319,1.0269259944,14.6747113934));
add_triangle(vec3<f32>(-0.8557272208,0.2287833167,14.6747113934),vec3<f32>(-0.8557272208,1.0269259944,14.6747113934),vec3<f32>(-0.9353690319,1.0269259944,14.6747113934));
add_triangle(vec3<f32>(-3.3656470121,-2.6679747306,79.7730321257),vec3<f32>(2.8173422031,-2.6679747306,79.7730321257),vec3<f32>(2.8173422031,-2.2901077172,79.7730321257));
add_triangle(vec3<f32>(-3.3656470121,-2.6679747306,79.7730321257),vec3<f32>(2.8173422031,-2.2901077172,79.7730321257),vec3<f32>(-3.3656470121,-2.2901077172,79.7730321257));
add_triangle(vec3<f32>(-2.1737340199,0.5316783696,34.1031275373),vec3<f32>(-1.9886513450,0.5316783696,34.1031275373),vec3<f32>(-2.1737340199,2.3865129077,34.1031275373));
add_triangle(vec3<f32>(-1.9886513450,0.5316783696,34.1031275373),vec3<f32>(-1.9886513450,2.3865129077,34.1031275373),vec3<f32>(-2.1737340199,2.3865129077,34.1031275373));
far_polygon_begin(q26,n);let measure26=far_integral(n);result[26]=angular_union_prepared(q26,n,(1u<<angular_count)-1u)/measure26;


angular_count=0u;let q27=EmitterTriangle(vec3<f32>(-5.8611305033,-5.8611305033,38.3646867126),vec3<f32>(5.8611305033,-5.8611305033,38.3646867126),vec3<f32>(5.8611305033,5.8611305033,38.3646867126),vec3<f32>(-5.8611305033,5.8611305033,38.3646867126),true);
add_triangle(vec3<f32>(2.4375133619,0.5930749863,23.3668780040),vec3<f32>(2.7736163300,0.5930749863,23.3668780040),vec3<f32>(2.7736163300,2.8815745312,23.3668780040));
add_triangle(vec3<f32>(2.4375133619,0.5930749863,23.3668780040),vec3<f32>(2.7736163300,2.8815745312,23.3668780040),vec3<f32>(2.4375133619,2.8815745312,23.3668780040));
add_triangle(vec3<f32>(3.2976159175,0.8023501824,31.6122231769),vec3<f32>(3.7523177411,0.8023501824,31.6122231769),vec3<f32>(3.2976159175,3.8983803127,31.6122231769));
add_triangle(vec3<f32>(3.7523177411,0.8023501824,31.6122231769),vec3<f32>(3.7523177411,3.8983803127,31.6122231769),vec3<f32>(3.2976159175,3.8983803127,31.6122231769));
add_triangle(vec3<f32>(-1.1128410633,0.1276683296,7.5893104257),vec3<f32>(-0.9618882395,0.1276683296,7.5893104257),vec3<f32>(-0.9618882395,0.4930461364,7.5893104257));
add_triangle(vec3<f32>(-1.1128410633,0.1276683296,7.5893104257),vec3<f32>(-0.9618882395,0.4930461364,7.5893104257),vec3<f32>(-1.1128410633,0.4930461364,7.5893104257));
add_triangle(vec3<f32>(2.5242488333,0.6141775194,24.1983079685),vec3<f32>(2.8723108693,0.6141775194,24.1983079685),vec3<f32>(2.5242488333,2.9841054473,24.1983079685));
add_triangle(vec3<f32>(2.8723108693,0.6141775194,24.1983079685),vec3<f32>(2.8723108693,2.9841054473,24.1983079685),vec3<f32>(2.5242488333,2.9841054473,24.1983079685));
far_polygon_begin(q27,n);let measure27=far_integral(n);result[27]=angular_union_prepared(q27,n,(1u<<angular_count)-1u)/measure27;
result[28]=f32(angular_prepare_geometry(vec3<f32>(-1,-1,0.00005),vec3<f32>(1,-1,0.00005),vec3<f32>(0,1,0.00005),0u));
result[29]=f32(angular_prepare_geometry(vec3<f32>(-1,-1,0.0002),vec3<f32>(1,-1,0.0002),vec3<f32>(0,1,0.0002),0u));
// Unresolved angular visibility must come from measured residual mass.
result[30]=far_residual_visibility(0.5,0.0,1.0);
result[31]=far_residual_visibility(0.5,0.25,1.0);
result[32]=far_residual_visibility(0.5,1.0,1.0);
result[33]=far_residual_visibility(0.5,0.0,0.0);
let idA=vec4<u32>(7u,20u,30u,40u);let idB=vec4<u32>(7u,20u,30u,41u);
let idC=vec4<u32>(7u,19u,31u,40u);let idD=vec4<u32>(8u,0u,0u,0u);
result[34]=f32(rtgi_far_identity_before(idA,idB));result[35]=f32(rtgi_far_identity_before(idB,idA));
result[36]=f32(rtgi_far_identity_before(idC,idA));result[37]=f32(rtgi_far_identity_before(idA,idD));
result[38]=f32(rtgi_far_identity_before(idA,idA));
result[39]=f32(select(idB.w,idA.w,rtgi_far_identity_before(idA,idB)));
result[40]=f32(select(idA.w,idB.w,rtgi_far_identity_before(idB,idA)));
}`;
const server = http.createServer((q, r) => r.end("<html>test</html>"));
app
  .whenReady()
  .then(async () => {
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const w = new BrowserWindow({ show: false });
    await w.loadURL("http://127.0.0.1:" + server.address().port);
    const result = await w.webContents.executeJavaScript(
      `(async()=>{const adapter=await navigator.gpu.requestAdapter(),d=await adapter.requestDevice();const m=d.createShaderModule({code:${JSON.stringify(source)}});const p=await d.createComputePipelineAsync({layout:'auto',compute:{module:m,entryPoint:'cs'}});const o=d.createBuffer({size:164,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),r=d.createBuffer({size:164,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});const e=d.createCommandEncoder(),pass=e.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,d.createBindGroup({layout:p.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:o}}]}));pass.dispatchWorkgroups(1);pass.end();e.copyBufferToBuffer(o,0,r,0,164);d.queue.submit([e.finish()]);await r.mapAsync(GPUMapMode.READ);return Array.from(new Float32Array(r.getMappedRange()))})()`
    );
    console.log(JSON.stringify(result));
    if (
      ![1, 2, 5].every((k) => Math.abs(result[k] - result[0]) < 1e-5) ||
      Math.abs(result[3] - result[0] * 0.5) > 1e-5 ||
      result[4] !== 0 ||
      !(result[6] > 0 && result[6] < result[3]) ||
      ![7, 9].every((k) => Math.abs(result[k] - result[8]) < 1e-5) ||
      Math.abs(result[10] - result[11]) > 1e-5 ||
      Math.abs(result[12]) > 1e-5 ||
      Math.abs(result[13] - result[0]) > 1e-5 ||
      result[14] !== 1 ||
      ![15, 16, 17].every((k) => result[k] === 0) ||
      Math.abs(result[18] - result[0] * 0.5) > 1e-5 ||
      Math.abs(result[19]) > 1e-5 ||
      Math.abs(result[20]) > 1e-5 ||
      Math.abs(result[21] - result[22]) > 1e-5 ||
      ![23, 24, 25].every((k) => result[k] === 1) ||
      Math.abs(result[26] - 0.0291217716215) > 1e-5 ||
      Math.abs(result[27] - 0.0251445888063) > 1e-5 ||
      result[28] !== 0 ||
      result[29] !== 1 ||
      result[30] !== 0 ||
      result[31] !== 0.125 ||
      result[32] !== 0.5 ||
      result[33] !== 0.5 ||
      JSON.stringify(result.slice(34)) !== JSON.stringify([1,0,1,1,0,40,40])
    )
      throw Error("polygon invariants");
    app.exit(0);
  })
  .catch((e) => {
    console.error(e);
    app.exit(1);
  });
