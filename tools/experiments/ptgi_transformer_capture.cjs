const { app, BrowserWindow } = require("electron"),
  fs = require("node:fs"),
  path = require("node:path"),
  zlib = require("node:zlib");
const [port, scene, out, mode = "interval", countArg = "120"] = process.argv.slice(2),
  count = +countArg;
app.commandLine.appendSwitch("enable-unsafe-webgpu");
app.commandLine.appendSwitch("force-device-scale-factor", "1");
app.commandLine.appendSwitch("disable-background-timer-throttling");
async function prepare(scene, mode, count, strategy) {
  const resource = (s) =>
    performance.getEntriesByType("resource").find((e) => e.name.includes(s)).name;
  const { Renderer } = await import(resource("/renderer/renderer.js"));
  const { SharedViewBuffer, SharedFrameInfoBuffer } = await import(
    resource("/core/shared_data.js")
  );
  const { default: SimulationCore } = await import(resource("/core/simulation_core.js"));
  const { are_engine_assets_ready } = await import(resource("/utility/asset_readiness.js"));
  const raf = () => new Promise(requestAnimationFrame);
  console.log("WALK: imported");
  while (!Renderer.get()?.get_frame_number()) await raf();
  const r = Renderer.get(),
    d = r.device;
  console.log("WALK: renderer ready", r.get_frame_number());
  while (!are_engine_assets_ready()) await raf();
  console.log("WALK: assets ready");
  r.set_taa_enabled(true);
  r.set_sss_enabled(!new URLSearchParams(location.search).has("noSSS"));
  r.set_gi_enabled(true);
  r.set_gi_strategy_type(strategy);
  r.set_shadows_enabled(true);
  r.set_reflection_enabled(true);
  r.set_ao_enabled(true);
  r.set_debug_draw_type(0);
  let f = r.get_frame_number();
  while (r.get_frame_number() < f + 24) await raf();
  await d.queue.onSubmittedWorkDone();
  const camera = () => SharedViewBuffer.get_view_data(SharedFrameInfoBuffer.get_view_index());
  let budget = 0,
    i = -120,
    audit_index = 1000;
  const oldUpdate = SimulationCore.update,
    oldRender = r.render,
    oldSet = SharedFrameInfoBuffer.set_frame_index;
  const fixed = {
    SciFiCityScene: [[-25, 50, -28], [-22, 49, -30], 34, 100, 5],
    GITestScene: [[0, -1.75, 5.0], [0, -1.75, 5.0], 0, 180, 0],
    ShadowTestScene: [[203, 14, 169], [203, 14, 141], 2, 190, 7],
    SponzaScene: [[4.5, 7.5, -0.6], [-4.5, 7.5, -0.6], -11, -90, 10],
    BackroomsScene: [[28.364, 1.766, -31.43], [-16.9, 1.766, -31.43], -0.46, 268.24, 0],
  };
  const initial = camera(),
    p0 = Array.from(initial.view_position).slice(0, 3),
    q0 = Array.from(initial.view_rotation),
    dir = Array.from(initial.forward).slice(0, 3);
  const speed =
    {
      SolarECSTestScene: 5,
      RenderingScene: 9,
      BVHScene: 16,
      VoxelTerrainScene: 18,
      ObjectPaintingScene: 2,
      GLTFModelScene: 4,
      TexturesScene: 9,
      GITestScene: 7,
      SSSTestScene: 3,
      UI3DTestScene: 2,
      OfficeTestScene: 2.5,
      LivingRoomScene: 8,
      CityScene: 15,
      SciFiCityScene: 18,
      MLScene: 2,
    }[scene] || 5;
  const n = Math.hypot(dir[0], dir[2]) || 1,
    forward = [dir[0] / n, 0, dir[2] / n],
    right = [forward[2], 0, -forward[0]];
  const start = fixed[scene]?.[0] || p0,
    end = fixed[scene]?.[1] || p0.map((x, k) => x + forward[k] * speed + right[k] * speed * 0.45);
  function quatEuler(pitch, yaw) {
    const x = (pitch * Math.PI) / 360,
      y = (yaw * Math.PI) / 360,
      sx = Math.sin(x),
      cx = Math.cos(x),
      sy = Math.sin(y),
      cy = Math.cos(y);
    return [sx * cy, cx * sy, -sx * sy, cx * cy];
  }
  function mul(a, b) {
    return [
      a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
      a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
      a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
      a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ];
  }
  function pose(idx) {
    const t = Math.max(
        0,
        Math.min(1, new URLSearchParams(location.search).has("fixed") ? 0 : idx / count)
      ),
      v = camera();
    v.view_position = (
      scene === "GITestScene"
        ? [0.3 * Math.sin(t * Math.PI * 2), -1.75, 5.0 + 0.25 * Math.cos(t * Math.PI * 2)]
        : start.map((x, k) => x + t * (end[k] - x))
    ).concat(1);
    const sway = Math.sin(t * Math.PI * 2);
    let f = fixed[scene];
    v.view_rotation = f
      ? quatEuler(f[2], f[3] + sway * f[4])
      : mul(quatEuler(-2 * Math.sin(t * Math.PI * 2), sway * 9), q0);
  }
  SharedFrameInfoBuffer.set_time(0);
  SharedFrameInfoBuffer.set_frame_index = function () {
    return oldSet.call(this, audit_index++);
  };
  SimulationCore.update = function () {
    if (budget > 0) {
      pose(i);
      i++;
      return oldUpdate.call(this, 1 / 60);
    }
  };
  const { RenderPassFlags } = await import(resource("/renderer/renderer_types.js"));
  const add = r.render_graph.add_pass;
  if (mode === "native") {
    r.render_graph.add_pass = function (name, ...args) {
      let result = add.call(this, name, ...args);
      if (name === "rtgi_emissive_bin") {
        const h = r.render_strategy.gi.radiance_cache.ray_work;
        add.call(
          this,
          "audit_clear_far_count",
          RenderPassFlags.GraphLocal,
          { inputs: [h], outputs: [h] },
          (g, f, e) => {
            const b = g.get_physical_buffer(h).buffer;
            e.clearBuffer(b, b.size - (8192 + 2 + 2048 + 4096 + 17) * 32, 4);
          }
        );
      }
      return result;
    };
  }
  r.render = function (...args) {
    if (budget <= 0) return;
    budget--;
    return oldRender.apply(this, args);
  };
  const step = async (n) => {
    budget += n;
    while (budget > 0) await raf();
    await d.queue.onSubmittedWorkDone();
  };
  r.render_strategy.gi.set_accumulation(mode === "native" ? "interval" : mode);
  const { CVarSystem } = await import(resource("/core/cvar_system.js"));
  CVarSystem.set(
    "renderer.gi.ptgi.transformer",
    {
      off: 0,
      adaptive: 4,
    }[mode] ?? 0
  );
  r.render_strategy.gi.set_accumulation("denoised");
  r.render_strategy.gi.reset();
  r.render_strategy.taa.reset_history();
  console.log("WALK: start warmup");
  await step(120);
  console.log("WALK: warmup done");
  console.log(
    "WALK: panel candidates",
    Array.from(document.querySelectorAll("body *"))
      .filter((e) => e.textContent?.trim() === "Scene settings")
      .map((e) => e.outerHTML.slice(0, 1000))
  );
  const graph = () => r.render_graph;
  const tex = (h) => graph().get_physical_image(h).image;
  const depthFmt = tex(r.render_strategy.gi.frame.depth).format;
  const depthDecl = depthFmt.startsWith("depth") ? "texture_depth_2d" : "texture_2d<f32>";
  const depthExpr = depthFmt.startsWith("depth")
    ? "textureLoad(depth_tex,p,0)"
    : "textureLoad(depth_tex,p,0).r";
  const shader = `
 struct CaptureView { view:mat4x4<f32>,projection:mat4x4<f32>,camera:vec4<f32>, }
 @group(0) @binding(0) var gi_tex:texture_2d<f32>;
 @group(0) @binding(1) var taa_tex:texture_2d<f32>;
 @group(0) @binding(2) var normal_tex:texture_2d<f32>;
 @group(0) @binding(3) var motion_tex:texture_2d<f32>;
 @group(0) @binding(4) var depth_tex:${depthDecl};
 @group(0) @binding(5) var<uniform> v:CaptureView;
 @group(0) @binding(6) var<storage,read_write> out:array<vec4<f32>>;
 @group(0) @binding(7) var raw_tex:texture_2d<f32>;
 @compute @workgroup_size(8,8) fn cs(@builtin(global_invocation_id) id:vec3<u32>){
  let sz=textureDimensions(gi_tex);let p=vec2<i32>(id.xy*4u);if any(vec2<u32>(p)>=sz){return;}
  let idx=(id.y*((sz.x+3u)/4u)+id.x)*5u;let dep=${depthExpr};let norm=textureLoad(normal_tex,p,0);let motion=textureLoad(motion_tex,p,0);
  let uv=(vec2<f32>(p)+.5)/vec2<f32>(sz);
  let ndc=vec2<f32>(uv.x*2.0-1.0,1.0-uv.y*2.0);
  let camera_ray=vec3<f32>((ndc+v.projection[2].xy)/vec2<f32>(v.projection[0].x,v.projection[1].y),-1.0);
  let ray=(vec4<f32>(camera_ray,0.0)*v.view).xyz;
  let pos=v.camera.xyz+ray*(v.projection[3].z/(dep+v.projection[2].z)+motion.z);
  out[idx]=textureLoad(gi_tex,p,0);out[idx+1u]=textureLoad(taa_tex,p,0);out[idx+2u]=vec4<f32>(pos,select(0.0,1.0,dep<1.0&&norm.w>0.0));out[idx+3u]=norm;out[idx+4u]=textureLoad(raw_tex,p,0);
 }`;
  const module = d.createShaderModule({ code: shader });
  const ci = await module.getCompilationInfo();
  if (ci.messages.some((x) => x.type === "error")) throw Error(JSON.stringify(ci.messages));
  const pipeline = d.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "cs" },
  });
  async function get(n) {
    if (n > 1) await step(n - 1);
    const s = r.render_strategy;
    await step(1);
    const stats = [];
    const f = s.gi.frame,
      v = camera(),
      gi = tex(s.gi.final_gi_texture_indirect_diffuse),
      taa = tex(s.gi.frame.next_moments),
      raw = tex(s.gi.frame.output),
      norm = tex(f.normal),
      mot = tex(f.motion),
      depth = tex(f.depth);
    const w = Math.ceil(gi.width / 4),
      h = Math.ceil(gi.height / 4),
      size = w * h * 80;
    const uniform = d.createBuffer({
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const values = new Float32Array(36);
    values.set(v.view_matrix, 0);
    values.set(v.projection_matrix, 16);
    values.set(v.view_position, 32);
    d.queue.writeBuffer(uniform, 0, values);
    const buf = d.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }),
      read = d.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder(),
      pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      d.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [gi, taa, norm, mot, depth]
          .map((t, binding) => ({ binding, resource: t.createView() }))
          .concat([
            { binding: 5, resource: { buffer: uniform } },
            { binding: 6, resource: { buffer: buf } },
            { binding: 7, resource: raw.createView() },
          ]),
      })
    );
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    enc.copyBufferToBuffer(buf, 0, read, 0, size);
    let weightRead = null;
    if (s.gi.transformer !== 0 && s.gi.transformer_model != null && i % 10 === 1) {
      const weightBuf = graph().get_physical_buffer(s.gi.transformer_model).buffer;
      weightRead = d.createBuffer({
        size: s.gi.transformer_word_count * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      enc.copyBufferToBuffer(weightBuf, 0, weightRead, 0, s.gi.transformer_word_count * 4);
    }
    d.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const arr = new Uint8Array(read.getMappedRange()).toBase64();
    read.destroy();
    buf.destroy();
    uniform.destroy();
    let weights = null;
    if (weightRead) {
      await weightRead.mapAsync(GPUMapMode.READ);
      weights = Array.from(new Float32Array(weightRead.getMappedRange()));
      weightRead.destroy();
    }
    const budget = [],
      parentBudget = [];
    return {
      i: i - 1,
      frame: SharedFrameInfoBuffer.get_frame_index(),
      pos: Array.from(v.view_position),
      VP: Array.from(v.view_projection_matrix),
      P: Array.from(v.projection_matrix),
      V: Array.from(v.view_matrix),
      J: Array.from(v.projection_jitter),
      w,
      h,
      full: [gi.width, gi.height],
      stats,
      primary_samples: s.gi.primary_sample_count,
      budget,
      parentBudget,
      weights,
      data: arr,
    };
  }
  window.__walk = { get, step };
  return { scene, start, end, count, mode, strategy, render: r.render_resolution, depthFmt };
}
async function main() {
  fs.mkdirSync(out, { recursive: true });
  const w = new BrowserWindow({
      width: 1242,
      height: 820,
      useContentSize: true,
      show: false,
      webPreferences: { backgroundThrottling: false },
    }),
    wc = w.webContents,
    errors = [];
  wc.on("console-message", (e) => {
    if (e.message.includes("WALK:")) console.log(e.message);
    if (e.level === "error" || e.message.includes("webgpu-validation")) {
      errors.push(e.message);
      console.error(e.message);
    }
  });
  wc.on("render-process-gone", (_, e) => console.error("renderer gone", e));
  await wc.loadURL(
    "http://127.0.0.1:" +
      port +
      "/?scene=" +
      scene +
      (process.env.STATIC ? "&fixed" : "") +
      (process.env.NO_SSS ? "&noSSS" : "") +
      (scene === "BackroomsScene"
        ? "&backrooms_replay"
        : scene === "ShadowTestScene"
          ? "&shadow_replay"
          : "")
  );
  await new Promise((r) => setTimeout(r, 1000));
  const cfg = await wc.executeJavaScript(
    "(" +
      prepare.toString() +
      ")(" +
      [scene, mode, count, process.env.GI_STRATEGY || "ptgi"].map(JSON.stringify).join(",") +
      ")"
  );
  console.log(JSON.stringify(cfg));
  wc.sendInputEvent({ type: "keyDown", keyCode: "H" });
  wc.sendInputEvent({ type: "keyUp", keyCode: "H" });
  const frames = new Set(Array.from({ length: count + 1 }, (_, i) => i));
  let previous = -1,
    rows = [];
  for (const idx of [...frames].sort((a, b) => a - b)) {
    const v = await wc.executeJavaScript("window.__walk.get(" + (idx - previous) + ")");
    previous = idx;
    const raw = Buffer.from(v.data, "base64");
    delete v.data;
    let bad = 0;
    let a = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
    for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i]) && i % 20 < 8) bad++;
    v.nonfinite = bad;
    fs.writeFileSync(path.join(out, "f" + idx + ".bin.gz"), zlib.gzipSync(raw, { level: 1 }));
    rows.push(v);
    if (idx % 20 === 0 || idx === count || idx === count + 24) {
      fs.writeFileSync(
        path.join(out, "f" + idx + ".png"),
        (await wc.capturePage({ stayHidden: true })).toPNG()
      );
      console.log(
        "frame",
        idx,
        "stats",
        v.stats,
        "budget",
        v.budget,
        "parentBudget",
        v.parentBudget
      );
    }
  }
  fs.writeFileSync(path.join(out, "meta.json"), JSON.stringify({ cfg, rows, errors }, null, 2));
  console.log(
    JSON.stringify({
      scene,
      rows: rows.length,
      errors: errors.length,
      nonfinite: rows.reduce((s, x) => s + x.nonfinite, 0),
    })
  );
  if (errors.length) throw Error("validation errors");
}
setTimeout(() => app.exit(2), 360000);
app
  .whenReady()
  .then(main)
  .then(() => app.exit(0))
  .catch((e) => {
    console.error(e);
    app.exit(1);
  });
