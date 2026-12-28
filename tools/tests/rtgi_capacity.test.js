import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { WgslParser, WgslExec } from "wgsl_reflect/wgsl_reflect.module.js";

const read = (name) =>
  readFileSync(
    new URL(`../../assets/engine/shaders/gi/${name}.wgsl`, import.meta.url),
    "utf8"
  ).replace(/^#include.*$/gm, "");
const common = read("src_common");
const exec = (source, entry, groups, bindings) =>
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(entry, groups, bindings);

test("Capacity planner ignores empty startup and never oscillates after initial topology choice", () => {
  const source = `${common}
      struct TestFrame {resolution:vec2<f32>}; var<private> frame_info:TestFrame;
      ${read("src_capacity_check")}`;
  const ctl = new Uint32Array(12),
    counter = new Uint32Array(12),
    halo = new Uint32Array(12);
  const check = (mode, admitted, attempts, planes, samples) => {
    ctl[0] = mode;
    ctl[1] = 1;
    counter[0] = admitted;
    counter[7] = attempts;
    counter[2] = planes;
    counter[3] = samples;
    halo[0] = admitted;
    exec(source, "cs", 1, { 1: { 0: ctl, 1: counter, 2: halo } });
    return [ctl[0], ctl[1], ctl[2], ctl[8]];
  };
  assert.deepEqual(check(0, 0, 0, 0, 0), [0, 0, 0, 0]);
  assert.deepEqual(check(0, 12000, 12000, 950, 1000), [0, 0, 1, 0]);
  assert.deepEqual(check(0, 13000, 13000, 250, 1000), [0, 0, 1, 0]);
  assert.deepEqual(check(0, 65536, 65537, 950, 1000), [1, 1, 1, 4096]);
  assert.deepEqual(check(1, 65536, 90000, 950, 1000), [1, 1, 1, 4096]);
  assert.equal(ctl[3], 1, "disable optional refinement before increasing native LOD");
  assert.deepEqual(check(1, 65536, 90000, 950, 1000), [2, 1, 1, 4096]);
  assert.deepEqual(check(2, 65536, 300000, 950, 1000), [4, 1, 1, 4096]);
  assert.deepEqual(check(4, 1000, 1000, 950, 1000), [4, 0, 1, 0]);
  assert.deepEqual(check(4, 40000, 40000, 950, 1000), [4, 0, 1, 0]);
  ctl.fill(0);
  assert.deepEqual(check(0, 15000, 15000, 200, 1000), [1, 1, 1, 4096]);
});

test("Optional world parent halo admits only complete deterministic priority buckets", () => {
  const source = `${common}\n${read("src_world_halo_budget")}`;
  const stage = new Uint32Array([0, 32, 0, 0]),
    counter = new Uint32Array(12),
    budget = new Uint32Array(17);
  counter[2] = 16384 - 16;
  budget.set([5, 7, 6, 1]);
  exec(source, "cs", 1, { 1: { 0: stage, 1: counter, 2: budget } });
  assert.equal(budget[16], 2);
  assert.equal(5 + 7, 12);
  counter[2] = 16384 - 19;
  exec(source, "cs", 1, { 1: { 0: stage, 1: counter, 2: budget } });
  assert.equal(budget[16], 16);
  counter[2] = 16384;
  exec(source, "cs", 1, { 1: { 0: stage, 1: counter, 2: budget } });
  assert.equal(budget[16], 0);
});

test("Late parent clearing leaves native interval evidence and inactive storage untouched", () => {
  const source = `struct SrcStageParams {level:u32,dirs:u32,debug_metric:u32,debug_next:u32};
      struct SrcCounter {probe_count:u32}; fn src_max_probes(level:u32)->u32 {return 8u;}
      ${read("src_world_clear_new")}`;
  const stage = new Uint32Array([1, 128, 0, 0]);
  const after = new Uint32Array([4]);
  const before = new Uint32Array([2]);
  const data = new Uint32Array(6 * 128 * 4).fill(0xdeadbeef);
  exec(source, "cs", [4, 1, 1], { 1: { 0: stage, 1: after, 2: data, 3: before } });
  for (let i = 0; i < data.length; i++)
    assert.equal(data[i], i >= 2 * 128 * 4 && i < 4 * 128 * 4 ? 0 : 0xdeadbeef);
});

test("Parent publication keeps dense counts bounded and never publishes a rejected slot", () => {
  const smaller = common
    .replace("const SRC_MAX_PROBES_1: u32 = 16384u;", "const SRC_MAX_PROBES_1: u32 = 3u;")
    .replace("const SRC_PROBE_OFFSET_1: u32 = 65536u;", "const SRC_PROBE_OFFSET_1: u32 = 0u;");
  const source = `const INVALID_IDX=0xffffffffu; fn hash(x:u32)->u32{return x;} ${smaller}
      @group(1) @binding(0) var<storage,read_write> hashmaps:array<SrcHashEntryAtomic>;
      @group(1) @binding(1) var<storage,read_write> probes:array<SrcProbe>;
      @group(1) @binding(2) var<storage,read_write> dst_counter:SrcCounterAtomic;
      @group(1) @binding(3) var<storage,read_write> ranges:SrcRayRanges;
      ${read("src_insert_parent")}
      @compute @workgroup_size(1) fn check(){for(var i=0u;i<4u;i++){let ok=src_publish_parent(1u,i,vec3<i32>(i32(i),0,0),1u);}}`;
  const hashes = new Uint32Array(8),
    probes = new Uint32Array(12),
    counter = new Uint32Array(12),
    ranges = new Uint32Array(352256 + 88064 + 3);
  exec(source, "check", 1, { 1: { 0: hashes, 1: probes, 2: counter, 3: ranges } });
  assert.deepEqual([counter[0], counter[2], counter[3]], [3, 4, 1]);
  assert.deepEqual([hashes[1], hashes[3], hashes[5], hashes[7]], [1, 2, 3, 0]);
});

test("Only world-owned mandatory overflow changes the next frame policy", () => {
  const source = `${common}\n${read("src_capacity_upper_pressure")}`;
  const ctl = new Uint32Array(12),
    c1 = new Uint32Array(12),
    c2 = new Uint32Array(12),
    c3 = new Uint32Array(12);
  ctl[0] = 5;
  c2[2] = 4096;
  const run = () => exec(source, "cs", 1, { 1: { 0: ctl, 1: c1, 2: c2, 3: c3 } });
  run();
  assert.equal(ctl[0], 5);
  c2[2] = 4546;
  run();
  assert.equal(ctl[0], 5);
  ctl[0] = 1;
  run();
  assert.equal(ctl[0], 1);
  assert.equal(ctl[3], 1);
  run();
  assert.equal(ctl[0], 2);
  c2[2] = 1024;
  run();
  assert.equal(ctl[0], 2);
});

test("Native parents budget independently, preserving priority groups and leaf resolution", () => {
  const source = `${common}
${read("src_native_parent_budget")}`;
  const ctl = new Uint32Array([2]),
    stage = new Uint32Array([1, 128, 0, 0]),
    budget = new Uint32Array(65);
  budget.set([1800, 2100, 300, 1]);
  exec(source, "cs", 1, { 1: { 0: stage, 1: ctl, 2: budget } });
  assert.equal(budget[64], 2);
  budget[2] = 195;
  exec(source, "cs", 1, { 1: { 0: stage, 1: ctl, 2: budget } });
  assert.equal(budget[64], 64);
  ctl[0] = 1;
  budget[64] = 17;
  exec(source, "cs", 1, { 1: { 0: stage, 1: ctl, 2: budget } });
  assert.equal(budget[64], 17);
});

test("World dispatch uses compact packet cardinality and skips empty finalizers", () => {
  const source = `${common}
${read("src_world_packet_common")}
${read("src_world_dispatch")}`;
  const packets = new Uint32Array([16385]),
    stage = new Uint32Array([0, 32, 0, 0]),
    args = new Uint32Array(51),
    ctl = new Uint32Array([0]);
  exec(source, "cs", 1, { 1: { 0: packets, 1: stage, 2: args, 3: ctl } });
  assert.deepEqual([...args.slice(0, 12)], [2048, 1, 1, 4096, 1, 1, 8192, 1, 1, 1, 1, 1]);
  assert.deepEqual([...args.slice(12, 24)], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
  assert.deepEqual([...args.slice(24, 36)], [0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1]);
  assert.deepEqual([...args.slice(48)], [8193, 2, 1]);
});

test("Exact world Morton bins agree with the nested hemisphere stratification", () => {
  const hash = readFileSync(
    new URL("../../assets/engine/shaders/common.wgsl", import.meta.url),
    "utf8"
  ).match(/fn hash\(x: u32\)[\s\S]*?\n}/)[0];
  const source = `const PI=3.141592653589793; ${hash}
${common}
${read("src_world_packet_common")}
      @group(0) @binding(0) var<storage,read_write> out:array<u32>;
      @compute @workgroup_size(1) fn check(@builtin(global_invocation_id) id:vec3<u32>) {
        let ordinal=id.x;
        for(var n=0u;n<6u;n++){
          let key=((n/2u+1u)<<4u)|((n&1u)<<6u)|1281u;
          let normal=src_world_normal(key);
          for(var l=0u;l<4u;l++){
            if ordinal>=src_world_packet_rays(l){continue;}
            let bin=src_world_bin(key,ordinal,l);
            let exact=src_dir_index(src_encode_sphere(src_stratified_direction(src_world_direction_index(key,ordinal,l),normal)),l);
            if bin!=exact {out[l*6u+n]+=1u;}
          }
        }
      }`;
  const result = new Uint32Array(24);
  exec(source, "check", 1024, { 0: { 0: result } });
  assert.deepEqual([...result], Array(24).fill(0));
});

test("Refinement cannot consume the halo capacity or re-enable after pressure", () => {
  const source = `${common}
      struct TestFrame {resolution:vec2<f32>}; var<private> frame_info:TestFrame;
      ${read("src_capacity_check")}`;
  const capacity = new Uint32Array(12),
    counter = new Uint32Array(12),
    halo = new Uint32Array(12);
  capacity[0] = 1;
  capacity[2] = 1;
  counter[0] = 20000;
  counter[7] = 20000;
  halo[0] = 16385;
  const check = () => {
    capacity[1] = 1;
    exec(source, "cs", 1, { 1: { 0: capacity, 1: counter, 2: halo } });
    return [capacity[0], capacity[1], capacity[3]];
  };
  assert.deepEqual(check(), [1, 1, 1]);
  assert.deepEqual(check(), [1, 0, 1]);
  halo[0] = 10;
  assert.deepEqual(check(), [1, 0, 1]);
  counter[7] = 65537;
  assert.deepEqual(check(), [2, 1, 1]);
});

test("Emitter influence marks both hash bits for every supported cell and ignores weak or wide triangles", () => {
  const hashSource = readFileSync(
    new URL("../../assets/engine/shaders/common.wgsl", import.meta.url),
    "utf8"
  ).match(/fn hash\(x: u32\)[\s\S]*?\n}/)[0];
  const source = `
    ${hashSource}
    struct Light {position_radius:vec4<f32>,normal_area:vec4<f32>,radiance_weight:vec4<f32>,triangle:vec4<u32>}
    struct Header {light_count:u32,p0:u32,p1:u32,p2:u32}
    struct EmissiveLightsBuffer {header:Header,lights:array<Light>}
    ${read("src_emitter_influence_common")}
    ${read("src_emitter_influence").replace("@workgroup_size(128)", "@workgroup_size(1)")}
    @group(0) @binding(0) var<storage,read_write> pairs:array<vec2<u32>>;
    @compute @workgroup_size(1) fn expected_bits(@builtin(global_invocation_id) id:vec3<u32>) {
      let cell = select(vec3<i32>(-3,-1,1),vec3<i32>(1,2,-2),id.x>=27u);
      let i = id.x % 27u;
      let offset = vec3<i32>(i32(i%3u)-1,i32((i/3u)%3u)-1,i32(i/9u)-1);
      pairs[id.x] = src_emitter_influence_bits(cell+offset);
    }`;
  const records = new Uint32Array(4 + 4 * 16),
    floats = new Float32Array(records.buffer);
  records[0] = 4;
  const entries = [
    [-12.1, -0.2, 6.0, 0.5, 3.0],
    [8.0, 12.0, -6.1, 0.5, 2.0],
    [50.0, 60.0, 70.0, 3.0, 5.0],
    [20.0, 30.0, 40.0, 0.4, 0.2],
  ];
  for (const [i, [x, y, z, area, power]] of entries.entries()) {
    floats.set([x, y, z, 1, 0, -1, 0, area, 1, 1, 1, power], 4 + i * 16);
  }
  const expected = new Uint32Array(8192),
    actual = new Uint32Array(8192);
  // Execute the actual hash on the same WGSL interpreter as the producer.
  // This avoids differences in u32 multiply semantics between the interpreter and JS.
  const pairs = new Uint32Array(54 * 2);
  exec(source, "expected_bits", 54, { 0: { 0: pairs } });
  assert.ok(new Set(pairs).size > 1);
  for (const bit of pairs) expected[bit >>> 5] |= 1 << (bit & 31);
  // Use sequential workgroups: the CPU interpreter does not model contended atomic OR.
  exec(source, "cs", 4, { 1: { 0: records, 1: actual } });
  assert.deepEqual(actual, expected);
  actual.fill(0);
  records[0] = 0;
  // Use sequential workgroups: the CPU interpreter does not model contended atomic OR.
  exec(source, "cs", 4, { 1: { 0: records, 1: actual } });
  assert.equal(
    actual.some((x) => x !== 0),
    false
  );
});

test("Refinement policy is propagated to every receiver lookup and retains the native retry budget", () => {
  const renderer = readFileSync(
    new URL("../../engine/src/renderer/global_illumination/rtgi.js", import.meta.url),
    "utf8"
  );
  assert.match(renderer, /this\.capacity_runs = Array\.from\(\{ length: 4 \}/);
  assert.match(renderer, /this\.capacity_checks = Array\.from\(\{ length: 3 \}/);
  assert.match(
    renderer,
    /baseline_c0_counter\).buffer,\s*44,\s*g\.get_physical_buffer\(this\.radiance_cache.params\).buffer,\s*36,\s*4/
  );
  for (const name of ["src_capacity_begin", "src_capacity_clear"])
    assert.match(read(name), /counter\._pad4\s*=\s*capacity\._pad1/);
  for (const name of ["src_init_c0", "src_expand_c0", "src_world_anchor", "src_debug"])
    assert.match(read(name), /src_refinement_disabled\s*=\s*capacity\._pad1/);
  for (const name of ["src_shade", "surface_cache_prepare"])
    assert.match(read(name), /src_refinement_disabled\s*=\s*params\._pad0/);
  assert.match(read("src_deposit"), /src_refinement_disabled\s*=\s*baseline_counter\._pad4/);
  assert.match(read("src_shade"), /src_sample_emitter_footprint\(pixel,\s*size,\s*raster_position/);
});

test("Receiver-plane quadrature integrates the actual raster footprint and preserves measured support", () => {
  const shade = read("src_shade");
  const footprint = shade.slice(
    shade.indexOf("fn src_sample_emitter_footprint"),
    shade.indexOf("// Blend by measured cosine support")
  );
  const visibility = readFileSync(
    new URL(
      "../../assets/engine/shaders/visibility/visibility_position_correction.wgsl",
      import.meta.url
    ),
    "utf8"
  );
  const ray = visibility.slice(
    visibility.indexOf("fn visibility_camera_ray"),
    visibility.indexOf("// Perspective rays")
  );
  const source = `
    struct TestView {projection_matrix:mat4x4<f32>,projection_jitter:vec4<f32>,view_position:vec4<f32>,view_matrix:mat4x4<f32>}
    struct TestFrame {view_index:u32}
    var<private> view_buffer:array<TestView,1>;
    var<private> frame_info:TestFrame;
    fn coord_to_uv(p:vec2<i32>,size:vec2<u32>)->vec2<f32>{return (vec2<f32>(p)+0.5)/vec2<f32>(size);}
    fn src_sample_lod(p:vec3<f32>,oct:vec2<f32>,key:u32)->vec4<f32>{
      let support = select(1.0, f32(p.x >= -0.225), key == 1u);
      return vec4<f32>(p.x,p.y,dot(p.xy,p.xy),support);
    }
    ${ray}
    ${footprint}
    @group(0) @binding(0) var<storage,read_write> out:array<vec4<f32>>;
    @compute @workgroup_size(1) fn check(){
      view_buffer[0].projection_matrix=mat4x4<f32>(vec4<f32>(2,0,0,0),vec4<f32>(0,2,0,0),vec4<f32>(0.08,-0.06,-1,-1),vec4<f32>(0,0,-0.2,0));
      view_buffer[0].projection_jitter=vec4<f32>(-0.08,0.06,0,0);
      view_buffer[0].view_position=vec4<f32>(0,0,0,1);
      view_buffer[0].view_matrix=mat4x4<f32>(vec4<f32>(1,0,0,0),vec4<f32>(0,1,0,0),vec4<f32>(0,0,1,0),vec4<f32>(0,0,0,1));
      let p=vec3<f32>(-0.225,-0.925,-10.0);
      out[0]=src_sample_emitter_footprint(vec2<i32>(3,4),vec2<u32>(8),p,vec3<f32>(0,0,1),vec2<f32>(0),0u);
      out[1]=src_sample_emitter_footprint(vec2<i32>(3,4),vec2<u32>(8),p,vec3<f32>(0,0,1),vec2<f32>(0),1u);
    }`;
  const out = new Float32Array(8);
  exec(source, "check", 1, { 0: { 0: out } });
  const tolerance = 1e-5;
  assert.ok(Math.abs(out[0] + 0.225) < tolerance);
  assert.ok(Math.abs(out[1] + 0.925) < tolerance);
  assert.ok(Math.abs(out[2] - (0.225 ** 2 + 0.925 ** 2 + (2 * 1.25 ** 2) / 12)) < tolerance);
  assert.equal(out[3], 1);
  assert.ok(Math.abs(out[4] - (-0.225 + 1.25 / (2 * Math.sqrt(3)))) < tolerance);
  assert.ok(Math.abs(out[5] + 0.925) < tolerance);
  assert.equal(out[7], 0.5);
});

test("World packet packing retains geometric child witnesses on thin receiver planes", () => {
  const hashWgsl = readFileSync(
    new URL("../../assets/engine/shaders/common.wgsl", import.meta.url),
    "utf8"
  ).match(/fn hash\(x: u32\)[\s\S]*?\n}/)[0];
  const source = `const INVALID_IDX=0xffffffffu; ${hashWgsl}
${common}
${read("src_world_packet_common")}
// Use a deterministic tiny lookup for the CPU interpreter: its u32
// multiplication rounds large hash intermediates, whereas production uses
// exact shader u32. Keep the exact grid + signed plane key qualification.
fn src_lookup_local(level:u32,grid:vec3<i32>,key:u32)->u32 {
  for(var i=0u;i<16u;i++){
    let p=probes[src_probe_offset(level)+i];
    if all(p.grid==grid) && p.lod==key {return i;}
  }
  return INVALID_IDX;
}
// CPU fixture isolates child selection; refined texture eligibility is
// tested through the exact cooked GPU shader in rtgi_world_anchor_audit.
var<private> src_refinement_disabled: bool = false;
fn src_refinement_probe(p: SrcProbe, level: u32) -> bool { return false; }
${read("src_world_pack")
  .replace("@workgroup_size(64)", "@workgroup_size(1)")
  .replace(/^@group\(1\) @binding\(7\).*$/gm, "")}`;
  const stage = new Uint32Array(4);
  const counter = new Uint32Array(12);
  const capacity = new Uint32Array(12);
  const anchors = new Float32Array(88064 * 4);
  const probes = new Int32Array(88064 * 4);
  const hashes = new Uint32Array(2);
  const packets = new Uint32Array(2);
  const offsets = [0, 65536, 81920, 86016];
  const publish = (level, local, grid, key, anchor) => {
    const index = offsets[level] + local;
    probes.set([...grid, key], index * 4);
    anchors.set(anchor, index * 4);
  };
  const bindings = {
    1: { 0: counter, 1: stage, 2: anchors, 3: packets, 4: probes, 5: hashes, 6: capacity },
  };
  const run = (level, mode, key, grid, initial = [0, 0, 0, 0]) => {
    stage[0] = level;
    capacity[0] = mode;
    counter[0] = 1;
    packets.fill(0);
    const index = offsets[level];
    probes.set([...grid, key], index * 4);
    anchors.set(initial, index * 4);
    exec(source, "cs", 1, bindings);
    return [...anchors.slice(index * 4, index * 4 + 4)];
  };
  const approx = (actual, expected) => {
    actual.forEach((v, i) =>
      assert.ok(Math.abs(v - expected[i]) < 1e-5, `anchor mismatch ${actual} != ${expected}`)
    );
  };

  // Thin y=[0,.1] slab: L1 center at .15 misses; both L0 children
  // valid at .075. Equal-distance selection follows tangent index,
  // not publication or dense slot order.
  const key = (23 << 7) | (3 << 4) | 1;
  publish(0, 4, [0, 0, 11], key, [0.075, 0.075, 1.75, 1]);
  publish(0, 1, [1, 0, 11], key, [0.225, 0.075, 1.75, 1]);
  publish(0, 7, [0, 1, 11], key ^ 64, [0.15, 0.15, 1.75, 1]); // wrong facing
  publish(0, 8, [0, 1, 12], key + 128, [0.15, 0.15, 1.8, 1]); // wrong layer
  publish(0, 9, [2, 0, 11], key, [0.3, 0.15, 1.75, 1]); // other parent
  approx(run(1, 1, key, [0, 0, 5]), [0.075, 0.075, 1.75, 1]);
  assert.equal(packets[0], 1);
  // Exact parent witness retained even with valid children.
  approx(run(1, 1, key, [0, 0, 5], [0.15, 0.15, 1.75, 1]), [0.15, 0.15, 1.75, 1]);
  // Native capacity modes, unsupported camera LOD, C0 and missing
  // containing children must not manufacture a transport origin.
  approx(run(1, 2, key, [0, 0, 5]), [0, 0, 0, 0]);
  assert.equal(packets[0], 0);
  approx(run(1, 1, key + 1, [0, 0, 2]), [0, 0, 0, 0]);
  approx(run(0, 1, key, [0, 0, 11]), [0, 0, 0, 0]);
  approx(run(1, 1, key, [4, 0, 5]), [0, 0, 0, 0]);

  // A nearer valid witness beats the fixed-order tie.
  anchors.set([0.16, 0.075, 1.75, 1], 1 * 4);
  approx(run(1, 1, key, [0, 0, 5]), [0.16, 0.075, 1.75, 1]);

  // The next hierarchy level can inherit an already-validated child;
  // it never requires the coarse lattice center to be on the slab.
  publish(1, 0, [0, 0, 5], key, [0.075, 0.075, 1.75, 1]);
  approx(run(2, 1, key, [0, 0, 2]), [0.075, 0.075, 1.75, 1]);
});

test("Buried world anchor repairs stay on the original tangent footprint", () => {
  const source = `
    ${read("src_anchor_common")}
    @group(0) @binding(0) var<storage,read_write> result:array<vec2<f32>>;
    @compute @workgroup_size(1) fn cs() {
      result[0] = src_anchor_slab_exits(24.075,24.075,0.15,0.1,0.045);
      result[1] = src_anchor_slab_exits(-35.925,-35.925,0.15,0.1,0.045);
      result[2] = src_anchor_slab_exits(0.075,0.075,0.15,0.045,0.1);
      result[3] = src_anchor_slab_exits(0.075,0.075,0.15,0.03,0.03);
      result[4] = src_anchor_slab_exits(0.075,0.075,0.15,0.09,0.09);
      result[5] = src_anchor_slab_exits(0.075,0.075,0.15,0.0731,0.09);
      result[6] = src_anchor_slab_exits(0.075,0.075,0.15,0.072,0.09);
    }`;
  const result = new Float32Array(14);
  exec(source, "cs", 1, { 0: { 0: result } });
  const expected = [24.122, 1, -35.878, 1, 0.028, 1, 0, 0, 0, 0, 0, 0, 0.001, 1];
  result.forEach((v, i) =>
    assert.ok(Math.abs(v - expected[i]) < 1e-5, `slab exit ${i}: ${v} != ${expected[i]}`)
  );
});
