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
    counter = new Uint32Array(12);
  const check = (mode, admitted, attempts, planes, samples) => {
    ctl[0] = mode;
    ctl[1] = 1;
    counter[0] = admitted;
    counter[7] = attempts;
    counter[2] = planes;
    counter[3] = samples;
    exec(source, "cs", 1, { 1: { 0: ctl, 1: counter } });
    return [ctl[0], ctl[1], ctl[2], ctl[8]];
  };
  assert.deepEqual(check(0, 0, 0, 0, 0), [0, 0, 0, 0]);
  assert.deepEqual(check(0, 12000, 12000, 950, 1000), [0, 0, 1, 0]);
  assert.deepEqual(check(0, 13000, 13000, 250, 1000), [0, 0, 1, 0]);
  assert.deepEqual(check(0, 65536, 65537, 950, 1000), [1, 1, 1, 4096]);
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
