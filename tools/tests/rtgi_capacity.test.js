import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {WgslParser,WgslExec} from 'wgsl_reflect/wgsl_reflect.module.js';

const read=(name)=>readFileSync(new URL(`../../assets/engine/shaders/gi/${name}.wgsl`,import.meta.url),'utf8').replace(/^#include.*$/gm,'');
const common=read('src_common');
const exec=(source,entry,groups,bindings)=>new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(entry,groups,bindings);

test('Capacity planner ignores empty startup and never oscillates after initial topology choice',()=>{
    const source=`${common}
      struct TestFrame {resolution:vec2<f32>}; var<private> frame_info:TestFrame;
      ${read('src_capacity_check')}`;
    const ctl=new Uint32Array(12),counter=new Uint32Array(12);
    const check=(mode,admitted,attempts,planes,samples)=>{
        ctl[0]=mode;ctl[1]=1;counter[0]=admitted;counter[7]=attempts;counter[2]=planes;counter[3]=samples;
        exec(source,'cs',1,{1:{0:ctl,1:counter}});
        return [ctl[0],ctl[1],ctl[2],ctl[8]];
    };
    assert.deepEqual(check(0,0,0,0,0),[0,0,0,0]);
    assert.deepEqual(check(0,12000,12000,950,1000),[0,0,1,0]);
    assert.deepEqual(check(0,13000,13000,250,1000),[0,0,1,0]);
    assert.deepEqual(check(0,65536,65537,950,1000),[1,1,1,4096]);
    assert.deepEqual(check(1,65536,90000,950,1000),[2,1,1,4096]);
    assert.deepEqual(check(2,65536,300000,950,1000),[4,1,1,4096]);
    assert.deepEqual(check(4,1000,1000,950,1000),[4,0,1,0]);
    assert.deepEqual(check(4,40000,40000,950,1000),[5,1,1,4096]);
    ctl.fill(0);assert.deepEqual(check(0,15000,15000,200,1000),[1,1,1,4096]);
});

test('Optional world parent halo admits only complete deterministic priority buckets',()=>{
    const source=`${common}\n${read('src_world_halo_budget')}`;
    const stage=new Uint32Array([0,32,0,0]),counter=new Uint32Array(12),budget=new Uint32Array(17);
    counter[2]=16384-16;budget.set([5,7,6,1]);
    exec(source,'cs',1,{1:{0:stage,1:counter,2:budget}});
    assert.equal(budget[16],2);assert.equal(5+7,12);
    counter[2]=16384-19;exec(source,'cs',1,{1:{0:stage,1:counter,2:budget}});assert.equal(budget[16],16);
    counter[2]=16384;exec(source,'cs',1,{1:{0:stage,1:counter,2:budget}});assert.equal(budget[16],0);
});

test('Late parent clearing leaves native interval evidence and inactive storage untouched',()=>{
    const source=`struct SrcStageParams {level:u32,dirs:u32,debug_metric:u32,debug_next:u32};
      struct SrcCounter {probe_count:u32}; fn src_max_probes(level:u32)->u32 {return 8u;}
      ${read('src_world_clear_new')}`;
    const stage=new Uint32Array([1,128,0,0]);const after=new Uint32Array([4]);const before=new Uint32Array([2]);
    const data=new Uint32Array(6*128*4).fill(0xdeadbeef);
    exec(source,'cs',[4,1,1],{1:{0:stage,1:after,2:data,3:before}});
    for(let i=0;i<data.length;i++)assert.equal(data[i],i>=2*128*4&&i<4*128*4?0:0xdeadbeef);
});

test('Parent publication keeps dense counts bounded and never publishes a rejected slot',()=>{
    const smaller=common.replace('const SRC_MAX_PROBES_1: u32 = 16384u;','const SRC_MAX_PROBES_1: u32 = 3u;').replace('const SRC_PROBE_OFFSET_1: u32 = 65536u;','const SRC_PROBE_OFFSET_1: u32 = 0u;');
    const source=`const INVALID_IDX=0xffffffffu; fn hash(x:u32)->u32{return x;} ${smaller}
      @group(1) @binding(0) var<storage,read_write> hashmaps:array<SrcHashEntryAtomic>;
      @group(1) @binding(1) var<storage,read_write> probes:array<SrcProbe>;
      @group(1) @binding(2) var<storage,read_write> dst_counter:SrcCounterAtomic;
      @group(1) @binding(3) var<storage,read_write> ranges:SrcRayRanges;
      ${read('src_insert_parent')}
      @compute @workgroup_size(1) fn check(){for(var i=0u;i<4u;i++){let ok=src_publish_parent(1u,i,vec3<i32>(i32(i),0,0),1u);}}`;
    const hashes=new Uint32Array(8),probes=new Uint32Array(12),counter=new Uint32Array(12),ranges=new Uint32Array(352256+88064+3);
    exec(source,'check',1,{1:{0:hashes,1:probes,2:counter,3:ranges}});
    assert.deepEqual([counter[0],counter[2],counter[3]],[3,4,1]);
    assert.deepEqual([hashes[1],hashes[3],hashes[5],hashes[7]],[1,2,3,0]);
});

test('Mandatory upper-chain overflow advances only the next frame’s policy',()=>{
    const source=`${common}\n${read('src_capacity_upper_pressure')}`;
    const ctl=new Uint32Array(12),c1=new Uint32Array(12),c2=new Uint32Array(12),c3=new Uint32Array(12);
    ctl[0]=5;c2[2]=4096;
    const run=()=>exec(source,'cs',1,{1:{0:ctl,1:c1,2:c2,3:c3}});
    run();assert.equal(ctl[0],5);c2[2]=4546;run();assert.equal(ctl[0],6);c2[2]=1024;run();assert.equal(ctl[0],6);
});
