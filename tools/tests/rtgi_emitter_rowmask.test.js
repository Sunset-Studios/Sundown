import assert from "node:assert/strict";
import test from "node:test";

// Reference mirrors the shader's signed 32-cell row traversal. The row table
// intentionally collides all blocks; OR may add false positives but never
// drop an occupied cell or change the original enumeration order.
function traverse(first,last,mask){
  const out=[];
  let x=first;
  while(x<=last){
    const block=x>>5;
    const remaining=(mask & (0xffffffff<<(x&31)))>>>0;
    if(!remaining){x=(block+1)*32;continue;}
    const bit=31-Math.clz32((remaining&-remaining)>>>0);
    const candidate=block*32+bit;
    if(candidate>last)break;
    out.push(candidate);x=candidate+1;
  }
  return out;
}
test("emissive row traversal preserves signed ordered candidate cells even with hash collisions",()=>{
  for(const mask of [0,1,0x80000000,0x80000013,0xffffffff,0x12abcdef]){
    for(let first=-67;first<=72;first++){
      for(const span of [1,3,7,33,65]){
        const last=first+span-1;
        const expected=Array.from({length:span},(_,j)=>first+j).filter(x=>((mask >>> (x&31))&1)!==0);
        assert.deepEqual(traverse(first,last,mask),expected);
      }
    }
  }
});
