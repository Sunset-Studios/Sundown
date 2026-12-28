import assert from "node:assert/strict";
import test from "node:test";

// Reference mirrors the shader's signed 32-cell row traversal. The row table
// intentionally collides all blocks; OR may add false positives but never
// drop an occupied cell or change the original enumeration order.
function traverse(first, last, mask) {
  const out = [];
  let x = first;
  while (x <= last) {
    const block = x >> 5;
    const remaining = (mask & (0xffffffff << (x & 31))) >>> 0;
    if (!remaining) {
      x = (block + 1) * 32;
      continue;
    }
    const bit = 31 - Math.clz32((remaining & -remaining) >>> 0);
    const candidate = block * 32 + bit;
    if (candidate > last) break;
    out.push(candidate);
    x = candidate + 1;
  }
  return out;
}
test("emissive row traversal preserves signed ordered candidate cells even with hash collisions", () => {
  for (const mask of [0, 1, 0x80000000, 0x80000013, 0xffffffff, 0x12abcdef]) {
    for (let first = -67; first <= 72; first++) {
      for (const span of [1, 3, 7, 33, 65]) {
        const last = first + span - 1;
        const expected = Array.from({ length: span }, (_, j) => first + j).filter(
          (x) => ((mask >>> (x & 31)) & 1) !== 0
        );
        assert.deepEqual(traverse(first, last, mask), expected);
      }
    }
  }
});

test("conservative emitter bucket rejection cannot discard a supported centroid or near emitter", () => {
  let state = 23;
  const rnd = () => ((state = (Math.imul(state, 1664525) + 1013904223) | 0) >>> 0) / 4294967296;
  const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
  for (let i = 0; i < 10000; i++) {
    const width = i % 2 ? 6 : 32,
      lo = Array.from({ length: 3 }, () => Math.floor(rnd() * 8 - 4) * width),
      hi = lo.map((x) => x + width);
    const position = lo.map((x) => x + (rnd() * 5 - 2) * width),
      normal = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
    const len = Math.hypot(...normal);
    for (let k = 0; k < 3; k++) normal[k] /= len;
    const radius = 0.01 + rnd() * width * 2,
      center = lo.map((x) => x + rnd() * width),
      r = rnd() * radius;
    const delta = center.map((x, k) => x - position[k]);
    const nearest = position.map((x, k) => Math.min(hi[k], Math.max(lo[k], x)) - x);
    const far = position.map((x, k) => (normal[k] >= 0 ? hi[k] : lo[k]) - x);
    if (Math.max(...nearest.map(Math.abs)) > width + 0.0001)
      assert.ok(Math.max(...delta.map(Math.abs)) >= width);
    if (dot(normal, far) + radius < -0.0001) assert.ok(dot(normal, delta) + r <= 0);
    if (dot(nearest, nearest) > 16 * radius * radius + 0.0001)
      assert.ok(dot(delta, delta) >= 16 * r * r);
  }
});
