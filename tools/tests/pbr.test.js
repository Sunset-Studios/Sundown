import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { WgslExec, WgslParser } from "wgsl_reflect/wgsl_reflect.module.js";

const lighting = readFileSync(
  new URL("../../assets/engine/shaders/lighting_common.wgsl", import.meta.url),
  "utf8"
);

function run_shader(expressions) {
  const source = `
    const PI = 3.14159265359;
    fn safe_normalize(v: vec3<f32>) -> vec3<f32> { return normalize(v); }
    ${lighting}
    @group(0) @binding(0) var<storage, read_write> result: array<f32>;
    @compute @workgroup_size(1) fn cs() {
      ${expressions.map((expr, index) => `result[${index}] = ${expr};`).join("\n")}
    }
  `;
  const result = new Float32Array(expressions.length);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups("cs", 1, { 0: { 0: result } });
  return result;
}

test("point lights follow inverse square, cap near the emitter and vanish at finite range", () => {
  const values = run_shader([
    "compute_distance_attenuation(0.0, 10.0)",
    "compute_distance_attenuation(1.0, 0.0)",
    "compute_distance_attenuation(4.0, 0.0)",
    "compute_distance_attenuation(100.0, 10.0)",
    "compute_distance_attenuation(101.0, 10.0)",
  ]);
  assert.deepEqual([...values], [100, 1, 0.25, 0, 0]);
});

test("polished highlights retain GGX peak and sampling density", () => {
  const axis = "vec3<f32>(0.0,0.0,1.0)";
  const [peak, pdf] = run_shader([
    "d_ggx(1.0, alpha_from_roughness(0.1))",
    `ggx_pdf(${axis}, ${axis}, ${axis}, 0.1)`,
  ]);
  assert.ok(Math.abs(peak - 10000 / Math.PI) < 0.01);
  assert.equal(peak, 4 * pdf);
});

test("unit-Fresnel compensation agrees with a normal-incidence white furnace", () => {
  const alphas = [0.1, 0.25, 0.5, 0.75, 1];
  const energy = run_shader(alphas.map((alpha) => `ggx_albedo(1.0, ${alpha})`));
  for (const [index, alpha] of alphas.entries()) {
    const a2 = alpha * alpha;
    let sum = 0;
    const count = 16384;
    for (let i = 0; i < count; i++) {
      const nl = (i + 0.5) / count;
      const nh2 = 0.5 * (1 + nl);
      const d = a2 / (Math.PI * (1 - nh2 + a2 * nh2) ** 2);
      const visibility = 0.5 / (nl + Math.sqrt(nl * nl * (1 - a2) + a2));
      sum += (2 * Math.PI * nl * d * visibility) / count;
    }
    assert.ok(Math.abs(sum / energy[index] - 1) < 0.04, `alpha ${alpha}: ${sum / energy[index]}`);
  }
});

test("spot cone depends on angle, not distance", () => {
  const spot = `Light(vec4<f32>(0.0), vec4<f32>(0.0,0.0,1.0,0.1), vec4<f32>(1.0),
    2.0,1.0,0.0,0.0,0.6,0.0,1.0,0.0,0.0,0.0,0.0,0.0)`;
  const [near, far, outside] = run_shader([
    `get_light_attenuation(${spot}, vec3<f32>(0.4,0.0,1.0))`,
    `get_light_attenuation(${spot}, vec3<f32>(4.0,0.0,10.0))`,
    `get_light_attenuation(${spot}, vec3<f32>(10.0,0.0,10.0))`,
  ]);
  assert.ok(near > 0 && near < 0.8);
  assert.ok(Math.abs(near - 100 * far) < 1e-5);
  assert.equal(outside, 0);
});

test("specular AA preserves local detail but rejects silhouette and depth jumps", () => {
  const [detail, edge, depth, distant] = run_shader([
    "specular_variance(vec3<f32>(0.2, 0.0, 0.0), 0.0, 0.1)",
    "specular_variance(vec3<f32>(1.0, 0.0, 0.0), 0.0, 0.1)",
    "specular_variance(vec3<f32>(0.2, 0.0, 0.0), 0.004, 0.1)",
    "specular_variance(vec3<f32>(0.2, 0.0, 0.0), 0.00004, 0.001)",
  ]);
  assert.ok(Math.abs(detail - 0.04) < 1e-6);
  assert.deepEqual([edge, depth, distant], [0, 0, 0]);
});

test("subsurface tags leave the BRDF intact and metals have no scattering lobe", () => {
  const axis = "vec3<f32>(0.0, 0.0, 1.0)";
  const lobes = (metal, tag) =>
    `evaluate_lobes(prepare_surface(vec3<f32>(0.6), vec4<f32>(0.5, 0.4, ${metal}, 1.0), 1.0, ${tag}u), ${axis}, ${axis}, ${axis})`;
  const [diffuse, specular, tagged_diffuse, tagged_specular, metallic, highlight] = run_shader([
    `${lobes(0, 0)}.diffuse.x`,
    `${lobes(0, 0)}.specular.x`,
    `${lobes(0, 56)}.diffuse.x`,
    `${lobes(0, 56)}.specular.x`,
    `${lobes(1, 56)}.diffuse.x`,
    `${lobes(1, 56)}.specular.x`,
  ]);
  assert.ok(Math.abs(diffuse - (0.6 * 0.96) / Math.PI) < 1e-6);
  assert.ok(specular > 0 && highlight > specular);
  assert.equal(tagged_diffuse, diffuse);
  assert.equal(tagged_specular, specular);
  assert.equal(metallic, 0);
});
