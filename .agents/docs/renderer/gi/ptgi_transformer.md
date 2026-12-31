# Quarter-sampled PTGI attention reconstruction (research)

This is an opt-in experiment, not the default GI pipeline. The opt-in mode leaves
the normal full-rate PTGI estimator, eight-frame chronological history and
five-wavelet reconstruction unchanged when `off`.

## Reusable ML primitives

The generic ML path adds masked, scaled dot-product cross-attention to Tensor
and MLOps, including additive score bias, batched windows and multiple heads.
The gradient tape computes Q/K/V and optional bias VJPs on CPU and WebGPU;
the existing resident GPU arena and Adam optimizer handle trainable parameters.
`MultiheadAttention` uses trainable Q/K/V/output projections and presents
shape-preserving self-attention as a layer. See [GPU ML](../../ml/gpu.md).
The general tape materializes a quadratic probability matrix per window (and
a score-gradient matrix during backward); bounded windows are recommended.

The renderer uses a specialized fused attention dispatch with the exact same
scaled-dot-product helper (`ml/attention_common.wgsl`). This avoids staging
full-screen Q/K/V matrices or dispatching one generic training tape per
window. It is a small attention reconstruction block, rather than a full
multi-layer transformer with a feed-forward backbone.

## Sample budget and reconstruction

- Compact one primary sample per 2×2 G-buffer tile. At 1280×720 this is
  230,400 scheduled primary samples vs 921,600, and one wavefront batch vs
  four. Inactive/sky lanes are still rejected by the normal preparation
  shader. This is not a claim that all renderer visibility or cache rays
  were cut by 75%.
- The 2×2 phase is rotated, and the adaptive model scrambles its starting phase
  by tile. The four phases cover each valid receiver at least once (odd
  edge extents are clamped). Source proposals traverse the compact logical
  tile dimensions while using actual receiver positions and the usual MIS.
  Raw observations are kept in one half-resolution texture, with exactly one
  initialized value per tile. The receiver observation phase used for cache
  allocation remains the original full-rate PTGI checker phase.
- Attention is geometry masked using normal compatibility and world-space
  tangent-plane separation. Query/key features encode normals and
  reflectance; values are actual traced irradiance, not guessed triangle hits.
  The adaptive model uses two learned 4×4 query projections, three
  learned relative-position/geometry biases per head and one mix logit
  (39 parameters). Output is a positive normalized mixture of observed
  radiance. Geometry rejection remains nonlearned.
- One held-out actual observation per 8×8 group provides self-supervision
  without any additional rays. The fused shader accumulates the attention
  score gradient from its weighted value moments; the update shader reduces
  gradients and updates persistent Adam state on GPU. The renderer's
  deliberately robust normalized residual is not a high-spp teaching signal.
  The renderer never reads these weights to the CPU; the audit harness can
  take optional diagnostic snapshots.
- `adaptive` uses attention before the existing finite temporal window and
  five wavelets. Earlier frozen, geometry-only, reduced-filter and
  temporal-first controls were evaluated but are not included as renderer
  modes in this PR.

## Validation methodology

Native Electron WebGPU on the local Apple Silicon desktop. Fixed light
clock, identical poses, 120 warm-up frames, 61 captured moving frames
(828×547 internal) across Backrooms, SciFiCity, Shadow and Sponza, plus
121-frame matched sweeps on Backrooms and SciFiCity for the trained
adaptive profile. Quality error uses the baseline's independent raw
radiance observations from other geometry-matched frames (9–30 frames
away), **not** a high-spp path-traced ground-truth oracle. Adjacent motion
RMS measures world-matched irradiance jumps rather than comparing unrelated
screen pixels. The comparison excludes unmatched/uncovered receivers and
reports coverage separately. Direct inspection of screenshots confirmed
mottling in sparse temporal-first variants.

Timing is a separate 1280×720 capture-free GPU timestamp test: 40 paired
moving samples per variant and 120 warm-up frames each. Timing excludes
the final screenshot capture and any diagnostic model readback, with two
windows interleaved in opposite order on alternating frames.

## Measured adaptive profile

| Scene | Full-rate GPU ms | Quarter-rate adaptive GPU ms | GPU time reduction | Relative lighting RMSE change | Motion RMS change |
| --- | ---: | ---: | ---: | ---: | ---: |
| BackroomsScene | 28.29 | 18.20 | 35.7% | +0.9% | +43.6% |
| SciFiCityScene | 25.11 | 16.88 | 32.8% | +1.7% | +88.8% |
| ShadowTestScene | 29.39 | 19.48 | 33.7% | +2.3% | +42.3% |
| SponzaScene | 35.66 | 23.83 | 33.2% | +3.5% | +32.5% |

Backrooms and SciFiCity quality/motion entries use the longer 121-frame sweeps. Shadow and Sponza use 61 frames. The full-rate target is a relative proxy, not a correctness proof.

The trained adaptive model reduced Backrooms 61-frame flicker regression relative to the frozen control (+29.6% vs +75.2%), and the plain quarter geometric control (+79.5%). Nevertheless no tested profile met the no-quality-regression bar across all scenes. Rejected half-history and sparse chronological-token variants introduced major boiling, up to ~24× baseline RMS in the larger tests.

| Performance controls | Backrooms GPU ms (baseline → profile) | SciFiCity GPU ms (baseline → profile) |
| --- | ---: | ---: |
| quarter | 28.29 → 17.25 | 25.02 → 16.35 |
| adaptive_fast | 28.30 → 17.02 | 25.06 → 16.27 |
| half_fast | 28.36 → 13.09 | 25.02 → 14.34 |

The fastest half profile is not a visual-quality candidate. The adaptive profile is the best general learned compromise of tested variants, not a replacement for the baseline. Model snapshots from the long sweeps confirmed 241 resident optimizer updates; coefficients moved by L1 1.28 (Backrooms) and 1.90 (SciFiCity) from the first captured frame to the last.

## Verification and reproduction

- CPU example 37, app initialization 16, renderer/smoke 167: 220
  automated tests passed. The native tape audit passed 61 CPU/GPU comparisons
  across 41 operation types, no uncaptured WebGPU errors. The resident
  two-head layer's 24 training steps reduced loss 0.08544875 → 0.00277544
  and matched CPU parameters and optimizer state.
- Live mode switching through raw sparse output, full-resolution reconstruction, and back to default full-rate PTGI passed without validation errors.
- 61-frame scene captures and the longer comparison sweeps had no WebGPU
  validation errors or nonfinite GI/RGB outputs. Initial discovery captures
  before the independent cache observation phase fix are not used as final
  results.
- Shader cook and final native shader execution pass. The new WGSL files
  pass formatting checks; the existing nested-preprocessor shader formatter
  refuses the directives in surface_cache_prepare and rtgi_emissive_prepare,
  and formatting the preexisting compound conditions in proposal_sample
  breaks its reflection parser. Their edited lines retain the original style
  and parser-compatible conditions.

From the research checkout:

```bash
node tools/shader_preprocessor.js
./node_modules/.bin/vite --host 127.0.0.1 --port 5293
# In a separate shell:
./node_modules/.bin/electron tools/experiments/ptgi_transformer_capture.cjs 5293 BackroomsScene /tmp/run-denoised-BackroomsScene denoised 120
./node_modules/.bin/electron tools/experiments/ptgi_transformer_capture.cjs 5293 BackroomsScene /tmp/run-adaptive-BackroomsScene adaptive 120
python3 tools/experiments/ptgi_transformer_compare.py /tmp run adaptive BackroomsScene
./node_modules/.bin/electron tools/experiments/ptgi_transformer_timing.cjs 5293 BackroomsScene /tmp/timing-adaptive-BackroomsScene adaptive 40
npm run test:ml:gpu
```

Numerical comparison requires NumPy. For the next investigation, train
a more expressive bounded-window transformer against independently
converged path-traced teachers across scenes and motion, with held-out
geometry and light-change validation. Spend part of the demonstrated GPU
headroom on a principled adaptive primary sampling budget for thin geometry,
disocclusions and high-variance regions rather than extending the temporal
window. No claim of equal visual quality or dynamic-light correctness is
made by this research pass.
