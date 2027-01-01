# Online PTGI reconstruction

PTGI defaults to `hit_distance` (9) at ¼ spp. For online learning use
`online_full` (7) at 1 spp or `online` (6) at ¼ spp. Select `off` for full-rate tracing and the
eight-frame temporal estimator. No mode schedules à-trous passes.

## Reusable ML primitives

The generic ML path adds masked, scaled dot-product cross-attention to Tensor
and MLOps, including additive score bias, batched windows and multiple heads.
The gradient tape computes Q/K/V and optional bias VJPs on CPU and WebGPU;
the existing resident GPU arena and Adam optimizer handle trainable parameters.
`MultiheadAttention` uses trainable Q/K/V/output projections and presents
shape-preserving self-attention as a layer. See [GPU ML](../../ml/gpu.md).
The general tape materializes a quadratic probability matrix per window (and
a score-gradient matrix during backward); bounded windows are recommended.

The adaptive variant uses a specialized fused attention dispatch with the exact same
scaled-dot-product helper (`ml/attention_common.wgsl`). This avoids staging
full-screen Q/K/V matrices or dispatching one generic training tape per
window. It is a small attention reconstruction block, rather than a full
multi-layer transformer with a feed-forward backbone.

## Sample budget and reconstruction

- At 1 spp each pixel has its own observation. The trace writes into the
  context texture. Once the model has consumed the observations, the context
  pass can overwrite them. The full-resolution raw texture carries the skip
  connection separately. Raw debug mode writes directly to the raw texture.
  The capture and timing tools accept `online_full`. Its timing control is
  `online` when no shader override is supplied.
- At ¼ spp compact one primary sample per 2×2 G-buffer tile. At 1280×720 this is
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
- `adaptive` uses attention before the finite temporal window. Earlier frozen, geometry-only, reduced-filter and
  temporal-first controls were evaluated but are not included as renderer
  modes in this PR.

## Variance-guided comparison

Select `renderer.gi.ptgi.transformer=variance` (8) with denoised accumulation.
This experimental quarter-rate filter replaces inference and Adam with a
single `ptgi_variance` compute pass. It uses the same scrambled primary
sample phases and four-frame window as `online`. No model, training
buffer or extra rays are required. The history uniform's fourth component
selects sparse online (0), full online (1), variance (2) or hit distance (3)
in the context and temporal passes.

- Each workgroup loads 64 sparse anchors for 8×8 output pixels, including a
  two-tile border. A 5×5 geometry-masked gather estimates irradiance,
  luminance and its second moment. The normalized standard error uses
  the inverse effective sample count, sum of squared weights divided by
  squared total weight. Clamp roundoff before taking the square root.
- Combine that estimate with the previous log-luminance variance. High
  variance increases persistence and spatial support. Surface boundaries
  and previously resolved contact shadows narrow the filter. The context
  pass uses the same directional probes as full-rate reconstruction.
  Restore a local dark deficit only with enough history and low temporal
  variance. The existing tiled contact resolve and lighting response follow.
- This is a variance-guided alternative inspired by SVGF. It shares the
  engine's context and resolve passes and has no wavelet cascade. Sparse
  observations can still miss small contacts and flicker on reveals.
- Pass `variance` to `ptgi_transformer_capture.cjs` or
  `ptgi_transformer_timing.cjs` in the commands below. Timing compares
  against `online` at the same ray count. Mode changes reset history.

## Hit-distance reconstruction

The default `renderer.gi.ptgi.transformer=hit_distance` (9) runs an
NRD-inspired filter using the variance path at ¼ spp. It needs no SDK or
training. The capture and timing scripts accept `hit_distance` and the timing
control is `variance`.

- Primary sampling mode 4 keeps the scrambled 2×2 lattice. Sparse alpha holds
  the distance to a non-emissive hit, 65504 for emission or a miss and zero
  for an invalid sample. Raw and reference tracing keep their original alpha.
- `ptgi_blue_noise.wgsl` maps each 8×8 group of ray tiles to all 64 UV
  strata once per frame. Four packed permutations separate nearby directions
  in space and time. A shared R2 shift advances each group every four frames
  and the sampler jitters within each stratum. Apply this before the existing
  guide warp on reliable receiver planes. Independent R2 samples remain
  at depth discontinuities and wherever the plane test fails. Keep the guide PDF, emitter sequence and cache visits unchanged.
- The context pass reads contact metadata from moments.x only for layout 3.
  Reuse the larger of reprojected shadow and mature short-hit attenuation
  as an occlusion estimate. Downweight disagreement during both two-sample
  pooling and the wider same-plane gather. Fade in the wider visibility
  test as history matures. This is a screen-space visibility
  estimate and cannot verify an off-screen blocker. The scalar occupies
  existing padding in the workgroup key. No extra texture or rays are needed.
- For a newly visible receiver, bias the existing gather toward donors
  with three or four observations, low log-luminance variance and valid
  reprojected light. Read donor age before two-sample pooling. Store its
  reliability in the alignment gap after the workgroup key's position.
  The repair weight also requires matching contact visibility even while
  the base gather is wide. Missing or unreliable donors receive no boost.
  The boost fades to zero by observation four. Keep the receiver's own
  shadow and chronological samples independent of borrowed radiance.
- The geometry-matched 5×5 gather measures how much darker nearby hits are
  than the other samples. The reach is 3.5% of camera distance clamped to
  0.08–0.60 world units. Sparse support and fast motion lower confidence.
  Partially compensate radiance for this loss and narrow the filter around
  supported contacts before applying visibility separately in the resolve.
- Track the weighted fraction of hits inside the reach (a two-bin distance
  distribution) separately from confidence in their darkening. The latter
  uses the supported light deficit divided by the short-hit fraction.
  Reproject both with the validated bilinear footprint. The wider fallback
  cannot import contact evidence. Mature history weights are 0.68 and 0.78.
  An unsupported bin releases fast enough to decay through quantization.
- `ptgi_contact.wgsl` packs 16 short-hit levels (0–0.60), 14 confidence levels
  and 64 previous-shadow levels in the 14,336 normal binary16 codes between
  zero and one. Zero stays invalid and legacy codes start at one. Read with
  texture loads and decode each tap before interpolating. The product of
  the two estimates and the prior shadow determine the reconstruction width.
- In this mode only, the temporal pass copies packed alpha into moments.x
  in place of unused mean log luminance. It still computes variance in f32
  and preserves moments.yzw. A missing estimate clears contact state. This
  reuses existing textures and adds no extra ray or dispatch.
- The resolve fades in short-hit evidence as history matures, combines it
  with screen-space contact shading and reprojects the combined shadow.
  Strengthen confirmed short-hit darkening where the prior shadow agrees.
- If bilinear validation fails, the same 5×5 fallback can accept geometric
  matches up to 16 plane tolerances away before grazing-angle adjustment.
  This doubles the along-surface reach without relaxing the plane test,
  the shading-normal fallback or the two-observation age cap.
- For the first two observations with valid display history, use the
  same-plane tile estimate to correct the clamped radiance when the
  candidate disagrees with the prior. Scale disagreement by the existing
  innovation limit. Fade out the correction where current geometry or
  the previous shadow indicates contact. Feed only the display history
  with this correction. The coherent lighting response and four-observation
  window remain shared with variance. Recurrent display feedback can
  persist beyond that window.

## Online joint reconstruction

Use `online_full` or `online` with denoised accumulation.
There is one learned model for both spatial reconstruction and temporal
reuse. It starts with identity features and zero output logits. No checkpoint,
reference render, external training data or additional ray is needed.

- Each 8×8 workgroup stages a two-observation halo around an 8×8 dense
  or 4×4 sparse core. The shared allocation holds 144 tokens (9 KiB).
  Dense queries reuse the staged center. The teacher cycles through 64
  pixels, excluding the target observation from the training estimate. Each full-resolution
  query computes two normalized, geometry-masked convolutions of the same
  5×5 observation window. Their radii are expressed in full-resolution pixels.
  The third value is the reprojected previous resolved GI. Four bilinear
  taps are validated against the geometric normal and corrected previous
  position. If valid bilinear mass falls below 0.125, discard the
  partial result and search a 5×5 neighborhood. If the geometric
  normal disagrees, a shading-normal match (dot at least 0.65) can recover
  a nearby tap. Expand the reprojection radius up to 2.86× at grazing
  angles without relaxing the plane-distance test. A one-pixel viewport
  margin allows in-bounds taps to support receivers crossing the border.
  Distance-weighted replacement taps contribute at most two frames of age.
  Invalid history has zero weight.
- A 5 → 4 tanh → 3 kernel predictor uses relative color disagreement,
  near/wide contrast, log-luminance deviation, spatial support and
  normalized history age. Two logits adjust the initial fine-to-broad
  odds of 1:3 and history-to-current odds of 2.5 times accepted age.
  Scale history odds and their training target by 1 to 1.75 as age
  increases from zero to four. At full rate, opposing horizontal and
  vertical probes measure surface breaks and compressed light differences.
  The fine kernel narrows across this gradient and widens along the edge.
  The model learns how much of this kernel to mix with the broad kernel
  from held-out agreement, with a maximum fine target of 0.88.
  At 1 spp the third logit usually predicts normalized spatial radius. A fixed bias
  of 1 minus three times boundary confidence narrows the initial footprint
  on poorly supported or previously occluded receivers. Boundary confidence
  is the maximum of missing kernel support and reprojected shadow strength
  mapped through smoothstep from 0.02 to 0.16. Normalize dense support by
  21 and sparse support by 12. Quarter rate retains the risk estimator.
  At full rate, when history is enabled but no valid reprojection survives
  and motion exceeds five pixels per frame, the third logit instead
  predicts uncertainty. The motion threshold matches the width of the
  fallback search. Cold starts and slow motion keep the radius objective.
  In place of unavailable temporal residual and deviation, use a missing
  history indicator of one and four times fine/broad contrast capped at
  one. Remove the radius bias for these predictions.
  Valid predictions encode 5 bits of radius or risk and 6 bits of contact attenuation
  in alpha. Add one to reserve zero for missing data. The resulting
  integers through 2048 are exact in binary16. Tag uncertainty with
  a fractional 0.5. Missing prior shadow keeps these codes at or below
  32.5, also exactly representable. The tag follows the model's reprojection
  decision, which can differ from the temporal pass's sample count.
- One rotating anchor per 8×8 group supplies a held-out observation.
  Its lane reuses the display reprojection and spatial sums. Exclude
  the anchor before evaluating the model for training, then restore
  its unit contribution to both kernels for display. An invalid teacher
  clears its gradient slot. The held-out irradiance supplies detached targets. Its residual
  relative to the broad kernel must agree with the fine correction to
  reward detail. Agreement with a large temporal innovation reduces
  persistence. Local variance regularizes both tests. Two binary cross
  entropies train these conditional weights. At 1 spp a third cross-entropy
  loss trains the radius. The soft target falls from 0.87 to 0.08 with
  boundary confidence or a fine-scale correction corroborated by the
  held-out ray. The sigmoid derivative cancels the cross-entropy denominator,
  so the existing prediction-minus-target gradient applies. The radius
  target approximates spatial support using the local kernels. For tagged
  receivers subtract the corroborated fine correction from the normalized
  held-out residual. With squared residual length E, the third cross-entropy
  target is E / (0.01 + E). This estimates bounded single-ray disagreement
  and includes Monte Carlo noise. It does
  not backpropagate through the final spatial gather.
  At quarter rate a squared loss predicts
  bounded relative residual magnitude discounted for supported detail
  and lighting change. These are proxies for final error, with no
  gradient through history or the renderer. The GPU reduction and Adam
  update run once per frame with learning rate 0.025. All 39 parameters
  and optimizer state reuse the adaptive layout. Reset and mode changes
  initialize weights and history. Resizing clears history.
- The spatial mixture feeds a four-frame window. Store the three
  preceding observations in the RGB words beside the depth correction.
  Skip the second sample texture on valid online updates. One context pass
  gathers a 6×6 neighborhood for mature full-rate receivers and 8×8
  elsewhere. The global lattice is spaced four pixels at
  full rate and five at quarter rate. The shared tile holds 121 keys
  (100 used at quarter rate) to accommodate differences in lattice phase. Each key pools a diagonal pair on
  the same surface, weighted by sample count. Reject incompatible planes
  and normals. Decode the learned radius to 3.2–11.5 pixels at 1 spp.
  Blend from a conservative 13 pixels on the first observation to the
  prediction by age four. For tagged receivers use an initial width
  of 11–18 pixels based on predicted uncertainty and give up to twice
  the weight to mature same-plane keys. The predicted width also controls eccentricity.
  Four adjacent shared keys provide the axis from log light and surface
  discontinuities. A flat region or a new receiver uses circular weights. At quarter rate risk and short histories widen it from 12 to 16 pixels. The center contributes 0.05 times age, floored at 0.125.
  Young receivers give extra weight to keys with more observations
  and draw on the reprojected color of confident neighbors,
  fading that contribution to zero by age four. The center sample always
  contributes, even on thin features. A receiver much darker than the
  gather can restore up to 48% attenuation for narrow predictions.
  Wide predictions limit this to 8% to avoid reinforcing noisy dark
  samples. Scale both limits by support, ramping from two to four
  samples and neighborhood weight one to five. This preserves chromaticity
  but can darken a persistently noisy surface. The full-size raw texture carries
  reprojected light and persistence. A quiet stationary receiver
  can refresh up to 16% per frame to follow indirect lighting convergence.
  Motion, variance or disagreement releases that constraint. The resolve
  caps learned persistence at 96.5% for ordinary
  updates. At the center and four diagonal offsets of 12 pixels per axis, compare the filtered
  RGB magnitude with reprojected radiance. Only receivers with history
  and at least four samples vote. A sufficiently strong shared direction
  matching the center accelerates both display and feedback. Faster motion
  requires more agreement. Bound the fast update before interpolation.
  Small, isolated or moving changes can still respond slowly. A bound on the RGB update for young receivers
  fades out between two and four samples. Missing history bypasses it.
- An 8×8 workgroup shares a 14×14 tile of blended light, position, speed
  and normal. This uses 9,408 bytes of workgroup storage. Even partial groups
  stage the entire tile before the barrier. The three-pixel border covers
  all 24 taps at offsets drawn from −3, −1, 0, 1 and 3. Newly visible
  receivers favor older neighbors and wider support. Bound the initial
  RGB change to 0.09 times (0.2 plus prior RGB length). A second bound
  applies to the spatial result and fades between three and four samples.
  Give the compatible neighborhood at least 65% weight in the spatial
  result. Store 100% of the unshadowed result for young receivers and 87% at
  rest and maturity. Confidence in motion limiting reaches one at 2.5
  pixels per frame, four samples and persistence 0.8. Tighten the limit
  on unconfirmed RGB changes from 0.00405 to 0.0006075 times (0.2 plus
  prior RGB length) between six and fifteen pixels per frame. This lets
  slow pans correct noise without large excursions during fast reveals.
  Blend up to 26% of the same-plane spatial estimate back into
  the limited update. Ramp from zero at previous RGB length 0.1 to full
  weight at 1.3. Cap the contribution at 12% of the fast update limit.
  Between 14 and 42 pixels per frame, fade out this additional blend
  and tighten the startup bound from 2.5% to 0.9% of the fast update
  limit. Fast reveals then rely on the bounded update. Coherent lighting
  changes mix in a separate faster update. Small changes can still lag.
- Contact strength varies from 0.29 to 0.14 over 1.5–9 pixels of motion.
  In dim areas, boost this strength by up to 0.05 at ordinary speeds
  and 0.065 at high speeds to preserve contrast as the blend fades.
  Limit the horizon to 0.45 so a single strong tap cannot dominate.
  A nearby darker plane facing the receiver contributes up to 0.39
  additional attenuation. Fade the contribution over seven depth-scaled
  tolerances from the plane. Quantize reprojected attenuation to
  six bits, saturating at 63/128. Initialize from 30% of measured
  attenuation at age one. On tagged reveals reduce this initial estimate
  by up to 45% according to uncertainty, ramping with speed from 3 to
  15 pixels per frame.
  Reproject attenuation independently of lighting, using the fractional
  part of history alpha at increments of 1/128. The integer part is age.
  Only the final display multiplies by visibility. The contact response
  is slowest for young or inconsistent observations. The screen-space
  estimate can miss hidden occluders or trail a moving edge.

For an eight-frame timing control, supply the previous temporal shader
with its limit fixed at eight via `PTGI_BASELINE_TEMPORAL` alongside the
three reconstruction overrides below. Both windows receive the current
four-frame online uniform.

### Historical full-rate radius comparison

Use `online_full` in both windows, 61 frames at 828×547 with
`CAPTURE_ALL=1`. Use `COLD=1` for GITest and ShadowTest and the 120-frame
warm-up for Backrooms and Sponza. For timing, reference all three control
shaders from a source root during shader cooking. Pass their paths as
`PTGI_BASELINE_KERNEL`, `PTGI_BASELINE_CONTEXT` and `PTGI_BASELINE_RESOLVE`.
Check the configuration of both windows for 921,600 scheduled primary
samples at 1280×720. The default timing control for `online_full` without
any overrides runs at quarter rate.

The full-rate comparison includes the contact and feedback changes.
In ShadowTest, compare the same visible upward-facing ground samples
at y = 1 over frames 1–60. Compute horizontal distance to the nearest
building footprint using the scene's 35-unit spacing, 17.5 offset and
6-unit half-width. Within 0.03 units of the footprint, mean GI luminance
fell from 1.612 to 1.519 over 414 matched observations. At 2–3 units it
changed from 2.080 to 2.100. The broader moving-edge contrast including
silhouettes rose from 0.03666 to 0.03740, still below the historical
quarter-rate 0.07018. Neither contrast metric establishes reference
accuracy. These scenes were used for tuning.

### Motion and contact checks

The motion tool reports `first_pair_rms` and `first_pair_p99` for
reprojected receivers progressing from age one to two after the first two
transitions. This is a proxy for disocclusion stability. Moving boundary
contrast measures the signed difference between an edge and its interior.

On 61-frame 828×547 sweeps against 12550ce, Backrooms RMS fell from
0.00561 to 0.00545. Moving boundary contrast was nearly flat in Backrooms
and rose about 3% in ShadowTest, 11% in GITest and 7% in Sponza. GITest
and Sponza RMS rose about 1% or less. The center ceiling emitter took
eight frames off and seven on in motion, seven each with a fixed camera.
Backrooms replay holds the fluorescent circuit steady. These are relative
diagnostics on tuning paths, with no ground-truth accuracy guarantee.

On 61-frame 828×547 sweeps against e03fff9, relative luminance RMS fell
from 0.00644 to 0.00561 in Backrooms and 0.01343 to 0.01237 in ShadowTest.
Moving boundary contrast changed from 0.00697 to 0.00681 and from 0.06492
to 0.06816 respectively. Backrooms used 120 warm-up frames. ShadowTest
started cold. The GITest switch took eight frames off and seven on in
both static and moving sweeps. These are tuning paths.

### Historical wavelet results against 041ae71

The following historical comparisons used pass configurations since removed.
Use the camera paths and timing protocol below. Add `--one-pixel` to
the motion comparison to reject matches farther than one pixel from
a sampled center on the four-pixel diagnostic grid.

| Scene | RMS | Moving contrast | Short-history RMS |
| --- | ---: | ---: | ---: |
| Backrooms | 0.00660 → 0.00545 | 0.00563 → 0.00605 | 0.01240 → 0.01302 |
| ShadowTest | 0.01164 → 0.01244 | 0.03502 → 0.03933 | 0.02485 → 0.02559 |
| GITest | 0.02299 → 0.02368 | 0.04710 → 0.04821 | 0.04062 → 0.04059 |
| Sponza | 0.01188 → 0.01071 | 0.00589 → 0.00619 | 0.02988 → 0.03018 |

Backrooms RMS repeated at 0.00545. One change exceeded 0.5 on the first
run and none on the repeat. One-pixel RMS fell from 0.00585 to 0.00427.
Moving contrast increased on both runs across all scenes. The static
192-spp pose-four RGB error changed from 0.06013 to 0.06207 in Backrooms
and 0.05730 to 0.05695 in Sponza. Boundary profile MAE improved in both.

At 1280×720 reconstruction medians changed from 7.98 to 6.89 ms in
Backrooms and 10.37 to 9.19 ms in Sponza. Fixed light threshold crossings
took 8/7 frames off/on versus 8/8 previously. For the same switch on the
GITest camera path, use `LIGHT_STEP=moving` and `--moving-light-step`.
Both versions took 8/7 frames. The central patch is screen fixed.

### Earlier lighting and motion validation

Run the capture tool with `LIGHT_STEP=1 CAPTURE_ALL=1`, scene
`GITestScene`, mode `online` and count 160. The fixed camera warms up
for 120 frames. Disable the central ceiling light at frame 10 and restore
it at 90. Run `python3 tools/experiments/ptgi_transformer_compare.py OUTPUT_DIR --light-step BEFORE AFTER`.
The central 36×40 diagnostic samples must cross linear luminance 2.55
for three consecutive frames. Count from the switch frame through the first
crossing. This common midrange threshold measures response, not convergence.

Against the preceding online version, the off/on crossings moved from
30/26 to 8/8 frames. The switch still shows uneven settling. On matched
61-frame camera paths at 828×547 with 113,436 primary rays per frame,
short history means at most two samples after the first two transitions.

| Scene | Short-history RMS | Overall RMS | Moving contrast | Changes over 0.5 |
| --- | ---: | ---: | ---: | ---: |
| ShadowTest | 0.03070 → 0.02485 | 0.01460 → 0.01164 | 0.03841 → 0.03502 | 3 → 3 |
| GITest | 0.04694 → 0.04062 | 0.02425 → 0.02299 | 0.04444 → 0.04710 | 9 → 5 |
| Backrooms | 0.01441 → 0.01240 | 0.00688 → 0.00660 | 0.00713 → 0.00563 | 0 → 0 |
| Sponza | 0.03097 → 0.02988 | 0.01224 → 0.01188 | 0.00631 → 0.00589 | 7 → 6 |

Backrooms p99 fell from 0.02688 to 0.02285. Mean absolute change rose
from 0.00428 to 0.00439. RMS remains above the older 0.00589 result.
Some moving contacts are softer. These are tuning paths.

1280×720 GPU medians after 120 warm-up frames and 60 samples per window,
alternating order. Reconstruction sums the model, optimizer, temporal,
wavelet and resolve passes per frame before taking the median.

| Scene | Reconstruction ms | GI ms | Frame ms |
| --- | ---: | ---: | ---: |
| Backrooms | 8.78 → 7.80 | 15.95 → 15.02 | 20.13 → 19.16 |
| Sponza | 10.08 → 9.17 | 18.02 → 17.08 | 26.90 → 25.93 |

On the saved 192-spp pose-four references, normalized RGB error changed
from 0.06504 to 0.06013 in Backrooms and 0.05476 to 0.05730 in Sponza.
The references served only for evaluation.


### Earlier motion validation

Compared with commit `9a94fd9` on the same 61-frame paths and ray budgets
described below. The capture harness measures contrast for samples moving
at least 0.9 pixels per frame. At an adjacent normal break, compare the
light with a point five pixels inward on a similar normal, normalized by
0.12 plus the receiver's RMS RGB. This measures apparent edge contrast,
including silhouettes. It is not a reference accuracy score.

| Scene | Moving contrast | Short history RMS | All matched RMS | Changes over 0.5 |
| --- | ---: | ---: | ---: | ---: |
| ShadowTest | 0.03467 → 0.03841 | 0.03131 → 0.03070 | 0.01452 → 0.01460 | 3 → 3 |
| GITest | 0.02877 → 0.04444 | 0.05518 → 0.04694 | 0.02551 → 0.02425 | 15 → 9 |
| Backrooms | 0.00484 → 0.00713 | 0.01457 → 0.01441 | 0.00589 → 0.00688 | 0 → 0 |
| Sponza | 0.00573 → 0.00631 | 0.03612 → 0.03097 | 0.01272 → 0.01224 | 14 → 7 |

The largest gains in short-history stability are in GITest and Sponza.
Backrooms has higher overall RMS with stronger moving contacts. Static
192-spp pose-four normalized RGB error was 0.06504 in Backrooms and
0.05476 in Sponza. These paths were used for tuning. A repeat produced
24 large changes versus 19 in the first run and 32 in the baseline.
Moving contrast increased again in every scene. Short-history RMS fell
in GITest and Sponza but rose slightly in ShadowTest and Backrooms.

Paired GPU timestamp medians at 1280×720 over two runs of 60 measured
frames per branch after 120 warm-up frames per window, alternating window
order. Sum online reconstruction, optimizer and resolve per frame before
taking the median. Whole-frame timings fluctuated substantially between
runs. Treat these as local measurements.

| Scene | Reconstruction ms | Frame ms |
| --- | ---: | ---: |
| Backrooms | 4.33 → 5.29 | 45.06 → 47.38 |
| Sponza | 3.91 → 4.09 | 49.17 → 51.66 |

### Earlier online measurements

Compared to the preceding online revision, with 61 frames at 828×547
and 113,436 primary samples per frame. ShadowTest and GITest started at
reset. Backrooms and Sponza used 120 warm-up frames. The metric compares
luminance changes on common reprojected receivers sampled every four
pixels, normalized by 0.12 plus each run's two-frame mean. Short history
means at most two samples in either baseline frame after excluding the
first two transitions. This is a disocclusion proxy. Completely unmatched
pixels are excluded. Motion and genuine lighting changes also contribute.

| Scene | RMS previous → current | Short history RMS | Changes over 0.5 |
| --- | ---: | ---: | ---: |
| ShadowTest | 0.01493 → 0.01448 | 0.03267 → 0.03140 | 5 → 3 |
| GITest | 0.02679 → 0.02536 | 0.08231 → 0.05475 | 67 → 14 |
| Backrooms | 0.00587 → 0.00582 | 0.01460 → 0.01430 | 0 → 0 |
| Sponza | 0.01375 → 0.01270 | 0.04568 → 0.03650 | 39 → 15 |

Against pose four at 192 spp, Backrooms mean boundary contrast rose
from 0.0054 to 0.0160 (reference 0.0241), Sponza from 0.0077 to 0.0113
(reference 0.0244). The profile compares normal breaks to similar normals
five pixels inward and includes silhouettes. Profile MAE fell from
0.03809 to 0.03193 and 0.06750 to 0.06588. RGB error went from 0.06854
to 0.07156 and 0.05416 to 0.05399. The same paths were used for tuning.
A repeat gave 34 large changes across all scenes versus 32 in the first
run and 111 in the previous captures. Short-history RMS again decreased
on all paths. Backrooms RGB error was 0.06623 on repeat, so its change
is inconclusive. Its boundary profile MAE was 0.03184 on repeat.

Use `CAPTURE_ALL=1`, mode `online`, count 60 and matching warm-up for both
revisions. Set `COLD=1` for cold starts. Name outputs `PREFIX-MODE-SceneName`
and run `python3 tools/experiments/ptgi_transformer_compare.py OUTPUT_DIR PREFIX online --baseline previous SceneName`.
The separate `--frozen` option retains the original shared scaling using
the frozen run. Use `ONLINE_PAIRS=1` with `pairs` for reference evaluation.

### Earlier paired GPU timings

With 120 warm-up and 60 measured frames at 1280×720, alternating two
online windows on the same camera path, median GPU timestamp spans in ms
were as follows.

| Scene | Resolve | GI passes | Frame |
| --- | ---: | ---: | ---: |
| Backrooms | 1.449 → 0.988 | 15.727 → 15.177 | 20.095 → 19.538 |
| Sponza | 1.719 → 1.037 | 17.583 → 16.833 | 26.224 → 25.446 |

To compare compatible shaders in the same build, register the previous
kernel, context and resolve under distinct cooked paths. Set the corresponding
`PTGI_BASELINE_KERNEL`, `PTGI_BASELINE_CONTEXT` or `PTGI_BASELINE_RESOLVE`
when running the timing tool with mode `online`. The tool recreates cached
pipelines after changing shader paths. With no overrides it compares full rate to
the selected mode. The comparison shaders are scratch assets.

## Neural mode

With denoised accumulation, `neural` (5) adds one full-resolution compute
pass after the adaptive upscaler and finite temporal estimate. Raw and temporal debug
modes still expose the sparse samples and the finite temporal estimate.
`off` and `adaptive` (4) stop at the temporal estimate.

### Supervised temporal response

The 4 → 4 tanh → 1 sigmoid network predicts a blend factor for current GI.
Inputs are relative RGB residual, noise estimated from log moments, maximum
four-neighbor contrast and signed alignment of the residual with local
detail. The training target minimizes squared RGB reconstruction error
against 192-spp irradiance plus a noise-dependent penalty on the squared
blend factor. History augmentation interpolates toward a neighboring
pixel to simulate subpixel reprojection. One third of rows come from
high-contrast pixels. The other two thirds sample all valid receivers.

For each of Backrooms and Sponza, capture four fixed views with a 4°
pitch offset from the moving path. Disable jitter, warm each pose for
120 frames, sum the raw full-rate PTGI receiver observations in float32
on GPU and read the sum and count once per pose. Only receivers with all
192 valid observations enter supervision. The same surface cache and
light sampler remain active, so these references can contain noise and
cache bias. The `pairs` run captures filtered input, prior resolved GI,
log moments and final GI at quarter rate. Matrix equality is checked
before constructing targets. The first three poses per scene provide
147,456 rows. The fourth pose and original moving paths are validation
data used for selecting reconstruction settings.

`ptgi_train_gate.js` runs 800 seeded batches of 256 on Sundown MLOpsGPU
with Adam. First and last training batch MSE were 0.21780 and 0.01543.
The deployed model used pairs from the previous synthetic gate. A fresh
capture uses the currently deployed model as prior and can change the fit.
Run Vite and prepare shaders as described below, then use NumPy and Electron.

```sh
capture=tools/experiments/ptgi_transformer_capture.cjs
mkdir -p /tmp/pt-gate
for scene in BackroomsScene SponzaScene; do
  for mode in reference pairs; do
    node_modules/.bin/electron "$capture" 5293 "$scene" "/tmp/ref-$scene" "$mode" 192
  done
done
python3 tools/experiments/ptgi_supervision.py /tmp/pt-gate/training.bin /tmp/ref-BackroomsScene /tmp/ref-SponzaScene
node_modules/.bin/electron "$capture" 5293 SponzaScene /tmp/pt-gate train
```

The first array of `gate.json` weights maps to the four WGSL matrix
columns followed by the hidden bias. The second maps to the output
vector followed by its bias. After updating `ptgi_neural.wgsl` and
recooking, rerun `pairs` and use `--evaluate` in place of the training
file argument to score pose four. Preserve the old pairs before overwriting.

### Runtime and measurements

Young histories borrow coplanar neighbors for the first three frames.
Reprojection rejects incompatible previous depth and normals and weights
the remaining bilinear taps by radiance agreement. Strong predicted
changes refresh quickly. Low gains are damped with a minimum refresh
of 5.5%. The packed chronological records stay independent. The temporal pass writes its mean to
`ptgi_context`. The neural pass writes recurrent color to the next history
texture and display color to `ptgi_resolved`. Mode changes, resets and resizes invalidate history.

The 61-frame sweeps used 120 warm-up frames and 113,436 primary samples
per 828×547 frame in both neural versions. Run capture with
`CAPTURE_ALL=1` to save every frame without the settings panel.
Use `neural` as the variant in capture, comparison and timing tools.
The table compares the synthetic gate with the selected supervised
reconstruction. The static metric averages per-pixel RGB RMS error
divided by 0.12 plus reference RGB RMS. Edge error uses the same
normalization on horizontal differences above 25% of that scale.

| Scene | Motion RMS | Static RGB error | Static edge error | Matched jumps above 50% |
| --- | ---: | ---: | ---: | ---: |
| Backrooms | 0.00961 → 0.00909 | 0.07250 → 0.07089 | 0.13349 → 0.13141 | 36 → 46 |
| Sponza | 0.02557 → 0.02212 | 0.05846 → 0.05636 | 0.24712 → 0.22726 | 298 → 214 |

Backrooms has only 166 qualifying horizontal edges, Sponza 12,027.
Some contrast is lost in motion, particularly in Sponza. The Backrooms
validation pose remains darker than the reference. Dynamic lighting
has not been validated. The separate paired 1280×720 timing runs
(40 frames per mode) measured median full-rate → neural frame times
of 44.02 → 33.25 ms and 37.04 → 25.10 ms respectively. The neural
pass itself took 0.39 and 0.55 ms.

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
