# CPU and WebGPU ML execution

The same `Layer`, shape inference, `Tensor`, `MLOpStore`, gradient tape,
activation/loss handlers and `Adam` produce low-level operations for both
backends. The CPU implementation remains the default and the reference. No
GPU-specific model implementation or CPU fallback is used for WebGPU arithmetic.

## Execution and residency

```js
import { MLOpsGPU } from "./engine/src/ml/ops/gpu_backend.js";
import { MLOpsCPU } from "./engine/src/ml/ops/ops.js";
import { MasterMind } from "./engine/src/ml/mastermind.js";

const gpu_backend = await MLOpsGPU.from_renderer();
const cpu_model = MasterMind.create({ backend: MLOpsCPU });
const gpu_model = MasterMind.create({ backend: gpu_backend });
// Create layers through each model.store and enqueue separate batches.
cpu_model.tick(delta_time);
await gpu_model.tick(delta_time);

// A normal inference call reads back only its output.
const prediction = await gpu_model.infer(input_tensor, subnet_id);
console.log(prediction.data);
// Or keep the result on-device for subsequent GPU work.
const resident = await gpu_model.infer(input_tensor, subnet_id, { readback: false });
await gpu_backend.download(resident);

// Explicit resident upload is useful for fixed training data.
await gpu_backend.upload([input_tensor, target_tensor]);
// Request observations while recording a tape, before compile/run:
gpu_backend.request_readback([loss_tensor, activation_tensor]);
// Download a retained device tensor outside a tape for checkpoints or inspection.
await gpu_backend.download(parameter_tensor);
// Dispose model weights / optimizer state with the owning model, then:
gpu_model.destroy();
cpu_model.destroy();
gpu_backend.dispose();
```

An explicit backend gives each MasterMind its own transient tape and Tensor
cleanup scope. CPU and GPU models can run simultaneously, including CPU updates
while a GPU submission is in flight. Use distinct model/optimizer tensors and
await each GPU model's submission before recording another step. A standalone
tape may instead use `MLOps.set_backend(gpu_backend)`, `MLOps.compile()`,
`await MLOps.run()`; reset that global tape only after its run completes.
Restore the CPU backend if switching back. An isolated backend instance should
be owned by one active executor; overlapping submissions are rejected.

### Host/device authority

The default GPU backend is resident. GPU-written tensors, including weights,
Adam moments, activations, gradients and outputs, have stable storage addresses
keyed by tensor ID and generation until disposed. Persistent tensors survive
scope cleanup; transient tensors are reclaimed at the next tape. GPU-produced
tensors need not allocate a host array. CPU inputs upload when first consumed;
explicit `await gpu_backend.upload(tensor)` also makes fixed host data resident.
Full-overwrite operations do not upload prior values. Newly allocated zero
tensors that are actually read or partially updated are initialized on-device.
The arena reuses and coalesces freed spans, grows by copying prior contents
before new uploads, and never remaps live addresses.

GPU writes invalidate the CPU mirror. Accessing stale `Tensor.data` throws
instead of silently returning old values. Request only the necessary
observations in a recorded tape, or explicitly `await gpu_backend.download(tensor)`.
A synchronized `.data` view is mutable; accessing it conservatively marks
the host value dirty for the next GPU use. Treat the mutable view as a borrow
valid until the next GPU write. To upload modifications through a retained
host array, explicitly synchronize and call `upload` after editing; never
mutate the same tensor while work is in flight. `Tensor.copy_host_to(destination)`
copies a current snapshot without invalidating device authority. The CPU
backend keeps its ordinary typed-array API. GPU-owned input crossing to another
backend must be synchronized first. A training queue can consume resident
batches through deferred tensor copies and releases the sources after GPU
completion. Download any required state before destroying its backend.

`MLOpsGPU.create(device, shader_module, { readback_all: true })` is an explicit
diagnostic/compatibility mode that mirrors all written tensors; it still uses
resident GPU allocation, and is not a CPU fallback. The default selective mode
copies only requested tensor ranges to a compact staging buffer. A 4-byte GPU
finite-value status accompanies every submitted tape, so even unobserved
intermediate outputs are checked without copying them to the CPU. Readback
publication verifies generation and owner; pending GPU resources are retired
only after their submission completes. The device can be used independently
of a graphics frame.

### GPU execution

`MLOpsGPU.from_renderer()` shares the renderer GPUDevice, cooked shader
archive and shader resource cache. ML has independent compute scheduling so
no render frame, G-buffer, global render bindings or graphics-specific
resource lifetime is required. The standalone factory supports compute-only
applications and the native audit.

The host compiles the existing tape (no CPU numerical forward/backward pass)
into offsets in a resident f32 storage arena, read-only shape metadata and a
dynamic uniform descriptor per dispatch. The GPU uses cached compute
pipelines and one ordered compute pass per tape. Shared-weight matrix products
are tiled in workgroup memory and large dense backward products use the same
tiled kernel with transpose addressing. Other operations use independent
per-element work, row workgroups, or two-stage parallel reductions. Copy aliases
are handled as memmove. Log-sum-exp losses produce their logits gradients and
reduce loss without transferring intermediates. Adam bias factors are derived
from the scalar hyperparameters on the host; parameters and moment updates
execute on-device.

Descriptors, buffers, bind group and CPU staging arrays are reused, growing
only as needed. The backend requires live Float32Array tensors and fails
explicitly for unsupported types, invalid shapes, device limits or nonfinite
results. FP32 arithmetic, reduction order and random initialization may differ
numerically from JavaScript CPU arithmetic. CPU kernels hoist checked typed
array references outside numerical loops so the residency guard does not
penalize inner-loop CPU throughput.

## MLScene

Runs two independent CPU and two GPU subnets with the same data, initial
weights and architecture: residual tanh sine regression and tanh + softmax
XOR. The GPU uses the same renderer device and cooked shader. Every training
step records a separate post-update inference forward on the same tape, so
weights, activations and predictions correspond to the updated network.
The loss is from the training forward. The display requests only weights, inference activations and training loss in the
same tape, then copies synchronized values into stable mirrors rather than
reading pending data or downloading optimizer state and training temporaries. Step duration
includes both networks, host scheduling and any GPU synchronization; small
models may be faster on CPU. Reset waits for pending GPU work, then restarts
both backends with matched seeds. Leaving the scene releases models,
optimizer state and GPU resources, including during async initialization.

## Attention and transformer blocks

`MLOps.scaled_dot_product_attention` is a shared tape operation on both CPU
and WebGPU. It supports cross-attention as well as self-attention: queries
and keys can have different token counts, and the values can use a different
head width. Use the tensor `batch_size` for independent sequences or image
windows. Each tensor's per-sample shape is token-major (the contiguous axis
contains the concatenated heads). No conversion to head-major data is needed.

```js
// Q: [query_count, heads * key_width]
// K: [key_count,   heads * key_width]
// V: [key_count,   heads * value_width]
// All Q/K/V tensors have the same batch_size.
const context = MLOps.scaled_dot_product_attention(q, k, v, heads, { mask, bias });
// context: [query_count, heads * value_width]

const grads = MLOps.scaled_dot_product_attention_backward(
  q, k, v, context_gradient, heads, { mask, bias }
);
// grads.query, grads.key, grads.value, grads.bias (null without bias)
// The equivalent tensor methods start on q.
```

Masks and score biases are optional. Both accept `[queries, keys]` (shared
across all heads) or `[heads, queries, keys]`; a batch size of one shares
the mask/bias across all windows. Mask values strictly greater than zero
admit a pair; all other pairs contribute zero. Bias is an additive finite
logit term, not a probability. Softmax subtracts the row maximum for
numerical stability, and fully masked rows produce zero output and zero
gradients. The backward op computes the exact vector-Jacobian product
for Q, K, V, and bias (including batch/head broadcast reduction). The
mask is nondifferentiable.

A trainable shape-preserving self-attention graph layer can be built using
`Layer.create(LayerType.MULTIHEAD_ATTENTION, { heads: 2 }, parent)` or
`model.store.add_layer(LayerType.MULTIHEAD_ATTENTION, null, parent, { heads: 2 })`.
Its samples are rank-two `[tokens, embedding]` matrices; embedding width must
be divisible by head count. It has Q/K/V/output dense projections with
bias, initialized as a packed `[4, embedding + 1, embedding]` persistent
parameter tensor. Its gradients use the same graph handler and Adam
optimizer as existing dense layers. A common key bias cancels exactly in
softmax, so its gradient is zero by construction, avoiding numerical
round-off in the optimizer. Feedforward and residual connections are
composable from existing dense, activation and add operations. This layer
does not add implicit positional encoding, causal masks, layer normalization,
or dropout; use the primitive for custom cross-attention, location-dependent
biases and masks.

GPU execution computes a row-wise stable softmax and then weighted value
aggregation. Backward recomputes probabilities, produces score derivatives,
and independently accumulates output-element gradients (no atomic
floating-point accumulation or CPU transfers). The temporary GPU probability
matrix occupies `batch * heads * queries * keys * 4` bytes, with another
same-sized score-gradient matrix for training. Bound image attention to local
windows; this general-purpose implementation is not a full-frame quadratic
attention denoiser or a FlashAttention implementation. The renderer may also
include `ml/attention_common.wgsl` for fused attention, using the same scaled
dot-product and stable exponent/online-softmax math without materializing
the probability matrix.

## Verification

- `npm run test:example` covers CPU finite differences, stable logits,
  tied weights, scope isolation and chained inference. Attention tests check
  masked and extreme logits, every Q/K/V and broadcast bias gradient, and all
  four projected self-attention matrices against central differences.
- `npm run test:ml:gpu` opens a private Electron WebGPU audit and checks every
  numerical MLOpType, batched/transposed products, awkward tiled boundaries,
  extreme logits, aliasing, recycled tensor generations, optimizer state,
  independent CPU/GPU training convergence and inference, arena growth with
  a live resident tensor, host edits, no-readback nonfinite detection, queue
  lifetimes, and uninterrupted versus midway-read Adam state. Attention
  coverage includes variable query/key lengths, masked rows, head/batch
  broadcast biases and 129-key multi-lane softmax. A 24-step resident
  two-head training fixture compares final parameters and Adam moments with
  CPU results; its loss decreases from 0.08545 to 0.00278 on Apple WebGPU,
  with no steady-state tensor uploads and only a 4-byte validity readback.
  It also records
  warmed end-to-end 512x512 matmul and repeated 512x128 dense training timings
  including synchronization and actual transfer bytes.
- Cook shaders with `node tools/shader_preprocessor.js`, build, and run
  `npm run smoke:example -- --scene-switching --scene MLScene,UI3DTestScene --frames 120`.
  The live application should show both backend step counts advancing,
  reset working, and resources released when switching scenes.
