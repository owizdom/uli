# Wave 0 scout answers for spec 0001, 2026-10-27

> Last updated: 2026-10-27

Answers to [spec 0001](../specs/0001-uli-v1.md) section 10, from four read-only
scouts, with each load-bearing claim re-checked by the orchestrator against the
source. Frozen record; line numbers refer to the commits named below.

## Sources and who ran what

| Item | Value |
|---|---|
| `mlx-swift-lm` | Layr-Labs, `aee6ebb6835c62feda80000c83f81f2788cc9822` |
| `mlx-swift` | Layr-Labs, `4926d3d977d691d2828231d8808058c57c63c874` (the d-inference pin) and `eedca444` (what `mlx-swift-lm` resolves) |
| `mlx` | Layr-Labs, `31f550af` (d-inference pin); `ff4bb35b` via `eedca444` |
| Model artifact | `EigenLabs/Qwen3.5-9B-MLX-4bit-mtp` at `556dcba57d1ae8101be4c7a04199ec3bde7b5dfb`, `config.json` read from `~/.uli/models/` |
| Banking77 | `PolyAI-LDN/task-specific-datasets` at `57ec275d8078af65b7731c2a98be812d844a6d6b` |
| Scouts | S1 to S4, model `claude-haiku-5-5` (self-reported) |
| Re-check | Orchestrator, model `claude-opus-5-5`; re-checked rows are marked in each table |

## Answers in brief

| Question | Answer |
|---|---|
| 1. Does the Qwen3.5 forward pick the trainable gated-delta path in training mode? | No. It always takes the Metal kernel, which has no gradient. A one-line change fixes it |
| 2. Can EngineV2 be driven from outside with public API? | Serving yes. Interleaving other GPU work no: the loop runs on a private serial queue with no hook |
| 3. Does the artifact load on 16 GB, and is a RAM floor enforced? | No floor exists in code. MLX's default limit on this Mac is 15.2 GiB. Load not yet run |
| 4. Can the pinned trainer run one step at a time? | No. `LoRATrain.train` runs the whole loop. uli writes its own step from public APIs |
| 5. Banking77 license and splits? | CC BY 4.0; train 10,003, test 3,080, 77 labels, 40 test rows per label |
| 6. Can upstream LoRA layers switch adapters per call? | No. One adapter pair per layer, an on/off flag, no per-call argument. uli writes its own layer |

## Q1: the training path in Qwen3.5

| Finding | Evidence | Re-checked |
|---|---|---|
| The Qwen3.5 text forward calls `gatedDeltaUpdate` without `useKernel` | `Libraries/MLXLLM/Models/Qwen35.swift:702-706` | yes |
| `useKernel` defaults to `true`; the kernel path has no gradient and the comment says training must pass `!training` | `Libraries/MLXLMCommon/GatedDelta.swift:937`, `:994-1001` | yes |
| `training` appears nowhere in that file | grep count 0 | yes |
| The sibling Qwen3-Next passes `useKernel: !training`, as does the VLM Qwen3.5 | `Libraries/MLXLLM/Models/Qwen3Next.swift:346`; `Libraries/MLXVLM/Models/Qwen35.swift:947, 958, 983` | Qwen3-Next yes |
| Upstream's own test describes the failure: the first backward pass of a Qwen3.5 LoRA fine-tune dies on `CustomKernel` | `Tests/MLXLMTests/GatedDeltaTests.swift:162-170` | yes |
| The layer class is `final` and internal, so it cannot be overridden from another module | `Qwen35.swift:255` | yes |
| Every other op on the dense forward has a gradient with respect to its input: RMS norm, RoPE, attention, depthwise conv1d, silu, quantized matmul | `mlx/mlx/fast.cpp:123, 674-691, 975-980`; `mlx/mlx/primitives.cpp:1464-1510, 3613-3636` | no |
| Quantized matmul gives the input gradient and refuses only weight gradients, which frozen weights never request | `mlx/mlx/primitives.cpp:3613-3641` | no |

Consequence: patch `0001` passes `useKernel: !training` at `Qwen35.swift:702-706`,
matching Qwen3-Next. The node puts the model in training mode before each
micro-step and back in eval mode before each serving step.

## Q2: driving EngineV2

| Finding | Evidence | Re-checked |
|---|---|---|
| `EngineV2` is a public class with a public, non-throwing initialiser taking model, layer kinds, KV backend and cache provider | `ContinuousBatchingV2/EngineV2.swift:119, 274-278` | yes |
| Requests go in through `submit`, which returns an `AsyncStream` of events; `cancel` and `shutdown` are public | `EngineV2.swift:1402, 1806, 1892` | submit yes |
| The loop runs on a private serial queue and reschedules itself; when idle it rechecks every 1 ms | `EngineLoopV2.swift:892-893, 354, 3131` | yes |
| No public step, pump or tick method exists | grep over `EngineV2.swift` and `EngineLoopV2.swift`: 0 matches | yes |
| The only point with no step in flight is the idle branch | `EngineLoopV2.swift:3115-3133` | yes |
| A hook there must evaluate and synchronise everything it builds and finish well inside the 30 s step watchdog | `EngineLoopV2.swift:353, 2913, 2920, 6862-6875` | no |
| Qwen3.5 enters the engine through `CBv2SteppableLanguageModelAdapter`; MTP stays off when no drafter is passed | `SteppableAdapterV2.swift:24`; `EngineV2.swift:289, 867-868` | no |
| The only in-repo EngineV2 driver is the internal bench target; the MIT server does not use EngineV2 | `Sources/BenchCBv2Core/BenchCBv2RealModel.swift:278-358`; `Libraries/MLXLMServer/CLI/MLXServerRunner.swift:29-32` | no |

Consequence: M0 keeps decision D1 (uli's own minimal loop, no EngineV2). M1
needs patch `0002`: an idle hook at `EngineLoopV2.swift:3115-3133`, forwarded
from `EngineV2` in the style of the existing `onStepWedge` closure.

## Q3: the artifact, loading and memory

| Finding | Evidence | Re-checked |
|---|---|---|
| `model_type` `qwen3_5`; 32 layers with full attention every 4th (24 gated-delta, 8 attention); inline MTP included, block size 3 | `config.json` keys `model_type`, `text_config`, `mtplx_mtp` | yes |
| Quantization 4-bit, group 64, affine; weights total 6,087,105,488 bytes; all files 6,113,955,577 bytes | `config.json`; `model.safetensors.index.json`; HF tree API | files yes |
| Both the VLM and LLM factories claim `qwen3_5`, and the default lookup tries the VLM factory first | `Libraries/MLXLMCommon/ModelFactory.swift:488-498`; `LLMModelFactory.swift:90`; `VLMModelFactory.swift:96` | yes |
| The pinned trainer's loss force-casts to `LLMModel`, which the VLM class is not | `Libraries/MLXLLM/LoraTrain.swift:191` | yes |
| No code in `mlx-swift-lm` enforces a minimum RAM | grep for `physicalMemory` | no |
| MLX's default memory limit is `min(1.5 x recommendedMaxWorkingSetSize, 0.95 x RAM)`, 15.2 GiB here; recommended working set 11.84 GiB | `mlx/backend/metal/allocator.cpp:92`; live probe with Python mlx 0.31.2 | no |

Consequence: the node loads through `LLMModelFactory` directly.

## Q4: one training step

| Finding | Evidence | Re-checked |
|---|---|---|
| `LoRATrain.train` is the only training entry and runs the full loop; there is no public single-step function | `LoraTrain.swift:332`; public declarations at `:183, :219, :263, :277, :332` | yes |
| One iteration is: batch, `valueAndGrad` over trainable parameters, `optimizer.update`, `eval` | `LoraTrain.swift:348-370` | no |
| The public pieces exist: `valueAndGrad(model:)`, `trainableParameters`, `freeze`, `train(_:)`, `AdamW`, `crossEntropy` | `mlx-swift/Source/MLXNN/ValueAndGrad.swift:54`; `Module.swift:415, 1008, 1116`; `MLXOptimizers/Optimizers.swift:480`; `Losses.swift:40` | no |

## Q5: Banking77

| Finding | Evidence | Re-checked |
|---|---|---|
| License CC BY 4.0 in both the GitHub repo and the Hugging Face card | GitHub `LICENSE` line 1; GitHub API `spdx_id` | yes |
| Train 10,003 rows, test 3,080 rows, 77 labels in both | CSV row counts | yes |
| Files at the pinned commit have sha256 `b06e26ac...` (train) and `d12d6e3b...` (test) | `shasum -a 256` | yes |
| Every label has exactly 40 test rows; queries average 10.95 words | scout computation | no |
| Labels are strings; two contain a capital letter or a question mark (`Refund_not_showing_up`, `reverted_card_payment?`) | HF loading script lines 61-138 | no |
| 11 test rows match a train row after normalisation, all with the same label | scout computation | no |

## Q6: LoRA layers

| Finding | Evidence | Re-checked |
|---|---|---|
| Adapters are applied by replacing modules through `update(modules:)`, on the last 16 layers by default | `Adapters/LoRA/LoRAContainer.swift:87, 141-142, 274` | no |
| `QLoRALinear` shares the base quantized arrays rather than copying them | `LoRA+Layers.swift:159-161` | no |
| Each layer holds one adapter pair and an on/off flag; there is no per-call adapter argument | `LoRA+Layers.swift:30-33, 109, 111` | no |
| Wrapping any of the four gated-delta input projections permanently disables their fused serving path | `Qwen35.swift:423-444`; `Tests/MLXLMTests/Qwen35FusedGDNProjectionTests.swift:302-313` | no |

Consequence: uli's own adapter layer (spec section 4.3) skips the four fused
gated-delta input projections in v1, keeping base serving on the fused path.

## Build setup

| Finding | Evidence | Re-checked |
|---|---|---|
| `mlx-swift-lm` at `aee6ebb6` depends on `mlx-swift` `eedca444`, not the `4926d3d9` d-inference pins; the two differ only in which `mlx` commit they point to | `Package.swift:72-75`; `git diff --stat eedca444 4926d3d9` shows only `Source/Cmlx/mlx` | yes |
| SwiftPM compiles no Metal kernels for MLX; `mlx.metallib` must be built separately and placed next to the executable | `mlx-swift/Package.swift:297-299`; `scripts/build-metallib.sh`; `mlx/backend/metal/device.cpp:216` | exclusion yes |

## Corrections this report makes to spec 0001

1. Section 4.1 pins: SwiftPM resolves `mlx-swift` `eedca444` and `mlx` `ff4bb35b`.
2. Section 4.3: the training path needs patch `0001`; the adapter layer skips the
   fused gated-delta input projections.
3. Section 4.7 rule 2: M0 needs one `mlx-swift-lm` patch, not zero.
4. Decision D4: weights are 6.09 GB; the 6.11 GB figure counts every file.
5. Test A1: the 2,000 training rows come from `train.csv` and the 500 held-out rows
   from `test.csv`, both stratified by label with a fixed seed.

## Not established

1. Nothing was built or run. The backward failure through the kernel is read from
   source and upstream's test comment, not observed.
2. The loaded memory footprint on this Mac.
3. Whether a SwiftPM package can pull `mlx-swift-lm` by URL with its submodules
   and `unsafeFlags` intact.
