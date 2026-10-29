# M1 scout B: per-request adapters, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`), written to file by the orchestrator
because scouts cannot write. Nothing was built, run or edited, and
Layr-Labs/d-inference was not opened. `CBV2` is
`vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`; `ULINODE`
is `node/Sources/ULINode`. [I] marks an inference from code, not a run.
Frozen record.

## 1. uli's adapter layer today

| Fact | Citation |
|---|---|
| One binding per bank, set by `setActive`; serving sets it before each step | `ULINODE/AdapterBank.swift:100-111`, `ULINODE/Scheduler.swift:335` |
| A wrapped layer returns `y + (scale * ((x @ a) @ b))`, or `y` with no binding | `ULINODE/AdapterLayer.swift:32-40` |
| Wrappers subclass `QuantizedLinear` and `Linear` and share their arrays | `ULINODE/AdapterLayer.swift:44-78` |
| Targets: attention q, k, v, o; `linear_attn.out_proj`; MLP gate, up, down; 152 sites, 304 arrays on Qwen3.5-9B | `ULINODE/Contract.swift:39-43`; `docs/JOURNAL.md:71` |
| Files are plain safetensors, keys `layers.N.<target>.lora_a` `[in, r]` and `lora_b` `[r, out]`; rank, scale and targets are not in the file | `ULINODE/AdapterBank.swift:46`, `:79-82`, `:122-143` |

## 2. EngineV2 forward shape

| Fact | Citation |
|---|---|
| No left padding; decode is `[B, 1]`; prefill is `[1, chunk]` per request, or an equal-length `[B, L]` cohort when every cache opts in | `CBV2/CBv2Contracts.swift:12-17`, `CBV2/EngineLoopV2.swift:31-33`, `:4399-4400`, `:4515-4533` |
| The step seam is `forward(tokens:caches:)`, with a recurrent variant taking per-row recurrent state and position ids | `CBV2/EngineLoopV2.swift:34-36`, `CBV2/RecurrentStateV2.swift:779-785` |
| `CBv2Request` has `positionState` and `cacheSalt` and no adapter field | `CBV2/CBv2Contracts.swift:75-121` |

## 3. Per-row state reaching linear layers

No per-row or per-token adapter channel exists. "Adapter" in CBv2 comments
means a model wrapper type (`CBV2/SteppableAdapterV2.swift:3-19`); the
"adapter row splitting" comment at `CBV2/ForwardShapeDispatchV2.swift:46-47`
has no implementing code. The task-local and thread-local values in CBv2
carry Qwen4 position flags and diagnostic scalars only. Linear layers take
only the input tensor (`Libraries/MLXLLM/Models/Qwen35.swift:1331`), so a
per-row adapter needs state the bank sets before each forward.

## 4. Upstream LoRA

| Fact | Citation |
|---|---|
| `LoRAContainer`, `LoRALinear`, `QLoRALinear` wrap layers; one pair per layer, no per-request switch | `Libraries/MLXLMCommon/Adapters/LoRA/LoRAContainer.swift:106`, `LoRA+Layers.swift:26`, `:126`; `LoRAModel.swift:85-130` |
| `from(directory:)` reads `adapter_config.json` and `adapters.safetensors`, then updates with `.noUnusedKeys` | `LoRAContainer.swift:155-193` |
| Defaults: `numLayers` 16, rank 8, scale 10, every Linear as a key | `LoRAContainer.swift:44`, `:87`; `LoRAModel.swift:57-80` |
| Same forward and tensor orientation as uli | `LoRA+Layers.swift:53-56`, `:109-120` |
| QLoRA casts `x` to the scales dtype before the base call; uli passes `x` unchanged | `LoRA+Layers.swift:217`; `ULINODE/AdapterLayer.swift:58-59` |

Upstream cannot load uli's files as written: no config file, a different file
name, and key paths that start at `layers` instead of the model's full path
[I]. A4 needs a writer for upstream's layout with `numLayers` 32, the eight
v1 keys and uli's scale.

## 5. Qwen3.5 decode under EngineV2

| Fact | Citation |
|---|---|
| Dense model, 24 linear-attention and 8 full-attention layers, 4-bit affine, group 64 | model `config.json`; `Qwen35.swift:1721-1728` |
| Qwen3.5 conforms to the recurrent CBv2 forward seam | `Qwen35.swift:2685-2687`; `CBV2/EngineLoopV2.swift:3752-3754` |
| Only the four `in_proj_*` projections fuse; `out_proj`, attention q, k, v, o and the MLP run through their modules, so uli's wrappers run | `Qwen35.swift:275-277`, `:335-357`, `:569-571`, `:1807-1827` |
| MTP is off unless enabled and a drafter is passed; both default off | `Qwen35MTP.swift:19`; `CBV2/EngineV2.swift:289`, `:345-356`, `:868` |

## 6. Prefix cache across adapters

| Fact | Citation |
|---|---|
| Prefix caching is on per request by default | `CBV2/CBv2Contracts.swift:138` |
| Block hash inputs: domain, prompt contract, scope, parent, block index, tokens; no adapter | `CBV2/BlockHasher.swift:9-14`, `:56-89` |
| A per-request `cacheSalt` replaces the scope in the first block's hash | `CBV2/PrefixCacheV2.swift:179-190`; `CBV2/EngineV2.swift:1680` |

Two requests with the same tokens and salt but different adapters would share
cached KV, which is wrong for the second adapter [I]: wrapped k and v
projections write KV directly, and every wrapped layer changes later layers'
inputs.

## Not found

1. Any per-row or batched LoRA in the vendored package.
2. A construction site for `CBv2SteppableLanguageModelAdapter` with
   Qwen3.5 in this tree.
3. Whether EngineV2 runs the model in eval mode; not checked.
