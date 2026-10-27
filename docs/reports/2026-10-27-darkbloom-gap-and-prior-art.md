# Darkbloom gap and prior art for co-resident LoRA, 2026-10-27

> Last updated: 2026-10-27

What Darkbloom already has, what it lacks, what is published elsewhere, and
which constraints shape uli, as checked on 2026-10-27. Frozen record; line
numbers refer to the commits named.

## Sources inspected

| Source | Revision |
|---|---|
| Layr-Labs/d-inference | `origin/master` `bab16fe8a`, committed 2026-10-26 |
| Layr-Labs/mlx-swift-lm | `aee6ebb6`, committed 2026-10-24, the pin at d-inference `bab16fe8a` |
| Darkbloom live API | `https://api.darkbloom.dev/v1/stats` snapshot `2026-10-27T11:21:33Z`; `/v1/models/catalog` same hour |
| GitHub search | `gh search issues` and `gh search prs` on Layr-Labs/d-inference, same day |

## What Darkbloom already covers

| Finding | Evidence |
|---|---|
| Fine-tuning on private datasets is a patent claim | `papers/provisional-patent-draft.md:642` (Claim 22), `:514` (section A11) |
| The paper lists fine-tuning under general private compute | `papers/dginf-private-inference.tex:1186` |
| The paper lists multi-Mac sharding over Thunderbolt 5 RDMA | `papers/dginf-private-inference.tex:1180` |
| Custom models are full-weight publications behind a publishing key | `docs/architecture/model-registry.md:75-84`; `docs/reference/model-registry-format.md:128-132` |
| A Mac can be handed to other work only by draining and unloading every model | `docs/architecture/addon-hold.md`, mechanism steps 1-3 (merged in #1620) |
| A disk-backed prefix cache exists | issues #1384, #867; `docs/architecture/prefix-cache.md` |

## What Darkbloom lacks

| Finding | Evidence |
|---|---|
| No LoRA in the provider. The only whole-word match in `provider-swift/Sources` is a path inside a code comment | `provider-swift/Sources/ProviderCoreFoundation/ManifestBuilder.swift:134` |
| No issue or PR mentions LoRA, fine-tuning, multi-LoRA or co-serving with training | `gh search` for `lora`, `fine-tun`, `multi-lora`, `training`, `co-serving` returned none on topic |
| A second GPU process on a provider Mac is starved on macOS 27 | issue #1116 (open): co-resident engine at 0.38x of solo decode, then zero tokens in 60 s at 27 requests per minute |

## The engine is MIT-licensed; the provider is not

| Finding | Evidence |
|---|---|
| d-inference is under the Darkbloom License Agreement: derivative works only on the Darkbloom platform (s.1); research and contributions permitted (s.2); no competing hosted service (s.3) | d-inference `LICENSE`, added in `dde67b281` (#173) |
| `mlx-swift-lm`, `mlx-swift` and `mlx` carry the MIT license | `LICENSE` at each pin |
| EngineV2 and continuous batching v2 live in `mlx-swift-lm` | `Libraries/MLXLMCommon/ContinuousBatchingV2/` (216 paths matching `cbv2` at `aee6ebb6`), including `EngineLoopV2.swift`, `EngineV2.swift` |
| Some files there carry an "Eigen Labs" copyright header under the repository's MIT license | e.g. `Executables/mlx-server/main.swift:1` |
| LoRA layers exist, including for quantized weights | `Libraries/MLXLMCommon/Adapters/LoRA/LoRA+Layers.swift:25` (`LoRALinear`), `:100` (`QLoRALinear`); `Libraries/MLXLLM/LoraTrain.swift` |
| Qwen3.5 declares its LoRA layers | `Libraries/MLXLLM/Models/Qwen35.swift:2552` (`extension Qwen35TextModel: LoRAModel`) |
| The gated-delta recurrence has a trainable path with chunked recompute; the Metal kernels have no gradient | `Libraries/MLXLMCommon/GatedDelta.swift:809-816` (comment and `gatedDeltaRecomputeChunk = 16`), `:922-925` (`useKernel: false` is for training) |

## Live network

| Metric | Value |
|---|---|
| Active providers | 1,131 |
| Utilization | 0.0556 |
| Token-budget utilization | 0.0073 |
| Active requests / queued | 299 / 0 |
| Capacity | 22,498 tokens per second |
| Last 24 h | 4,572,033 requests; 12,326,758,620 prompt and 1,089,838,768 completion tokens |
| Providers per model | gemma-4-26b-qat-4bit 560; qwen3.6-35b-a3b-vl-mtp-mxfp8 517; gpt-oss-20b 440; Qwen3.5-9B 270 routable |

## Catalog facts that bound v1

| Model | Size | Catalog RAM floor | Note |
|---|---|---|---|
| Qwen3.5-9B | 6.11 GB, fp4 | 24 GB | Dense; artifact `EigenLabs/Qwen3.5-9B-MLX-4bit-mtp` at `556dcba57d`, Apache-2.0, weight hash `127de76b...c24b` |
| gemma-4-26b-qat-4bit | 15.64 GB, 4-bit | 36 GB | MoE |
| gpt-oss-20b | 12.10 GB, fp8 | 24 GB | MoE |

Every catalog model has a floor of at least 24 GB.

## Development machine

MacBookPro18,3, Apple M1 Pro, 16 GB, macOS 26.2, Swift 6.3.3 with Xcode and
the Metal toolchain, Go 1.27.1.

## Prior art outside Darkbloom

| Work | What it shows |
|---|---|
| FlexLLM (arXiv 2402.18789, NSDI '26) | Token-level co-serving of inference and parameter-efficient fine-tuning on shared base weights on datacenter GPUs; reports 1.9-4.8x fine-tuning throughput under heavy inference load and 2.5-6.8x under light load while meeting latency targets |
| Fireworks multi-LoRA | Hundreds of LoRAs served on one base deployment. Its pricing page says serverless LoRA costs the base rate; its billing FAQ describes per-GPU-second deployments, so the price claim is inconsistent across its own pages |

## Conclusion

Relative to Darkbloom, two things are new: training inside the serving engine
on the resident base between requests, and serving small adapters on warm
bases. Neither is new as research. The Darkbloom-specific constraint is that a
second GPU process fares badly on a provider Mac (#1116), which favors
training inside the engine's own loop.

## Not established on this date

1. Whether Darkbloom has private work on adapters or training.
2. LoRA training throughput on the development Mac.
3. Whether a LoRA on the 4-bit Qwen3.5-9B reaches useful accuracy on a real task.
4. Whether Qwen3.5's forward switches to the trainable gated-delta path in
   training mode by itself.
