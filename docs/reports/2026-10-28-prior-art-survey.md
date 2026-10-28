# Prior-art survey for co-resident training, 2026-10-28

> Last updated: 2026-10-28

A survey of published systems and patents close to uli, made before writing
the paper. It supersedes the prior-art section of the
[2026-10-27 gap report](2026-10-27-darkbloom-gap-and-prior-art.md), which
named FlexLLM only. Three systems overlap uli more than FlexLLM does. This is a
record of what the sources disclose, not a legal opinion. Frozen
record.

## Method

A research agent read each source this session and labelled what it read
from the source (VERIFIED) apart from what it summarised from a title and
prior knowledge (BACKGROUND). The orchestrator re-checked the three closest
items against their own pages: LLMStation's title page (ATC '25 proceedings,
page 1639), and the arXiv abstract pages of DeltaServe and LOCAL.

## Closest systems

| System | Venue, date | What it discloses that uli also does | What it does not disclose |
|---|---|---|---|
| [LLMStation](https://www.usenix.org/system/files/atc25-he-yongjun.pdf), "Resource Multiplexing in Tuning and Serving Large Language Models" | USENIX ATC '25, July 2025 | One base model shared by PEFT tuning and inference; "an Autograd engine that transforms a tuning task into a suspendable pipeline", suspending backward per layer or per operator; tuning pauses during prefill | A forward split into resumable pieces; per-sublayer backward recompute by VJP from a stored hidden state; a separate update piece; a quantized base; Apple Silicon |
| [DeltaServe](https://arxiv.org/abs/2607.28848) | arXiv, 30 July 2026 | LoRA fine-tuning in idle inference capacity on shared frozen weights; backward yields at every layer boundary and recomputes layers from saved inputs; admission by activation-buffer room | Backward runs in a separate subprocess; an interrupted forward is rerun, not resumed; nothing finer than a layer; no quantized base, no Macs |
| [LOCAL](https://arxiv.org/abs/2608.15241) | arXiv, 15 August 2026 | One model instance shared by inference and adaptation on one 24 GB GPU; training yields at safe boundaries; training state stays private until a staged version is published; memory admission | No layer or sublayer pieces; FP16 base; does not say whether training shares the inference process |
| [FlexLLM](https://arxiv.org/abs/2402.18789) | NSDI '26 | One backbone shared by fine-tuning and inference; backward layer by layer in token windows | Co-batches tokens every iteration instead of training only in gaps; not resumable piece by piece |

Further work in the same area: FineInfer (EuroMLSys '24, iteration-level
switching), Loquetier (NeurIPS '25, fused kernels), CoLLM and Symbiosis
(cluster scale), Orion (EuroSys '24, kernel-level GPU sharing between separate
training and inference jobs), ConServe (layer-wise preemption of offline
inference), and multi-LoRA serving (S-LoRA, Punica, dLoRA), which covers serving
a finished adapter per request.

## Idle-time training and patents

Federated learning already trains on phones only when they are idle and
charging ([Gboard FL](https://arxiv.org/abs/1812.02903); Google
[US11138517B2](https://patents.google.com/patent/US11138517B2/en)). There the
device is idle because its user is, not because an inference queue is empty,
and no server shares the weights. Accelerator preemption patents exist
([US12014202B2](https://patents.google.com/patent/US12014202B2/en),
instruction-level context save for inference or learning tasks). The survey
found no patent claiming fine-tuning interleaved with serving on the same
weights, or training scheduled into inference idle gaps. The
[Darkbloom patent draft, Claim 22](https://github.com/Layr-Labs/d-inference/blob/8effff7f7067fec70b2e3b58de0a4ba47ea3986c/papers/provisional-patent-draft.md#L642)
lists fine-tuning as a protected workload, with no scheduling.

## Findings

1. Sharing one base model between fine-tuning and serving is established
   prior art, on datacenter and consumer GPUs, from 2024 to August 2026.
2. Suspending a training step at layer boundaries to give inference priority
   is also published (LLMStation, DeltaServe).
3. Features of uli the survey did not find disclosed, each narrow:
   - forward pieces at sublayer granularity that resume instead of rerunning;
   - backward pieces per sublayer, each recomputing its sublayer by VJP from
     one stored hidden state, with a queue check between pieces;
   - one update piece as the only point where a suspended step becomes
     visible to serving;
   - training on the quantized resident weights the engine serves, in the
     engine's own process;
   - Apple Silicon unified memory with a capped ML buffer cache and a headroom
     check per piece;
   - gap-scheduled training on provider nodes of a decentralized, attested
     inference network, producing adapters any node with the same base can
     serve.
4. uli's claim to newness is therefore its platform and mechanics, consumer
   Macs inside a production inference engine on a quantized base, not the
   idea of co-serving training and inference.

## Not established

1. Full claims of the patents listed; Google Patents pages were truncated.
2. A USPTO, EPO or CNIPA full-text search; applications filed after about
   April 2025 are unpublished.
3. The evaluation sections of LLMStation and the full Loquetier, Symbiosis
   and CoLLM papers.
4. Later versions of the 2026 preprints.
