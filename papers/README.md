# Paper

Title: Training in the Gaps: Fine-Tuning a Customer's Adapter inside a Live Inference Engine on a 16 GB Mac.

Byline: Wisdom Okechukwu.

Source and build: [`paper/uli.tex`](paper/uli.tex) and [`paper/refs.bib`](paper/refs.bib); `papers/paper/build.sh` builds [`paper/uli.pdf`](paper/uli.pdf) with pdflatex and bibtex. Every number in the paper cites a page in [docs/reports/](../docs/reports/README.md) in a LaTeX comment beside it; none is computed for the paper alone.

## Frame (approved 2026-10-30)

| Part | Content |
|---|---|
| Question | Can a customer's adapter be fine-tuned in the idle gaps of a live inference engine, on a 16 GB consumer Mac with a 4-bit base held in memory, without hurting serving, and resume exactly after the process is killed? |
| Why now | Value from one customer's labels, not token volume, is work small machines can do. OpenAI's deprecations page ends fine-tuning job creation for active customers on January 6, 2027, and fine-tunes stop with their base models (gpt-4o-mini and gpt-4.1-mini on January 14, 2027) |
| Prior art | LLMStation, FlexLLM, DeltaServe and LOCAL already share a base between serving and fine-tuning and suspend fine-tuning at fine granularity. The claim is narrow: Apple Silicon and MLX, a resident 4-bit base, a 16 GB machine, bit-exact resume after SIGKILL, and the end-to-end measurement |
| Claims, all measured | 1. The adapter learns the task: 91.2% against 73.6% on 500 held-out rows, and 90 against 69 of 100 rows through the hub. 2. Serving cost: added wait p99 0.134 s and longest piece p99 0.145 s at 0.2 requests per second, with TTFT shown beside the serving-only baseline; 0.296 GB of peak memory. 3. Exact resume: bit-identical across 304 arrays after SIGKILL. 4. The full loop works: hub, routing, data deletion |
| Honest failure | The memory-pressure gate stalled training for about 55 minutes and cleared only after manual help |
| Out of scope | Provider economics, lock-in, other Macs, other bases, RL |

Related work positioned against: LLMStation (USENIX ATC '25), DeltaServe (arXiv 2607.28848), LOCAL (arXiv 2608.15241) and FlexLLM (arXiv 2402.18789, NSDI '26) for shared-base co-serving of fine-tuning and inference; S-LoRA and Punica for multi-adapter serving. The [prior-art survey](../docs/reports/2026-10-28-prior-art-survey.md) says what each discloses.
