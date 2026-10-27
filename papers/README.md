# Paper

Working title: Training in the gaps: co-resident LoRA fine-tuning on an idle consumer-Mac inference fleet.

Byline: Wisdom Okechukwu.

The paper is written after M2. Every number in it cites a page in [docs/reports/](../docs/reports/README.md); none is computed for the paper alone.

| Claim the paper needs | Evidence from spec 0001 |
|---|---|
| Adapters trained only in gaps learn a real task | A1 |
| Serving latency stays within one micro-step of baseline | A2, plus the micro-step size sweep |
| The base model exists once in memory | A3 |
| Base and adapter requests are served correctly side by side | A4, A5 |
| Interruptions leave training unchanged | A6 |
| The whole loop runs end to end | A8 |
| Preemption granularity trades serving latency against training throughput | The micro-step and layer-granular sweeps in M0 reports |

Related work to position against: FlexLLM (arXiv 2402.18789, NSDI '26), S-LoRA and Punica for multi-adapter serving, Darkbloom's own paper on private inference on idle Macs.
