# Reports

> Last updated: 2026-10-31

Dated measurements and findings. Frozen once landed; a newer report supersedes
an older one instead of editing it. Reports and evidence from 2026-10-28 cite
commit hashes from before a message-only rewrite of `main`; the
[commit map](commit-map.md) gives each one's current hash.

| Date | Report |
|---|---|
| 2026-10-27 | [Darkbloom gap and prior art for co-resident LoRA](2026-10-27-darkbloom-gap-and-prior-art.md) |
| 2026-10-27 | [Wave 0 scout answers for spec 0001](2026-10-27-wave0-scout-answers.md) |
| 2026-10-27 | [A3 memory run](2026-10-27-a3-memory.md): peak +1.19 GB fails, active +258 MB passes; micro-steps 2.5 to 7.8 s; decode 30.5 tokens per second |
| 2026-10-27 | [A3 and A2 with layer-granular stepping](2026-10-27-layered-a3-a2.md): A3 passes (peak +0.20 GB); A2 added wait p99 0.56 s, longest piece p99 1.04 s fails, 0.8 updates per minute fails |
| 2026-10-27 | [A1 learning run](2026-10-27-a1-learning.md): invalid (2 sampler gaps); adapter 79.0% vs base 73.8% with labels, +5.2 points against +15 |
| 2026-10-28 | [A2 without and with a cache cap](2026-10-28-a2-cache-cap.md): the 1 GiB cap halves the median longest piece (0.21 s) and passes the update rate; p99 0.66 s still fails |
| 2026-10-28 | [A2 with the head on completion positions](2026-10-28-a2-head-fix.md): backward pieces are now the tail (p99 0.67 s); one arm's serving slowdown pushed added wait p99 to 9.52 s |
| 2026-10-28 | [A1 tuning round 1, two epochs](2026-10-28-a1-two-epochs.md): first valid A1 run; adapter 86.2% against base 73.8%, +12.4 against the locked +15 (fail); 13.8 tokens per second on an idle Mac |
| 2026-10-28 | [Prior-art survey](2026-10-28-prior-art-survey.md): LLMStation, DeltaServe and LOCAL already share a base model between fine-tuning and serving with suspendable training; uli's newness is its platform and sublayer mechanics |
| 2026-10-28 | [A2 with sublayer pieces](2026-10-28-a2-sublayer-pieces.md): typical pieces 0.01 to 0.08 s, but longest piece p99 0.83 s from the gated-delta mixer backward and spikes under heavy memory pressure; TTFT p99 passes, update rate 0.7 per minute fails |
| 2026-10-28 | [A1 tuning round 2, three epochs with decay](2026-10-28-a1-three-epochs-decay.md): A1 passes; adapter 91.2% against base 73.8%, +17.4 against the locked +15; 44 misses, all near-neighbour intents; 16.4 tokens per second on an idle Mac |
| 2026-10-28 | [A2 on a quiet machine](2026-10-28-a2-quiet-machine.md): every A2 verdict passes with no code change; longest piece p99 0.136 s, 0 swap-outs; update rate 1.0 per minute, at its threshold |
| 2026-10-28 | [A2 on a quiet machine, repeat](2026-10-28-a2-quiet-repeat.md): passes again; longest piece p99 0.130 s, 1.1 updates per minute in the slowest arm |
| 2026-10-28 | [M0 go or no-go](2026-10-28-m0-go-no-go.md): A3, A5, A6 met; A1 and A2 not met; no kill criterion met; continue with named levers |
| 2026-10-28 | [M0 close](2026-10-28-m0-close.md): A1, A2, A3, A5, A6 all pass on the 16 GiB M1 Pro; supersedes the morning's go or no-go; margins on free memory and update rate |
| 2026-10-29 | [M1 scout A: driving EngineV2](2026-10-29-m1-scout-a-enginev2.md): public API drives it; no idle hook, so patch `0003` goes in the idle branch; the loop polls every 1 ms on a private serial queue |
| 2026-10-29 | [M1 scout B: per-request adapters](2026-10-29-m1-scout-b-adapters.md): no per-row adapter channel in EngineV2; prefix-cache hash has no adapter input, `cacheSalt` can separate them; upstream LoRA cannot read uli's files as written |
| 2026-10-29 | [M1 scout C: node, pins and harness](2026-10-29-m1-scout-c-node.md): MLXLMServer is reusable but ships a single-request engine; the mlx-swift pin gap is one submodule bump |
| 2026-10-29 | [M1 close](2026-10-29-m1-close.md): A1 to A6 pass on EngineV2 on the 16 GiB M1 Pro; A2 at 0.2 requests per second with a training warm-up, longest piece p99 0.145 s; A1e bit-identical over 200 micro-steps; A4 20 of 20 prompts identical |
| 2026-10-29 | [M2 scout S4: the node's surfaces for the hub](2026-10-29-m2-scout-s4-node.md): store, HTTP and scheduler are in place; no hub client, job folder, checkpoint, adapter remove or training cancel yet |
| 2026-10-29 | [M2 scout S5: checkpoint state](2026-10-29-m2-scout-s5-checkpoint.md): data order and learning rate derive from the micro-step count; AdamW moments can be read but not restored through the public API |
| 2026-10-29 | [M2 scout S6: conventions, data and prompts](2026-10-29-m2-scout-s6-conventions-prompts.md): the node's chat path renders A1's prompt with the same template; graders must apply A1's first-line rule |
| 2026-10-30 | [M2 close](2026-10-30-m2-close.md): A7 to A10 pass; adapter 90 of 100 against the base's 69 through the hub; two SIGKILLs resumed from the last checkpoint and the adapter equals A1 round 2's in all 304 arrays; the gate held training off for about 55 min under memory pressure |
| 2026-10-31 | [M3 scouts S7 to S10: the Darkbloom provider](2026-10-31-m3-scouts-s7-s10.md): direct mode exists; the engine has no observer seam; the load gate refuses 16 GB; patches `0001` and `0002` need a rebase on upstream's engine |
| 2026-10-31 | [M3 close](2026-10-31-m3-close.md): one hub job trains inside the patched Darkbloom provider on a 24 GiB M6; adapter 91 of 100; training adds 0.029 s p99 to time to first token; A1's provider suites not run (no Xcode) |
