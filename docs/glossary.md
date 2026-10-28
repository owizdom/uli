# Glossary

> Last updated: 2026-10-28

One name per thing. Docs and code use these words with these meanings.

| Term | Meaning |
|---|---|
| base model | The frozen, quantized model a node holds in memory and serves, such as Qwen3.5-9B |
| adapter | A trained LoRA: low-rank matrices added to some of the base model's linear layers. Also called an uli |
| active adapter | The adapter the scheduler selects for the next forward pass; none for a base request |
| node | uli's process on one Mac: holds the base model, serves requests, trains in gaps |
| hub | uli's coordinating process: jobs, store, node registry, routing |
| job | One request to train one adapter on one dataset for one base model |
| gap | A period when a node has no inference request admitted or waiting |
| micro-step | One forward and backward pass of training on one example, run as a sequence of pieces that may be suspended between `advance` calls |
| optimizer update | One parameter update after gradients from one or more micro-steps accumulate |
| added wait | Extra time a request waits because training ran; A2 measures it per request as candidate-arm TTFT minus the TTFT of the same request in the paired baseline arm |
| co-resident training | Training that runs in the serving engine's own loop, on the same base weights the engine serves |
| layer-granular stepping | A micro-step split into per-layer forward and backward pieces, with the queue checked between them |
| pin | An exact upstream commit uli builds against |
| piece | One unit of a micro-step under layer-granular stepping: embed, one forward sublayer (the mixer or the MLP half of a layer), head, one backward sublayer, or update. A micro-step has 2·L·S + 3 pieces for L layers of S sublayers (131 for Qwen3.5 at 32 layers) |
| update piece | The last piece of a micro-step: gradient accumulation, the optimizer update every `accumulation` micro-steps, and `AdapterBank.replace` |
| suspended | A micro-step between two `advance` calls; it holds its own state and changes nothing visible until its update piece |
| longest piece | The longest single piece of a micro-step (`MicroStepReport.longestPieceNanos`); the most a request can wait behind training |
| evidence bundle | The files one `uli-bench` run writes: metadata, events, samples, summary and a hash manifest (design 0002) |
