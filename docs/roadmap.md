# uli roadmap, November 2026 to October 2027

> Last updated: 2026-10-31

Status: Approved by Wisdom Okechukwu, 2026-10-31. M3 comes first, then Phase 0. Each phase becomes one or more milestones with its own spec, failing tests, review and close report, as M0 to M2 were.

## Where uli stands

Verified in the [M2 close](reports/2026-10-30-m2-close.md) and the [paper](../papers/paper/uli.pdf):

- One 16 GiB M1 Pro trains a LoRA adapter for Qwen3.5-9B (4-bit) inside the EngineV2 engine, in its idle calls, and serves it beside other adapters on one copy of the base.
- On Banking77 the adapter answers 90 of 100 held-out questions; the same base, given every label, answers 69.
- Training added at most 0.134 s to a waiting request (p99, one run at 0.2 requests per second), and 0.30 GB of memory.
- A hub and CLI take a dataset, run the job, survive a killed node with a bit-identical adapter, and delete the training data on both ends when the job ends.

What is not yet true: no adapter has been graded after training under live traffic; one Mac and one base have been measured; one API key serves everyone; transport is plain HTTP; the Mac's owner can read the data while it trains; the memory-pressure gate can stall a job for good.

## The bet

Generic token serving is a price and speed race that large data centers win. A model trained on one team's labels is different work: its value comes from the data, not from scale, so it fits machines that already exist. In two years, uli should be the easiest place to get your own small model: upload labelled examples in the format you already use, get back a model that beats a prompted base on your task with a report that proves it, and call it through the API you already call, trained and served on Macs with spare time, on Darkbloom's fleet or your own.

Three things must hold for the bet to pay. Each phase tests one of them before the next phase spends on it.

| Assumption | Tested by |
|---|---|
| Training in the gaps keeps working under real traffic and on other Macs and bases | Phase 0 and Phase 2 measurements |
| Teams with labelled data will move their small custom models here | Phase 1 design partners |
| A fleet of consumer Macs can run many customers' jobs and adapters safely and cheaply | Phase 2 and Phase 4 |

## The six pillars

Every feature below belongs to one pillar. A phase moves several pillars a step each instead of finishing one.

| Pillar | What "solid" means by October 2027 |
|---|---|
| 1. Training engine | Trains under live load without a stall; a validation split and early stopping chosen automatically; several base families and sizes; classification, extraction and short generation; preference tuning from feedback |
| 2. Serving | Hundreds of adapters per node with paging; batch and streaming APIs; output constrained to a label set or JSON schema; a fused per-row adapter kernel |
| 3. Platform | Accounts and keys; an OpenAI-compatible fine-tuning and chat API; datasets with checks; an eval report for every job; a fleet of nodes with placement and job migration; metering, then billing; a web console |
| 4. Privacy and trust | Customers isolated from each other; deletion on request; TLS everywhere; data encrypted at rest; a written retention rule with tests; then training inside a hardened provider process so the Mac's owner cannot read the data |
| 5. Reliability and operations | Structured logs with no customer text; metrics for every gate decision; node health; upgrades that do not kill jobs; soak runs on M1 to M5 Macs from 16 to 192 GB |
| 6. Research | Every claim measured and published with its limits; a second paper on fleet scheduling and multi-tenant interference |

## Next: M3, the Darkbloom patch (November 2026)

M3 follows M2, as spec 0001 set out: a research-only patch to the d-inference provider that exposes the training gaps and runs one uli job in local direct mode (spec 0001, G14).

- Two prerequisites first. Every Darkbloom catalog model needs a Mac with 24 GB or more, and the development Mac has 16 GB. The provider is proprietary, so the patch needs Darkbloom's agreement.
- Map uli's data handling onto Darkbloom's existing privacy model, as spec 0001 section 4.6 requires before any pitch.

Exit: one job runs in local direct mode on a Mac that meets the model's memory floor (spec 0001, section 6).

## Phase 0: harden v1 (after M3, three weeks)

Make the measured system safe to leave running and close the paper's main caveat.

- Fix the gate stall: pause on critical pressure, or on warning only while available memory is low, and log the reason for every pause.
- Guard job ids so a crafted id cannot reach outside the jobs folder; fill the progress fields `uli watch` shows during training.
- Train under live traffic: a full Banking77 job while the A2 load generator runs, overnight.
- Measure the batch shape customers will send: short prompts, label-sized answers, requests and tokens per second on the 16 GiB Mac.
- Make uli usable by agents: an MCP server and a skill file over the hub API, so an agent such as Hermes Agent or grokbot can upload a dataset, submit and watch a job, run the eval and chat with `<base>:<adapter>`. A Darkbloom provider who runs 7 devices asked for this on X on 2026-10-31 and offered to try it; they are the first user to onboard.
- Write spec 0002 for Phase 1, privacy layer 1 included.

Exit: the loaded job finishes without help and grades within 3 points of 90/100 on the same rows, with added wait p99 still under 0.25 s; the batch numbers are in a report; an agent trains and chats with an adapter through the MCP server with no human step.

## Phase 1: first real users (December 2026 to January 2027)

Make uli something a real team can use with its own data, timed to OpenAI's self-serve fine-tuning closing to new jobs on January 6, 2027.

- Accounts and per-customer keys. A job, its adapter and its chats belong to one customer; anyone else gets a 404.
- Delete on request, everywhere: dataset, checkpoint, adapter, caches. A retention rule in the docs, one test per line.
- TLS between client, hub and node; the dataset encrypted at rest on the node with a per-job key from the hub.
- An OpenAI-compatible surface: file upload, fine-tuning jobs (create, list, retrieve, cancel, events) and chat with the fine-tuned model id, so a team moves by changing a base URL and a key.
- Dataset checks before a job starts: format, label balance, duplicates, overlap between train and eval. A validation split held out automatically and early stopping on it, so no configuration is ever chosen on test rows again.
- An eval report for every job: adapter against the prompted base on held-out rows, the confusions that remain, and the cost of the run.
- A batch API in the OpenAI batch format, and answers constrained to the label set.
- A quickstart: move an OpenAI fine-tune to uli in ten minutes.

Exit: three design-partner teams each train at least one model on their own data and send at least 1,000 real requests; on each team's held-out rows the adapter beats the prompted base.

## Phase 2: the fleet (February to April 2027)

Run many customers on many Macs, including Darkbloom's.

- A hub that places jobs fleet-wide by chip, memory and headroom, and moves a job to another Mac when its node dies, resuming from the last checkpoint.
- More bases, each passing an A1-style learning test before it is offered: Qwen3.5 at several sizes, a dense Gemma, a Llama 8B.
- Adapter paging: hundreds of adapters per node, an in-memory cache with a disk tier, and the cold-load time measured.
- Metering of training and serving per customer, and the metrics and logs from pillar 5.

Exit: a job killed on one Mac resumes on another and ends with the same adapter; jobs run across at least three Macs, one of them a Darkbloom provider; one 16 GiB node serves 200 adapters within the added-wait bound.

## Phase 3: breadth and quality (May to July 2027)

Cover the tasks teams actually bring, without hand tuning.

- Task types: classification, field extraction to a JSON schema, short generation such as replies and summaries, each with its own eval.
- Configuration chosen from the dataset on the validation split: rank, epochs, learning rate.
- Preference tuning from thumbs up and down, and continual tuning: new labels each night become a new adapter version with promote and roll back.
- MoE bases on Macs with 36 GB or more.
- The web console: upload, watch, the eval report, a chat playground, keys and usage. Billing, priced with the Darkbloom team.
- Paper 2: placement, migration and multi-tenant interference across the fleet.

Exit: ten teams using uli in production; a public comparison on three open tasks of adapter, prompted base and a hosted frontier model, with accuracy and cost each.

## Phase 4: trust and scale (August to October 2027)

Remove the remaining reasons a careful team would say no.

- Privacy layer 2: training inside the hardened provider process, with the dataset delivered encrypted to that process.
- The fused per-row adapter kernel, for throughput when many adapters share a batch.
- Tuning against checkable answers for tasks that have them: extraction that must match a schema, code that must pass tests.
- Service levels, runbooks, and upgrades that leave running jobs alone.
- The open-source decision for the node library, taken deliberately because it cannot be undone.

Exit targets are set at the Phase 3 close from real usage, not guessed now.

## 2028: the shape it grows into

- Every team that has labels has its own small model, retrained as new labels arrive.
- A private mode: train and serve on your own Mac, with nothing leaving it.
- Vision input, tool calls and multi-token prediction for adapters (spec 0001, L8).
- The fleet runs on whatever Macs have spare time, not only one network's.

## Checkpoints

| When | If | Then |
|---|---|---|
| End of Phase 0 | Training under load misses the quality or wait bound | Rework the scheduler before Phase 1 |
| End of Phase 1 | Fewer than two design partners after real effort | Lead with the private mode on a single Mac, which reuses all the engine work |
| M3 | Darkbloom declines the integration | Run the fleet on Macs we recruit, or stay local-first |
| Every phase close | A cost per job above what hosted fine-tuning charges for the same task | Fix the cost before adding features |

## What uli will not build

- A race on price per token against data centers.
- Its own GPU cluster.
- A general chatbot or a frontier-size model.
- Its own verification or attestation scheme; trust comes from the platform the node runs in.

## How the work runs

Each phase is split into milestones of a few weeks. Each milestone follows the same steps as M0 to M2: a spec the approver signs, failing tests first, implementers in worktrees with disjoint files, an independent review limited to findings in scope, a measured close report, and docs moving with every change. Numbers that reach the site, a post or a paper come from a report.
