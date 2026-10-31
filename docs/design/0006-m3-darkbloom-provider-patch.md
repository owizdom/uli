# Design 0006: M3, uli inside the Darkbloom provider

> Last updated: 2026-10-31

Status: Approved by the approver, 2026-10-31, with D1 to D4 as recommended. D5: the approver rents a cloud Mac at or above 24 GB for M3-A6 once the local tests pass.

M3 meets [spec 0001](../specs/0001-uli-v1.md) goal G14: a research-only patch to the Darkbloom provider that exposes its training gaps and runs one uli job in local direct mode on a Mac that meets the model's memory floor. Until now uli has trained inside its own node, which drives Darkbloom's open engine. M3 moves the same training into Darkbloom's own provider process, the program real providers run.

Evidence read for it: the [M3 scout report](../reports/2026-10-31-m3-scouts-s7-s10.md) (S7 to S10), [design 0004](0004-m1-adapter-serving-on-enginev2.md), [design 0005](0005-m2-hub-jobs-and-resume.md), the [M2 close](../reports/2026-10-30-m2-close.md), and the d-inference `LICENSE`. Citations into d-inference name the snapshot (PIN `bab16fe8a` or HEAD `6ffeaf06c`) and a path under `provider-swift/Sources/`.

## 1. Objective

One uli job trains to completion inside a patched `darkbloom start --local` provider serving Qwen3.5-9B, in the engine's idle calls, while the provider keeps serving requests. The finished adapter is served by the same provider and answers the 100 held-out Banking77 rows as well as M2's did.

## 2. Non-goals

- Fleet mode. No coordinator, no attestation, no routing of real Darkbloom traffic. A patched build has a different binary hash and cannot attest (S9).
- Privacy layer 2. Datasets and adapters get uli v1's handling (spec 0001, section 4.6), not prompt-grade encryption. Section 8 maps the gap; closing it is a later milestone.
- Shipping to providers or opening an upstream pull request inside M3. The patch is offered upstream after M3 closes, on Darkbloom's terms.
- Other models, the cluster runtime, and multi-node work.
- Any d-inference code inside uli's directories (spec 0001, section 4.7).

## 3. Decisions for approval

| # | Question | Options | Recommendation | Why |
|---|---|---|---|---|
| D1 | Which d-inference to patch | PIN `bab16fe8a` (engine `aee6ebb6`, uli's measured base) or HEAD `6ffeaf06c` (engine `7933a0fa`) | HEAD, frozen at one commit for the whole milestone | The patch is offered upstream, and HEAD is what Darkbloom runs. On `7933a0fa`, `0003` applies cleanly and `0001` and `0002` each fail at one spot where upstream added an argument (S10). The uli node stays on `aee6ebb6` |
| D2 | How a job enters the provider | (a) a CLI flag naming a job folder; (b) the node job protocol of design 0005 on the provider's local HTTP server | (b) | The uli hub and CLI then drive a Darkbloom provider exactly as they drive a uli node, so `uli submit`, `watch` and `eval` work unchanged and M2's end-to-end script becomes M3's test |
| D3 | The 16 GB development Mac | Develop on 16 GB with a research-only switch that zeroes the load gate's headroom term; or develop only on 24 GB | 16 GB with the switch, exit run on 24 GB | No flag bypasses the gate today, and its formula refuses 16 GiB even when idle (S8). The switch is off by default and named for research. The exit test (M3-A6) runs with it off |
| D4 | The memory-pressure gate stall (M2's first follow-up) | Fix it in M3, or leave it to Phase 0 | Fix it in M3, as track G | Every M3 run is long and unattended. The stall held training off for about 55 minutes in M2 and never cleared on its own |
| D5 | The 24 GB Mac | Owned, borrowed, rented by the hour, or Darkbloom's test hardware | Decided: a rented cloud Mac, after the local tests pass | Without one, M3-A6 cannot run and M3 cannot close |

## 4. What the provider looks like (S7, S8)

- `darkbloom start --local --model <id>` runs a coordinator-less provider with an OpenAI-style HTTP API, through `StandaloneServer` (PIN `ProviderCore/Server/StandaloneServer.swift:145`). The code admits `qwen3_5` there although the doc names only gpt-oss and gemma-4.
- The engine is built in `EngineV2Factory+Production.swift` (PIN `:361`) with no loop observer. Both the engine and the model container are internal to `ProviderCore`.
- uli's artifact advertises vision, so the provider loads it on the vision path, where the engine runs a separate text target over the same weight arrays (PIN `EngineV2SlotFactory+MTP.swift:93-109`). Adapters must attach to that text target.
- The engine watchdog flags any step over 30 s, idle work included. uli's longest piece had p99 0.145 s in M1.
- The provider already watches memory pressure and the last inference time, and does not read swap.

## 5. Design

### 5.1 Patches

| Patch set | Base | Content |
|---|---|---|
| `patches/mlx-swift-lm/` at `7933a0fa` | Layr-Labs/mlx-swift-lm | `0001` and `0002` rebased onto the new argument lists; `0003` unchanged. The `aee6ebb6` set stays for the uli node |
| `patches/d-inference/` at `6ffeaf06c` | Layr-Labs/d-inference | `0001-uli-research-hooks`: an optional loop-observer parameter through the production engine factory; an accessor that hands the engine's text-target model and the engine to a registered training host; the research headroom switch (D3). `0002-uli-job-routes`: the design 0005 node routes on the local server, compiled only when the research flag is set |

The Darkbloom `LICENSE` is copied beside the first d-inference patch. The patches change nothing when the research flag is off; M3-A1 tests that.

### 5.2 Where uli's code runs

uli's training code (`ULINode`: scheduler, gate, trainer, adapter bank, job runner) is MIT and is added to the patched provider as a Swift package dependency by local path. The glue that adapts provider types to uli's protocols lives in d-inference patch `0002`, because it names provider types. No d-inference source enters uli's directories.

The glue registers a training host when the provider loads Qwen3.5-9B. The host installs uli's observer on the engine, attaches the adapter bank to the text target's linear layers, and serves the node routes. The scheduler, gate and trainer are the ones M1 and M2 measured.

### 5.3 Memory

The provider's MLX limit on 16 GiB is 10 GiB. The training gate keeps uli's 1.5 GB MLX headroom check and reads the provider's own limit. With D3's switch on, the load gate needs about 10.8 GiB available; the KV guard may still unload the model under load, and M3-A3 records any unload.

### 5.4 The gate fix (D4)

Pause on critical pressure; on warning, pause only while available memory is under a threshold set from M2's numbers (44% available at the stall). Log the refusing reason on every pause, with the gate's inputs. The fix lands in uli's `TrainingGate`, so the uli node gets it too.

The contract tests T15 target:

- `TrainingGate.Reading` gains `availableBytes: Int?` (memory the system can hand out without swapping: free, inactive, speculative and purgeable pages) and `physicalBytes: Int`.
- `TrainingGate.init` gains `minAvailableFractionOnWarning: Double = 0.20` and `log: @escaping @Sendable (String) -> Void`. `live()` passes a logger that writes to standard error.
- `Reason` replaces `pressure` with `criticalPressure` and `warningLowAvailable`. Pressure level 1 is normal, 2 warning, 4 critical, as `SystemProbe.memoryPressure()` reports.
- Normal pressure trains. Warning trains while `availableBytes` is at least the fraction of `physicalBytes`, and refuses with `warningLowAvailable` below it. Critical refuses with `criticalPressure`. A warning reading with `availableBytes` nil refuses with `unreadable`. The headroom, free-memory and swap checks keep their order and meaning.
- `check()` logs one line when the gate starts refusing or the reason changes, naming the reason and every input of the reading, and one line when it allows training again. Repeated identical refusals log nothing more.

## 6. Acceptance tests

| Test | Pass when |
|---|---|
| M3-A1 | All patches apply in order to their pinned bases with `git apply --check`; the patched provider builds; `make provider-test` matches the unpatched baseline's counts with 0 skipped, research flag off |
| M3-A2 | With the research flag on and no job, 20 fixed prompts at temperature 0 return the same tokens as the unpatched provider |
| M3-A3 | `uli submit` through the hub to the patched local provider trains the Banking77 job of M2 to completion with no manual step, and the provider logs no engine-unhealthy mark |
| M3-A4 | During M3-A3, at 0.2 requests per second through the provider's own API, training adds at most 0.25 s p99 to time to first token against a paired no-training run |
| M3-A5 | The provider serves the finished adapter by name; on the same 100 held-out rows it scores within 3 points of M2's 90, and base requests in the same batch match M3-A2 |
| M3-A6 | M3-A3 to M3-A5 pass on a Mac at or above the catalog's 24 GB floor with the research headroom switch off |
| M3-A7 | The job's dataset folder is gone when the job ends, as in A10 |
| M3-G1 | Gate unit tests: warning with ample memory trains; warning with low memory pauses; critical pauses; every pause logs its reason and inputs |

Runs on 16 GB with the switch on are reported as development runs and never as the exit.

## 7. Pre-mortem

It is M3's close date and M3 did not close. The likely reasons, most likely first:

1. No 24 GB Mac. Mitigation: D5 is decided: a rented cloud Mac.
2. Adapters attach to the wrong model on the vision path and training does nothing to served answers. Mitigation: the first test of track D asserts that a nonzero adapter changes the engine's logits.
3. Upstream moves again and the patch rebases twice. Mitigation: D1 freezes one HEAD commit; rebase once, at the upstream offer.
4. The provider's KV guard unloads the model mid-job. Mitigation: M3-A3 logs unloads, and the job resumes from its checkpoint per design 0005.
5. The provider's test suite is slow or flaky on this Mac. Mitigation: record the unpatched baseline first, in wave 1.
6. Darkbloom declines the integration. M3 still produces research evidence and a paper section; roadmap checkpoint "Darkbloom declines" applies.

## 8. Mapping uli's data onto Darkbloom's privacy model

Spec 0001, section 4.6 makes this M3 work.

| Darkbloom protects a prompt with | A uli dataset or adapter in M3 |
|---|---|
| NaCl box to a per-process key, bound to a Secure Enclave attestation | Not used. Direct mode is plain HTTP with a token for prompts too (S9) |
| Plaintext only inside the hardened provider process | The dataset is written to the job folder on disk, as in uli v1 |
| Debugger denial, no core dumps, environment scrub in release builds | Inherited by training in a release build of the patched provider; a debug build has none |
| Darkbloom's stated limits: the provider is the plaintext endpoint; no guaranteed memory wiping | Apply equally to training data |

Two facts shape the later milestone: the provider's key changes on every restart, so a dataset sealed to it would not survive uli's resume; and responses are text streams, so an adapter has no binary return path today.

## 9. Tracks for wave 16

| Track | Owns | Tests first |
|---|---|---|
| P, patches | `patches/mlx-swift-lm/` rebased set; `scripts/bootstrap.sh` support for two bases | M3-A1 apply checks |
| D, provider patch | `patches/d-inference/` | M3-A1 build and suite; M3-A2; the logits test from pre-mortem 2 |
| G, gate | `node/Sources/ULINode/TrainingGate.swift`, its tests | M3-G1 |
| E, end to end | `demo/m3-provider.sh`, the evidence bundle | M3-A3 to M3-A7 |

`scripts/bootstrap.sh` ran again in the main checkout on 2026-10-31; its `vendor/mlx-swift-lm` lacked patch `0003`'s call sites (S7, re-checked) and now has them.

## 10. Seam contract

Written in wave 16 by track C5 before any test or implementation of track D.
