# M2 scout S4: what the node provides for the hub, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`) at `4884bc9`, written to file by the
orchestrator because scouts cannot write. Layr-Labs/d-inference was not
opened. The orchestrator re-read the trainer state, `attach` and the store's
public API. Paths are under `node/Sources/`. [I] marks an inference. Frozen
record.

## 1. Adapter store

| Fact | Citation |
|---|---|
| One directory per adapter: `adapter.safetensors` plus `adapter.json`, default `~/.uli/node/adapters` | `ULINode/AdapterStore.swift:23-24`, `:229-235`; `uli-node/NodeOptions.swift:39` |
| Ids match `^[a-z0-9][a-z0-9._-]{0,63}$` | `AdapterStore.swift:71-82` |
| `importFile(_:id:config:origin:)` takes `origin` `local` or `hub` | `AdapterStore.swift:17`, `:86-88` |
| `save` writes bank arrays and imports them with origin `local` | `AdapterStore.swift:123-129` |
| `acquire` pins and loads; `release` only unpins | `AdapterStore.swift:132-170` |
| No public remove; only `makeRoom` deletes, and only unpinned hub adapters | `AdapterStore.swift:258-278` |
| Load checks sidecar, sha256, bytes, base identity, keys, shape, dtype, finiteness | `AdapterStore.swift:280-339` |

## 2. The node executable

| Fact | Citation |
|---|---|
| Commands `serve` and `import-adapter`; flags `--host 127.0.0.1`, `--port 8080`, `--model`, `--base-id`, `--adapters`, `--kv-mib`, `--rank`, `--scale` | `uli-node/NodeOptions.swift:12-34`, `:76-83` |
| `model` is `<base>` or `<base>:<adapter>`; wrong base 404, bad id 400, unstored adapter 404 | `uli-node/NodeEngine.swift:87-103` |
| `/v1/models` lists the base and every stored adapter | `NodeEngine.swift:114-117` |
| Routes come from the vendored `MLXLMServer`; uli adds none | `vendor/mlx-swift-lm/Libraries/MLXLMServer/HTTP/MLXServerApplication.swift:44-229` |
| Client disconnect cancels the request | `NodeEngine.swift:177-180` |

## 3. Training on the scheduler

| Fact | Citation |
|---|---|
| `attach` pins the trainer's adapter only if it is resident and replaces any earlier trainer | `ULINode/EngineScheduler.swift:297-309` |
| `detachJob` and `detachJobAndWait` drop the suspended micro-step and release the pin | `EngineScheduler.swift:311-345` |
| A request naming the trainer's adapter fails `adapterNotServable` | `EngineScheduler.swift:484` |
| A job ends on `jobFinished` or a step error; the trainer is cleared | `EngineScheduler.swift:829-839` |
| Exposed: `microStepReports`, `gateSkips`, `stats`; the trainer itself is private | `EngineScheduler.swift:134`, `:347-401` |
| `Trainer` exposes `isFinished`, `microSteps`, `optimizerUpdates` | `ULINode/Trainer.swift:89-91` |

## 4. Trainer inputs

| Fact | Citation |
|---|---|
| `Trainer(base:bank:adapter:examples:config:)`; the adapter must exist in the bank, created by `bank.create` | `Trainer.swift:50-54`; `ULINode/AdapterBank.swift:77-90` |
| Examples are prompt and completion strings, tokenized at init | `Trainer.swift:61-66`; `ULINode/Contract.swift:69-77` |
| `TrainingConfig` defaults: `maxTokens` 256, `accumulation` 4, learning rate 1e-4, seed 0, epochs 1, `decayEpochs` 0 | `Contract.swift:79-102` |
| Only `uli-bench` reads datasets (`train.jsonl`, `heldout.jsonl`, `labels.json`) | `uli-bench/Support.swift:96-121` |

## 5. ULIError over HTTP

`NodeHTTPError.from` maps `unknownAdapter` 404, `invalidAdapterID` 400,
`adapterNotServable` and `adapterRowMismatch` 409, `adapterCacheFull` and
`engineRefused` 429, `stopped` 503 (`uli-node/NodeEngine.swift:27-55`). The
other cases fall through unmapped.

## Not found

1. A hub client, dataset or adapter upload or download, and fetch on a cache miss.
2. Job ids, job state, a job directory, registration or heartbeats.
3. Checkpoint or resume of trainer state.
4. A public `AdapterStore.remove` or any job-data deletion.
5. A save of a trained adapter into the store after training.
6. A job or admin HTTP route, a node-side dataset loader, a training progress getter on the scheduler, and a training cancel.
