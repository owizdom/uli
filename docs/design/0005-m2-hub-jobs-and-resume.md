# Design 0005: M2, the hub, jobs and checkpoint resume

> Last updated: 2026-10-29

Status: Proposed, 2026-10-29. Awaits the approver; no track in section 11 starts before the approver accepts it.

How uli gets from a node that trains in process (M1) to the loop a customer
uses: submit a dataset, watch the job, cancel it, and chat with the finished
adapter through one hub. It decides the hub, the node and hub protocol, the
dataset format, checkpoint and resume, the `uli` CLI, the end-to-end run and
the tests. It meets [spec 0001](../specs/0001-uli-v1.md) goals G9 to G13 and
milestone M2: A7 to A10 pass.

Evidence read for it: the three M2 scout reports
([S4, node](../reports/2026-10-29-m2-scout-s4-node.md),
[S5, checkpoint](../reports/2026-10-29-m2-scout-s5-checkpoint.md),
[S6, conventions and prompts](../reports/2026-10-29-m2-scout-s6-conventions-prompts.md)),
the [M1 close](../reports/2026-10-29-m1-close.md), the
[A1 round 2 report](../reports/2026-10-28-a1-three-epochs-decay.md),
[design 0004](0004-m1-adapter-serving-on-enginev2.md), and the approver's
CLI sketch of 2026-10-29. Citations name a file and symbol at commit
`4323b62`, the commit this design was written against, and were re-read
there. Nothing here reads or copies Layr-Labs/d-inference (spec 0001,
section 4.7).

## Decisions in brief

| # | Question | Decision |
|---|---|---|
| 1 | Hub shape | Go 1.27 standard library. Packages `wire`, `jobs`, `store`, `routing`, `api`, `cli`, and `cmd/uli`. One mutex over all state. JSON files under `~/.uli/hub/`. One static key on every route |
| 2 | Protocol | The node is the hub's client for everything except inference. One heartbeat route, every 2 s, registers the node, reports load, progress and outcomes, and carries back an assignment or a cancel. Files move by plain `GET` and `PUT` with a sha256 header. The hub proxies chat to the node |
| 3 | Dataset | JSONL rows in the OpenAI chat fine-tuning shape: an optional system message, one user message, one assistant message. The node renders each row exactly as A1 rendered its training examples |
| 4 | Prompt when serving | An adapter remembers its training system message when every row shares one. The hub adds it to a chat request that names the adapter and carries no system message |
| 5 | Optimizer state on restore | Build each key's state with the public `AdamW.newState`, then overwrite its three arrays in place with the public `MLXArray._updateInternal`. Every update still runs mlx's own `applySingle`, so the trainer's arithmetic does not change |
| 6 | Checkpoint | One safetensors file: adapter arrays, both AdamW moments and the step per key, counters in its metadata. Taken every 25 updates at an update boundary, written on the training thread, uploaded to the hub, then deleted on the node |
| 7 | Resume | A starting node deletes everything under `~/.uli/node/jobs/`. The hub re-sends a node its `training` job, with the latest checkpoint, whenever that node reports no job. The node restores before the first micro-step |
| 8 | GPU ownership | Every MLX call M2 adds on the node (create, remove, checkpoint, restore, adapter save and import) runs on the training thread at an idle call, through one new `EngineScheduler.runOnIdle` |
| 9 | Routing | Spec 0001 section 4.5 exactly, over nodes heard from in the last 10 s. A job is never moved to another node |
| 10 | CLI | `uli hub`, `submit`, `watch`, `status`, `chat`, `cancel`, plus `eval`, which A8 needs to grade through `/v1/chat/completions` |
| 11 | Measurement | A smoke run of about 20 minutes, then one overnight run that measures A7 inside A8. A8 grades every fifth held-out row (100 rows): adapter accuracy at least base accuracy plus 15 points on the same rows |
| 12 | Data on the hub | The hub deletes a job's dataset and checkpoint when the job ends; it keeps the job record and the adapter |

## 1. Scope: each mechanism and what needs it

The approver has flagged over-engineering twice, and spec 0001 pre-mortem rank 8
is "the hub grows features nobody asked for". Each mechanism below names the
goal, test or CLI line that needs it. Nothing else is built.

| Mechanism | Needed by |
|---|---|
| Job API, five states, cancel | G9, A8, A10 |
| Dataset, checkpoint and adapter files on the hub | G11, G10, spec 4.5 Store row |
| Heartbeat with base, cached adapters, queue depth and job state | G11, A9, spec 4.5 Nodes row |
| Assignment and routing rules | G11, A9 |
| Chat proxy | A8 (queries go through the hub), G11 |
| System message added by the hub | A8 meets A1 through `/v1/chat/completions` with a plain client (section 4.4) |
| Adapter fetch on a cache miss | Spec 4.4 |
| Checkpoint, upload, resume | G10, A7 |
| `runOnIdle` | Spec 4.2: one loop owns the GPU; `AdapterBank.save` requires it (`node/Sources/ULINode/AdapterBank.swift`) |
| Job directory lifecycle and the start wipe | G12, A10 |
| Load fields in the heartbeat | CLI `watch` and `status` lines (section 6.2) |
| Loss history and checkpoint time on the job | CLI `watch` lines; A7's evidence that the update count continues |
| `uli eval` and recorded eval results | A8's grade; CLI `held-out` line |
| `demo/e2e.sh` | G13, A7, A8 |
| Go tripwire `scripts/test-hub.sh` | Spec 0001 section 7 tripwire |

Cut: a database, accounts, more than one key, TLS, a hub `GET /v1/models`,
job reassignment to another node, streaming watch, server-side grading,
hyperparameters beyond epochs, decay, learning rate, seed and checkpoint
cadence, and any web page. Section 13 says why for the closest calls.

## 2. The hub

### 2.1 Packages and files

`hub/` is a Go module, `uli/hub`, standard library only. Go 1.27.1 is
installed and no Go code exists yet (scout S6, section 1). `.gitignore`
already ignores `/hub/bin/` (`.gitignore:7-8`).

| Path | Contents |
|---|---|
| `hub/wire/` | JSON shapes shared with the node (section 3.3); Swift mirrors them |
| `hub/jobs/` | `Job`, states and transitions, dataset parsing and validation, totals, epoch, percent and ETA |
| `hub/store/` | Files under the hub directory: job records, datasets, checkpoints, adapters; temp file plus rename for every write |
| `hub/routing/` | The node record, liveness, `NextJob` (assignment) and `Route`; pure functions over values |
| `hub/api/` | HTTP handlers, the key check, the in-memory node registry, the chat proxy |
| `hub/cli/` | The `uli` subcommands and their rendering |
| `hub/cmd/uli/` | `main`, which calls `cli.Run` |
| `hub/testdata/wire/` | JSON fixtures both the Go and the Swift tests read (section 3.3) |

Spec 0001 section 4.1 lists `jobs`, `store`, `routing` and `api`. `wire` and
`cli` are added so the Swift side and the CLI tests have one home each.

The hub holds one `sync.Mutex` over the store and the registry. No handler
runs I/O to a node while holding it, except the chat proxy's routing decision,
which reads only memory.

### 2.2 Store layout

```
~/.uli/hub/                     mode 0700
  api-key                       mode 0600, 64 hex characters
  jobs/<job-id>/job.json        the job record (section 2.3)
  jobs/<job-id>/dataset.jsonl   mode 0600; deleted when the job ends
  jobs/<job-id>/checkpoint.safetensors   the latest only; deleted when the job ends
  adapters/<adapter-id>/adapter.safetensors
  adapters/<adapter-id>/adapter.json     the hub's record (section 2.4)
```

Every file is located by job id or adapter id and verified by its sha256,
which the job record or adapter record holds. That meets spec 4.5's "addressed
by job id and content hash" without deduplication. Every write goes to a
temporary name in the same directory and is renamed into place. `Open` loads
every `jobs/*/job.json` and ignores temporary files.

Job ids are `j-` plus 8 lowercase hex digits from `crypto/rand`. A job's name
is required, follows the adapter id rule `^[a-z0-9][a-z0-9._-]{0,63}$`
(`node/Sources/ULINode/AdapterStore.swift`), is unique among all jobs
the hub has ever held, and becomes the adapter id. Routes accept a job's id
or its name.

### 2.3 Job record and states

```mermaid
stateDiagram-v2
  [*] --> queued: POST /v1/jobs
  queued --> training: a node's heartbeat takes it
  queued --> cancelled: uli cancel
  training --> succeeded: adapter upload verified
  training --> failed: node reports failure
  training --> cancelled: uli cancel
  succeeded --> [*]
  failed --> [*]
  cancelled --> [*]
```

The five states are spec 0001 section 4.5's. Terminal states never change.
A refused transition returns `jobs.ErrTransition` and leaves the record
untouched. A `training` job whose node goes silent stays `training` and
resumes when that node returns (section 3.7).

| Field | Meaning |
|---|---|
| `id`, `name`, `base`, `state` | As above; `base` is the base id nodes report, for example `qwen3.5-9b` |
| `createdAt`, `startedAt`, `endedAt` | RFC 3339; `startedAt` is the first assignment |
| `config` | `epochs`, `decayEpochs`, `learningRate`, `seed`, `checkpointEvery` from the request; `rank` 8, `scale` 10, `accumulation` 4, `maxTokens` 256 fixed in v1 |
| `dataset` | `sha256`, `bytes`, `rows`, `labels` (distinct assistant contents), `system` (the shared system message, or empty) |
| `totals` | `microSteps` = rows times epochs; `updates` = microSteps divided by accumulation, rounded up |
| `node`, `instance` | The node holding the job and the node process it was last sent to |
| `progress` | `microSteps`, `updates` from the node; `epoch`, `percent`, `elapsedSeconds`, `etaSeconds` computed at read time |
| `losses` | Mean micro-step loss of each optimizer update, index = update minus 1 |
| `checkpoint` | `updates`, `microSteps`, `sha256`, `bytes`, `at`, `writeSeconds` of the latest |
| `resumes` | One entry per restart of the training node: `at`, `fromUpdates` |
| `adapter` | `id`, `model` (`<base>:<id>`), `sha256`, `bytes` once succeeded |
| `eval` | `adapter` and `base`: `correct`, `total`, `at`, as `uli eval` recorded them |
| `error` | The node's message when failed |
| `dataDeleted` | True once the node confirms the job directory is gone, or when a queued job is cancelled |

The defaults equal A1 round 2's run: `TrainingConfig(seed: 0, epochs: 3,
decayEpochs: 1)` with learning rate 1e-4, accumulation 4 and `maxTokens` 256
(`node/Sources/uli-bench/A1.swift`;
`node/Sources/ULINode/Contract.swift`), and rank 8, scale 10
(`AdapterConfig()`, `Contract.swift`). `checkpointEvery` defaults to 25.

ETA uses the rate of the current node process: when a job is sent, the hub
stores an anchor of time and updates. With at least 5 updates since the
anchor, ETA is the seconds per update since the anchor times the updates
left. With fewer, ETA is absent.

### 2.4 Customer routes

All routes need `Authorization: Bearer <key>`.

| Route | Body | Answer |
|---|---|---|
| `POST /v1/jobs?name=&base=&epochs=&decay_epochs=&learning_rate=&seed=&checkpoint_every=` | The dataset JSONL, at most 64 MiB | 201 and the job record. Absent parameters take the defaults; `name` and `base` are required |
| `GET /v1/jobs` | | All job records, newest first |
| `GET /v1/jobs/{ref}` | | One job record |
| `POST /v1/jobs/{ref}/cancel` | | 200 and the record |
| `POST /v1/jobs/{ref}/eval` | `{"model": "...", "correct": n, "total": n}` | 200; stored under `eval.adapter` when `model` names an adapter, else `eval.base` |
| `GET /v1/nodes` | | Every node the hub has heard from since it started, with `live` |
| `POST /v1/chat/completions` | OpenAI chat request, at most 1 MiB | The node's answer, streamed through unchanged, plus headers `Uli-Node` and `Uli-Adapter-Cached` |

The hub's adapter record (`adapters/<id>/adapter.json`) holds `id`, `base`,
`baseIdentity`, `sha256`, `bytes`, `rank`, `scale`, `system` and `job`.

### 2.5 Node registry and heartbeat

The registry lives in memory and holds the last heartbeat of each node id
with the time it arrived. A node is live while its last heartbeat is under 10 s
old. A hub restart empties the registry; each node's next heartbeat refills
it within 2 s, because a heartbeat is also the registration (section 3.2).

Spec 4.5 asks for "resident base, cached adapters, queue depth and job state".
The heartbeat carries those plus the load fields the CLI shows (section 3.3).

### 2.6 Assignment

When a heartbeat from node N arrives, the hub first applies N's job report
(section 3.4), then calls `routing.NextJob(N, jobs)`:

1. If N reports a job, nothing is sent. One job per node.
2. Else, if a job is `training` on N, that job is sent again, with its latest
   checkpoint. If it was last sent to a different instance of N, the hub
   moves the ETA anchor. The next report from the new instance appends a
   `resumes` entry with `fromUpdates` equal to its `losses.from` minus 1.
3. Else, the oldest `queued` job whose `base` equals N's base becomes
   `training` on N and is sent.
4. Else, nothing is sent.

The cancel list in the reply names the job N reports when the hub does not
hold that job as `training` on N: cancelled, ended, or unknown.

### 2.7 Routing and the chat proxy

For a chat request, the hub reads `model` as `<base>` or `<base>:<adapter>`,
the same naming the node uses (`node/Sources/uli-node/NodeEngine.swift`).

1. An adapter id failing the id rule is refused with 400.
2. A named adapter must be in the hub's store with the same base. If not, a
   job of that name that is `queued` or `training` gives 409
   `adapter_training`; otherwise 404 `adapter_not_found`.
3. `routing.Route` takes the live nodes whose base equals `<base>`. None gives
   503 `no_node_for_model`.
4. It orders them by: adapter in the node's `stored` list first, then lower
   `queueDepth`, then lower node id. It picks the first.
5. If the request names an adapter whose record has a non-empty `system`, and
   no message has role `system`, the hub inserts `{"role": "system",
   "content": <system>}` first.
6. The hub forwards the body to `<node url>/v1/chat/completions` with the
   standard library's reverse proxy, flushing each write, so SSE streams
   through. A connection failure gives 502 `node_unreachable`.

### 2.8 Errors

Errors use the OpenAI shape the node already returns, `{"error": {"message",
"type", "code"}}` (`NodeEngine.swift`). Errors from a node pass
through unchanged.

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_request` | Bad JSON, a missing or bad parameter |
| 400 | `invalid_dataset` | Any bad row; the message names the first bad line and the rule |
| 400 | `invalid_name` | A name fails the id rule |
| 400 | `checksum_mismatch` | An upload's bytes do not hash to its `Uli-Sha256` |
| 401 | `unauthorized` | Missing or wrong key |
| 404 | `job_not_found`, `adapter_not_found` | |
| 409 | `name_taken` | |
| 409 | `job_finished` | Cancel, upload or report for a job that is not `training` (cancel of a queued job is allowed) |
| 409 | `stale_checkpoint` | A checkpoint whose `updates` is not above the stored one |
| 409 | `adapter_training` | Chat names an adapter whose job has not succeeded |
| 413 | `too_large` | Body above the route's cap: dataset 64 MiB, chat 1 MiB, checkpoint 1 GiB, adapter 512 MiB |
| 502 | `node_unreachable` | The proxy could not reach the node |
| 503 | `no_node_for_model` | No live node holds the base |

### 2.9 The key

`uli hub` reads `ULI_API_KEY`. If unset, it uses `~/.uli/hub/api-key`,
creating it with 32 random bytes in hex and mode 0600 on first start. The CLI
and the node read `ULI_API_KEY`, else that file. The hub listens on
`127.0.0.1:8080` unless `--addr` says otherwise.

## 3. Node and hub protocol

### 3.1 Roles

The hub is the only HTTP server for jobs, files and registration. The node is
its client: it heartbeats, downloads and uploads. The node stays the HTTP
server for inference, which the hub calls through the proxy. The CLI is a
client of the hub only. The node never accepts a job pushed to it, so no new
route opens on the node.

`uli-node serve` gains `--hub URL`, `--node-id ID` (default: the host name,
lowercased, other characters replaced by `-`), `--advertise URL` (default
`http://<host>:<port>`) and `--jobs DIR` (default `~/.uli/node/jobs`). Without
`--hub`, the node behaves exactly as in M1. The node's default port is 8080
(`node/Sources/uli-node/NodeOptions.swift`), the hub's too, so a node on
the hub's Mac runs with `--port 8081`.

### 3.2 Routes the node calls

| Route | Purpose |
|---|---|
| `POST /v1/nodes/{node}/heartbeat` | Registration, load, progress, outcome; the reply carries `assign` and `cancel` |
| `GET /v1/jobs/{id}/dataset` | The dataset bytes |
| `GET /v1/jobs/{id}/checkpoint` | The latest checkpoint bytes |
| `PUT /v1/jobs/{id}/checkpoint` | A new checkpoint; headers `Uli-Updates`, `Uli-Micro-Steps`, `Uli-Sha256`, `Uli-Write-Seconds` |
| `PUT /v1/jobs/{id}/adapter` | The trained adapter; header `Uli-Sha256`. The hub stores it and the job becomes `succeeded` |
| `GET /v1/adapters/{id}` | Adapter bytes for a cache miss; headers `Uli-Sha256`, `Uli-Rank`, `Uli-Scale`, `Uli-Base` |

The receiver of every file checks its sha256: the hub on `PUT`, the node on
`GET`. The hub does not re-hash files it serves.

### 3.3 Wire shapes

Field names are fixed by these examples. Track C4 copies them into
`hub/testdata/wire/heartbeat.json`, `heartbeat-reply.json` and `job.json`.
Go tests round-trip them through `hub/wire`; Swift tests decode and encode
them through the `Hub*` types. A renamed field fails both suites.

```json
{
  "node": "macbook-pro",
  "instance": "6c1f3d0e-6a2b-4e8f-9a4d-2b7d1c0e9f31",
  "url": "http://127.0.0.1:8081",
  "base": "qwen3.5-9b",
  "baseIdentity": {"artifact": "Qwen3.5-9B-MLX-4bit-mtp", "revision": "556dcba57d", "weightHash": "<sha256>"},
  "adapters": {"stored": ["banking77"], "resident": [], "maxResident": 5},
  "queueDepth": 0,
  "load": {"requestsPerMinute": 12.0, "trainingShare": 0.42, "longestPieceSeconds": 0.15},
  "job": {
    "id": "j-7f3a0c11",
    "phase": "training",
    "microSteps": 2460,
    "updates": 615,
    "losses": {"from": 601, "values": [0.43, 0.41]},
    "outcome": "",
    "error": "",
    "dataDeleted": false
  }
}
```

```json
{
  "assign": {
    "id": "j-7f3a0c11",
    "name": "banking77",
    "base": "qwen3.5-9b",
    "config": {"epochs": 3, "decayEpochs": 1, "learningRate": 0.0001, "seed": 0,
               "rank": 8, "scale": 10, "accumulation": 4, "maxTokens": 256, "checkpointEvery": 25},
    "dataset": {"sha256": "<sha256>", "bytes": 655360, "rows": 2000},
    "checkpoint": {"sha256": "<sha256>", "bytes": 196608000, "updates": 600, "microSteps": 2400}
  },
  "cancel": []
}
```

`job` is `null` when the node holds no job, `assign` is `null` when nothing is
sent, and `checkpoint` is `null` for a fresh start. `phase` is one of
`preparing`, `training`, `finishing`, `ended`; `outcome` is empty until
`ended`, then `succeeded`, `failed` or `cancelled`. `losses` lists every
update this node process completed for the job, starting at update `from`.
The hub writes them at their indices and truncates the history after the
last one, so a report is idempotent and a resume drops the updates the
checkpoint did not keep.

The load fields cover the last 60 s. `requestsPerMinute` counts chat
requests the node finished. `trainingShare` is the summed `computeNanos` of
micro-steps that ended in the window over 60 s. `longestPieceSeconds` is
the largest `longestPieceNanos` among them (`Contract.swift`). Both
come from `EngineScheduler.microStepReports`
(`node/Sources/ULINode/EngineScheduler.swift`). `queueDepth` is the
scheduler's outstanding plus waiting requests.

### 3.4 The job on the node

```mermaid
sequenceDiagram
  participant H as hub
  participant R as JobRunner
  participant S as EngineScheduler
  R->>H: heartbeat, job null
  H-->>R: assign j (dataset, checkpoint or null)
  R->>H: GET dataset, GET checkpoint
  R->>S: runOnIdle: create adapter, build Trainer, restore
  R->>S: attach(trainer)
  loop every 2 s
    R->>H: heartbeat with progress and losses
    R->>S: runOnIdle at an update boundary: write checkpoint
    R->>H: PUT checkpoint, then delete it locally
  end
  R->>S: detachJobAndWait, runOnIdle: store.save, bank.remove
  R->>R: delete jobs/j
  R->>H: PUT adapter (job succeeded)
  R->>H: heartbeat, outcome succeeded, dataDeleted true
```

`JobRunner.tick()` is one round, run every 2 s. Tests call it directly.

1. Build the heartbeat from the runner's state and send it. On a transport
   error, keep all state and return. Training continues.
2. If the heartbeat carried an `ended` job and the hub answered 200, the
   outcome is recorded: drop the job and become idle.
3. If `cancel` names the current job: `detachJobAndWait()`, then
   `runOnIdle { bank.remove(id) }`, delete the job directory, set phase
   `ended`, outcome `cancelled`, `dataDeleted` true.
4. If idle and `assign` is set: prepare (below). A failure in any step sets
   outcome `failed` with its message, removes the bank entry, and deletes the
   directory.
5. If training: if `scheduler.jobEnd(of: trainer)` is `.failed`, fail as in
   step 4. If it is `.finished`, finish (below). Else, if `updates` is at least
   the last checkpoint plus `checkpointEvery`, take a checkpoint (section 5.5).

Prepare:

1. Create `jobs/<id>/` and set mode 0700 explicitly, so the umask cannot widen it.
2. Download the dataset to `jobs/<id>/dataset.jsonl` with mode 0600. Check
   bytes and sha256 against the assignment.
3. Parse the rows and build the training examples (section 4.3).
4. If the assignment has a checkpoint, download it to
   `jobs/<id>/checkpoint.safetensors` and check its sha256.
5. In one `runOnIdle`: remove any bank entry of that id, `bank.create(id,
   config: AdapterConfig(rank:scale:), seed: config.seed)` as A1 did
   (`A1.swift`), build the `Trainer`, and restore the checkpoint if any.
6. Delete the local checkpoint file. `attach(trainer)`. Phase `training`.

Finish:

1. `detachJobAndWait()`, so no piece can run on the trainer.
2. In one `runOnIdle`: `store.save(id, config:)`, which imports the bank's
   arrays as a `local` adapter (`AdapterStore.swift`), then
   `bank.remove(id)`. The store reloads the file on its first `acquire`.
3. Delete `jobs/<id>/`.
4. `PUT` the adapter file from the store. Retry on each tick until the hub
   answers 200; a 409 ends the retries and leaves the adapter in the store.
5. Phase `ended`, outcome `succeeded`, `dataDeleted` true.

The directory is deleted before the upload, so a failing upload never keeps
training data. Only the adapter, checkpoints and the loss history leave the
node (spec 0001, section 4.6, item 3). A checkpoint holds arrays and
counters, not rows.

### 3.5 `runOnIdle`

`AdapterBank.save` and `load` evaluate MLX arrays and may run only while no
scheduler loop runs a unit for the model (`AdapterBank.swift`). The
M1 driver runs training pieces and adapter loads on its own training thread
from the engine's idle call (`EngineScheduler.swift`, `:846`,
`:899-903`). M2 adds one queue to that path: `runOnIdle(body)` appends a
closure. The idle call runs at most one queued closure, after `loadOne` and
before a training piece, under the same conditions as a piece except the
memory gate: started, not stopping, no request outstanding. The closure runs
on the training thread, and the call returns its value or rethrows its error.
A closure therefore never overlaps a forward or a piece.

### 3.6 Adapter fetch on a cache miss

`NodeEngine.resolve` refuses an adapter the store does not hold
(`NodeEngine.swift`). With `--hub` set, it first fetches instead:

1. `GET /v1/adapters/{id}` into a temporary file inside the adapters
   directory. A 404 gives the existing 404 `adapter_not_found`.
2. Check the sha256 from `Uli-Sha256`.
3. `runOnIdle { store.importFile(file, id:, config: AdapterConfig(rank:, scale:), origin: .hub) }`.
   `importFile` validates the base identity, keys, shapes and values
   (`AdapterStore.swift`, `:280-339`).
4. Delete the temporary file, then admit the request.

A sha256 mismatch or a refused import gives 502 `adapter_fetch_failed` and
stores nothing. Fetches run one at a time under one lock.

### 3.7 Restarts

| Event | What happens |
|---|---|
| Node killed or restarted | The new process gets a new `instance`. Before its first heartbeat it deletes every entry under `~/.uli/node/jobs/`. It reports no job, so the hub re-sends its `training` job with the latest checkpoint (2.6, rule 2). The node restores and continues. Updates after the checkpoint run again, with the same results (section 5) |
| Node gone for good | The job stays `training` on it. Moving jobs between nodes is spec 0001 later goal L6 |
| Hub restarted | Jobs reload from disk. The registry refills from the next heartbeats. A running job continues; its next report updates the record. A transfer cut by the restart fails and the node retries it on the next tick or cadence |
| Hub unreachable | The node keeps training and keeps its pending outcome, and retries every 2 s |

## 4. The job and dataset format

### 4.1 Rows

Each line of the dataset is one JSON object in the OpenAI chat fine-tuning shape:

```json
{"messages": [{"role": "system", "content": "You are an intent classifier ..."},
              {"role": "user", "content": "my card still hasn't arrived"},
              {"role": "assistant", "content": "card_arrival"}]}
```

v1 accepts exactly: an optional first message with role `system`, then one
`user`, then one `assistant`. Every `content` is a string, and user and
assistant contents are non-empty. A blank last line is allowed. Anything else
is a bad row, reported with its 1-based line number. The CLI refuses a file
with any bad row before uploading; the hub validates again and answers 400.

`labels` in the job record is the number of distinct assistant contents.
`system` is the system content when every row has the same one, else empty.

### 4.2 Why this shape

The trainer takes prompt and completion strings (`Contract.swift`),
and A1 built them from a system instruction and a user query through the chat
template ([scout S6](../reports/2026-10-29-m2-scout-s6-conventions-prompts.md),
section 3). A job could carry a job-level instruction plus input and output
rows instead. Chat rows win because the file stands alone, matching the
sketched command `uli submit banking77.jsonl --base qwen3.5-9b --name
banking77`, which has no instruction flag. They are also the format OpenAI
customers already have. The cost is the instruction repeated on every row.

### 4.3 Rows into `TrainingExample`, as A1 did

A1 rendered its training prompt as `tokenizer.decode(tokenIds:
applyChatTemplate(messages: [system, user], tools: nil, additionalContext:
["enable_thinking": false]), skipSpecialTokens: false)`, and its completion as
the label plus `<|im_end|>` (`node/Sources/uli-bench/Support.swift`).
`ChatTraining.example` does exactly that with the row's own messages: the
system message if present, then the user message; the completion is the
assistant content plus `ChatTraining.endOfTurn`, `"<|im_end|>"`. The rows keep
their file order, so the trainer's shuffle by seed and epoch picks the same
examples in the same order as A1 (`Trainer.swift`, `:441-452`) when
the file holds A1's 2,000 rows in `train.jsonl` order.

The end-of-turn string is the Qwen3.5 template's. v1 has one base (spec 0001,
D4); a second base needs its own string.

### 4.4 Chat requests reproduce the training prompt

The node renders `/v1/chat/completions` messages with the same template call
and context as A1's grader (`NodeEngine.swift` against
`Support.swift`). A request carrying the training system message and
the user query therefore gets A1's adapter prompt tokens [INFERENCE: same
call on the same tokenizer, not yet compared token for token]. Section 2.7
step 5 makes a plain request (user message only) carry that system message.
Generation stops at `<|im_end|>` on the node as in A1
(`NodeEngine.swift`; `Support.swift`).

Two differences from A1's grader remain, and `uli eval` closes both. The HTTP
path returns text, so `eval` applies A1's rule: first line, trimmed, exact
case-sensitive match (`Support.swift`). `max_tokens` defaults to 256
on the node (`NodeEngine.swift`), so `eval` sends 32. A1 allowed the
longest label plus 4 tokens (`Support.swift`). A longer window can only
change answers that are wrong under both rules [INFERENCE].

### 4.5 Banking77 in this format

`demo/banking77/to_chat.py` reads `train.jsonl`, `heldout.jsonl` and
`labels.json` from `~/.uli/data/banking77/` (`demo/banking77/prepare.py`)
and writes, beside them:

| File | Contents |
|---|---|
| `train.chat.jsonl` | 2,000 rows in `train.jsonl` order: system = A1's instruction (`Support.swift`), user = `text`, assistant = `label` |
| `heldout.chat.jsonl` | The 500 held-out rows, same shape, same order |
| `base-system.txt` | A1's base system message: the instruction, a blank line, `Intents:`, then `- <label>` per label in `labels.json` order (`Support.swift`) |

Its test reads the instruction literal out of `Support.swift`, so the two
cannot drift apart silently.

`heldout.jsonl` is sorted by label id (`prepare.py`), so its first 100
rows cover about 16 of 77 labels [INFERENCE: 500 rows over 77 labels is about
6.5 per label]. A8 therefore grades every fifth row: indices 0, 5, through
495, 100 rows over all labels.

## 5. Checkpoint and resume

### 5.1 What a checkpoint must hold

From [scout S5](../reports/2026-10-29-m2-scout-s5-checkpoint.md), re-read at `4323b62`:

| State | Source | In the checkpoint |
|---|---|---|
| Micro-steps and updates done | `stepsDone`, `updatesDone` (`Trainer.swift`) | Metadata |
| Accumulated gradients | `accumulated`, `pending` (`Trainer.swift`); both reset at each update (`:402-403`) | Nothing: checkpoints are taken only with `pending` 0 |
| AdamW moments and step | `optimizerState: [String: AdamState]` (`Trainer.swift`); `AdamState` holds `values` and `step` with internal initialisers (`vendor/mlx-swift/Source/MLXOptimizers/Optimizers.swift`) | Three arrays per key, in `innerState()` order: m, v, step |
| Data order, epoch, learning rate | Pure functions of `stepsDone`, seed, example count and config (`Trainer.swift`, `:218-225`) | Example count and config, for checking |
| Adapter arrays | The bank (`Trainer.swift`, `:401`) | Every array |
| A suspended micro-step | `current` (`Trainer.swift`) | Nothing: restore starts a fresh micro-step, which is the same example, as `discardSuspended` already guarantees (`Trainer.swift`) |

Training uses no randomness after `bank.create` (scout S5, note 3).

### 5.2 Restoring AdamW state: options

`Trainer` keeps its own `[String: AdamState]` and calls `applySingle`
(`Trainer.swift`). Saving is easy: `innerState()` is public and
returns `[values.0, values.1, step]` (`Optimizers.swift`). Restoring
needs an `AdamState` holding given arrays, and its initialisers are internal.

| Option | How | Cost and risk |
|---|---|---|
| A. In-place update | `optimizer.newState(parameter:)` is public and returns fresh arrays: zeros like the parameter twice, and `MLXArray(0)` (`Optimizers.swift`, `:440-442`). `innerState()` returns those same array objects, and the public `MLXArray._updateInternal(_:)` replaces an array's contents (`vendor/mlx-swift/Source/MLX/MLXArray.swift`). Restore sets each of the three from the checkpoint | About 10 lines in `Trainer.swift`. Every update still runs mlx's `AdamW.applySingle`. The method's own comment calls it an implementation detail, so a future `mlx-swift` pin may break it; the pin is fixed at `eedca444` (`node/Package.swift`), and NC1 and NC3 fail if it breaks |
| B. uli's own AdamW | Write the update with the operations of `Adam.applySingle` and `AdamW.applySingle` (`Optimizers.swift`, `:502-508`) and keep state in a uli struct, with a test that it is bit-identical to `applySingle` | About 40 lines plus a test that must hold forever. The trainer's arithmetic moves into uli code, which design 0004 section 11.6 makes expensive: if it differs in any bit, the graded A1 adapter no longer stands in for a retrain |
| C. Patch `mlx-swift` | Make `AdamState`'s initialisers public | `mlx-swift` is a remote package (`node/Package.swift`) and `scripts/bootstrap.sh` patches only `mlx-swift-lm` (`scripts/bootstrap.sh`). The node would need a local `mlx-swift` checkout, a new patch directory, and `mlx-swift-lm`'s own dependency on `mlx-swift` pointed at it [INFERENCE: SwiftPM refuses two sources for one package identity]. Every target rebuilds against the change |
| D. Reinterpret memory | `unsafeBitCast` of a tuple to `AdamState` | Relies on an unspecified struct layout. Rejected |

### 5.3 Decision

Option A. It changes no arithmetic: the trainer computes every update through
the same `applySingle` call as the run that produced the graded A1 adapter.
It needs no build change. Its one risk, an internal method changing under a
pin bump, is caught by NC1 and NC3 on the first test run after the bump. If
A fails, B is the fallback, and B must then pass a bit-identical test against
`applySingle` before it merges.

`MLXArray(0)` makes an int32 array (`vendor/mlx-swift/Source/MLX/MLXArray+Init.swift`),
so the saved step keeps that dtype, and the restored step does too.

### 5.4 Format

One safetensors file written by `MLX.save(arrays:metadata:url:)`
(`vendor/mlx-swift/Source/MLX/IO.swift`) and read by
`loadArraysAndMetadata(url:)` (`IO.swift`).

| Key | Array |
|---|---|
| `adapter/<key>` | The adapter array, float32, as the bank holds it |
| `m/<key>`, `v/<key>` | AdamW first and second moments, float32 |
| `step/<key>` | AdamW step, int32 scalar |

| Metadata | Value |
|---|---|
| `format`, `version` | `"uli-checkpoint"`, `"1"` |
| `microSteps`, `updates` | Counters at the boundary |
| `examples` | The example count the trainer was built with |
| `config` | The `TrainingConfig` as JSON |
| `job` | The job id |

For v1's rank-8 adapter the file is about 197 MB [INFERENCE: three arrays per
adapter array, against the 196.6 MB of adapter plus AdamW state in design
0004 section 5.2].

### 5.5 When

A checkpoint is taken only at an update boundary: `pending` is 0, so no
partial gradient sum exists. `pending` stays 0 from an update until the next
micro-step's own update piece, about one micro-step in four. The runner
checks the cadence each tick. When due, it queues `runOnIdle { trainer
.isAtUpdateBoundary ? trainer.checkpoint().write(to:) : nil }`. On `nil` it
tries again next tick. The write runs on the training thread at an idle call,
so no request waits behind it unless it arrives during the write. The runner
records the write's duration and sends it with the upload.

Every 25 updates is about 7 minutes of an idle Mac [INFERENCE: 25,673 s over
1,500 updates is 17.1 s per update in A1 round 2's report]. A crash costs at
most about 25 updates of work. The smoke run measures the write time against
the 0.25 s longest-piece bound of A2 (section 7.1).

### 5.6 Restore

`Trainer.restore(_:)` runs before the first micro-step, inside the prepare
step's `runOnIdle`. It checks, in order: format and version; example count;
config equal to the trainer's; the key set and shapes equal to the bank's
arrays for the adapter. Each failure throws `ULIError.checkpoint` naming the
check, and the trainer is left unchanged. Then it replaces the bank's arrays,
builds each key's state through `newState` and `_updateInternal`, sets the
counters, and evaluates every array. `pending`, `accumulated`, `order` and
`current` stay at their initial values.

### 5.7 Trainer arithmetic and the graded A1 adapter

Design 0004 section 11.6 says a change to `Trainer` invalidates the graded A1
adapter as a stand-in for a retrain. M2 adds code to `Trainer` (a boundary
getter, `checkpoint`, `restore`) and no arithmetic: the micro-step, the
accumulation and the update call are untouched. The checks:

1. NC3: resumed and uninterrupted training are bit-identical.
2. The smoke run's Banking77 job reproduces the first two update losses of
   A1 round 2's events (section 7.1).
3. The overnight run compares its adapter with A1 round 2's saved adapter,
   array by array, and records the result. This is evidence, not a pass rule.

## 6. The `uli` CLI

### 6.1 Subcommands

| Command | Does |
|---|---|
| `uli hub [--addr A] [--dir D]` | Runs the hub |
| `uli submit FILE --base B --name N [--epochs 3] [--decay-epochs 1] [--learning-rate 1e-4] [--seed 0] [--checkpoint-every 25]` | Validates locally, uploads, polls up to 10 s for assignment |
| `uli watch REF` | Redraws every 2 s on a terminal, prints one block per change otherwise. Exits 0 on `succeeded`, 1 on `failed` or `cancelled`. Ctrl-C leaves the job running |
| `uli status` | Jobs and nodes tables |
| `uli chat MODEL` | Reads lines; `/base TEXT` sends TEXT to the base. Greedy, non-streaming |
| `uli cancel REF` | Cancels |
| `uli eval MODEL FILE [--every 5] [--system-file F] [--record REF]` | Sends every n-th row's user message (plus the system file's text as the system message, if given), greedy, `max_tokens` 32; grades by A1's rule; prints and optionally records accuracy |

Every command takes `--hub URL`, default `ULI_HUB` or `http://127.0.0.1:8080`.
Exit codes: 0 success, 1 a failed request or a job that did not succeed, 2 usage.

### 6.2 The sketch's lines: where each comes from

The approver's sketch of 2026-10-29 sets the target. Every line is cheap
except one half-line.

| Sketch line | Source | Verdict |
|---|---|---|
| `dataset 2,000 examples · 77 labels · 0 bad rows · 412 KB` | Local parse (4.1) | Kept |
| `uploaded sha256 9c1e…a04f` | Local hash, equal to the hub's | Kept |
| `assigned node … · qwen3.5-9b resident · idle` | Job `node` plus `GET /v1/nodes` | Kept; after 10 s without a node it prints that the job is queued for a node holding the base |
| `job banking77 (j-7f3a) queued → training` | Job record | Kept |
| Watch header: name, base, rank, epochs, state | Job record | Kept |
| `progress … 41% update 615 / 1,500` | `progress.updates`, `totals.updates` | Kept |
| `epoch 2 of 3` | microSteps over rows, plus 1, capped | Kept |
| `loss 2.78 ▇▆▅▄… 0.42` | `losses`: first, 12 bucket means, last | Kept |
| `elapsed … eta ~4h 10m` | `startedAt`; ETA from section 2.3 | Kept |
| `checkpoint update 600 · 3 min ago` | `checkpoint.updates`, `checkpoint.at` | Kept |
| `node … · serving 0.2 req/s alongside training` | Heartbeat `requestsPerMinute` over 60 | Kept |
| `gaps 42% idle → training` | Heartbeat `trainingShare` | Kept |
| `requests waited ≤ 0.15 s extra` | Heartbeat `longestPieceSeconds` | Changed to `longest piece 0.15 s`. The longest piece bounds the extra wait (design 0004, invariant M-5). Measuring each request's own extra wait needs A2's paired arms with and without training, which is out of proportion for a status line |
| `ctrl-c leaves the job running …` | Static | Kept |
| `✓ banking77 succeeded in 7h 08m` | `startedAt`, `endedAt` | Kept |
| `adapter qwen3.5-9b:banking77 · 64 MB · stored on hub` | `adapter` | Kept |
| `held-out 91.2% exact match (base with every label: 73.6%)` | `eval`, recorded by `uli eval --record` | Shown once recorded. The hub has no grader; grading stays in the CLI, which A8 needs anyway |
| `data training files deleted from the node` | `dataDeleted` | Kept |
| `try it`, `api` lines | Name and hub URL | Kept |
| `connected · node … · adapter cached` | Response headers `Uli-Node`, `Uli-Adapter-Cached` | Kept, printed with the first answer: the hub picks a node per request, so nothing is known before one |
| Chat answer with latency | Round trip time | Kept |
| `/base …` | Request to `<base>` | Kept |
| Status jobs table, including `eta ~5h` and `data deleted` | Job records | Kept |
| Status nodes table, `2 of 5` cached, load | Heartbeat `resident` over `maxResident`, load | Kept |

## 7. `demo/e2e.sh` and measurement

`demo/e2e.sh` is the one command of G13. It builds nothing; it expects the
hub binary and the node built as `docs/developer/run-node.md` describes, and
fails if either is missing. No builds or test runs happen on the Mac during a
run, as in every earlier measurement.

### 7.1 Smoke run, `demo/e2e.sh --smoke`, about 20 minutes

Hub in a temporary directory, node with the real base, `--port 8081`,
`--base-id qwen3.5-9b`, and a temporary adapters directory.

| Step | Job | Pass |
|---|---|---|
| S1 | `smoke-tiny`: the first 16 rows of `train.chat.jsonl`, 1 epoch, `checkpoint-every 1` | `succeeded`; 4 checkpoints recorded; every `writeSeconds` at most 0.25; one chat request to `qwen3.5-9b:smoke-tiny` answers 200; `dataDeleted` |
| S2 | `smoke-b77`: all of `train.chat.jsonl` at the defaults; cancelled once `updates` reaches 2 | `cancelled`, `dataDeleted`; `losses[0]` and `losses[1]` within 1e-5 of the means of micro-steps 1 to 4 and 5 to 8 in A1 round 2's `events.jsonl.gz` (`micro_step_end` `loss`) |
| S3 | `smoke-fail`: 8 rows, submitted while S2 trains; its hub dataset file gets one byte appended before S2 is cancelled | `failed` with an error naming sha256; `dataDeleted` |
| S4 | `smoke-resume`: 32 rows, 1 epoch, `checkpoint-every 2`; the node gets `kill -9` once a checkpoint at 2 or more exists and `updates` is at least 3, then restarts | `succeeded`; one `resumes` entry whose `fromUpdates` equals the checkpoint's `updates`; 8 losses |
| All | | `~/.uli/node/jobs/` empty after each job |

S2 checks that the job path feeds the trainer A1's examples in A1's order and
that the first update computes A1's numbers [INFERENCE: holds if the trainer
pieces are unchanged since round 2's commit `2ac7bfcb`; design 0004 section
11.6 asserts this]. If S2 fails and NC3 passes, the overnight run does not
start: the job path differs from A1, and section 5.7's argument does not hold.

### 7.2 The overnight A7 and A8 run, `demo/e2e.sh`

1. Start the hub and the node as in 7.1, with the default directories.
2. `uli submit ~/.uli/data/banking77/train.chat.jsonl --base qwen3.5-9b
   --name banking77-<UTC date and time>`, defaults equal to A1 round 2.
3. Poll the job. Once `checkpoint.updates` is at least 100 and `updates` at
   least 110, save the job record, `kill -9` the node, wait 10 s, save the job
   record again (still `training`), and restart the node.
4. `uli watch` until the job ends.
5. `uli eval qwen3.5-9b:<name> heldout.chat.jsonl --every 5 --record <name>`,
   then `uli eval qwen3.5-9b heldout.chat.jsonl --every 5 --system-file
   base-system.txt --record <name>`.
6. Check A10 on the real node: `~/.uli/node/jobs/` is empty, and 20 training
   queries, each 30 characters or longer, appear in no file under `~/.uli/node/`
   (`grep -rF`).
7. Compare the adapter with `runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors`,
   array by array, and record equal or the largest absolute difference.

Expected wall time: about 7.2 h of training, plus two model loads, about 10
updates run twice, and 200 eval queries [INFERENCE: A1 round 2 trained in
25,673 s on an idle Mac]. The run serves no other load, as A1 did.

| Test | Pass |
|---|---|
| A7 | The saved record before the kill shows `training` with a checkpoint; after the restart, exactly one `resumes` entry, with `fromUpdates` equal to that checkpoint's `updates`; the job reaches `succeeded` with `updates` equal to `totals.updates` (1,500) and 1,500 losses; A8's accuracy rule holds |
| A8 | The job reaches `succeeded`. On the 100 rows, adapter accuracy through `/v1/chat/completions` is at least base accuracy on the same rows, with the label list, plus 15 points |
| A10 (live part) | Step 6 holds; every job of the smoke run and this run ended with `dataDeleted` |

### 7.3 Evidence

The script writes a bundle under `docs/reports/evidence/<date>-a7-a8-e2e/`:
`manifest.json` with each file's sha256, `metadata.json` (commit, clean tree,
machine, the A1 adapter comparison), the job records saved in step 3, the
final job record, the node list, both eval results with every answer, and the
hub and node logs. The logs hold no dataset content: neither side logs rows.
A report in `docs/reports/` cites the bundle and the commit.

### 7.4 Amendment text for spec 0001

For the orchestrator to apply after approval (TASKS 13c). In section 7, the
A7 and A8 rows become:

| ID | Milestone | Statement | Measurement | Pass |
|---|---|---|---|---|
| A7 | M2 | A job survives a node restart | Inside A8's run: `demo/e2e.sh` kills the node with SIGKILL once the hub holds a checkpoint at update 100 or later and the job has reached update 110, then restarts it. Separately, test NC3 trains the tiny model uninterrupted and with a save, a fresh trainer and a restore halfway | The job resumes from the last checkpoint: the restarted node's first report starts at that checkpoint's update count. The update count continues to the job's total with no gap. The job succeeds, and A8's accuracy rule holds. NC3: losses and final arrays bit-identical |
| A8 | M2 | End to end through the hub | `demo/e2e.sh`: start hub and node, submit the Banking77 job with the CLI at A1's configuration, wait, then run every fifth held-out row (100 rows) through `/v1/chat/completions` with the adapter (query only) and with the base (the label list as the system message). Greedy, A1's grading rule | Job reaches `succeeded`. Adapter accuracy at least base accuracy on the same 100 rows plus 15 points |

And under the table: "A7 is measured inside the A8 run (approver decision
2026-10-29). Before that run, `demo/e2e.sh --smoke` must pass (design 0005,
section 7.1)."

## 8. Seam contract

Declarations only. Track C4 writes them as compiling stubs: Swift bodies
throw `ULIError.unimplemented`, Go bodies return an error saying
`unimplemented` or panic where no error is returned. Implementers replace
bodies, never signatures.

```go
// hub/wire/wire.go: the JSON of section 3.3. Every field has a json tag equal to its camelCase name there.
type BaseIdentity struct{ Artifact, Revision, WeightHash string }   // json: artifact, revision, weightHash
type Adapters struct{ Stored, Resident []string; MaxResident int }
type Load struct{ RequestsPerMinute, TrainingShare, LongestPieceSeconds float64 }
type Losses struct{ From int; Values []float64 }
type NodeJob struct {
	ID, Phase, Outcome, Error string
	MicroSteps, Updates       int
	Losses                    Losses
	DataDeleted               bool
}
type Heartbeat struct {
	Node, Instance, URL, Base string
	BaseIdentity              BaseIdentity
	Adapters                  Adapters
	QueueDepth                int
	Load                      Load
	Job                       *NodeJob
}
type JobConfig struct {
	Epochs, DecayEpochs   int
	LearningRate          float64
	Seed                  uint64
	Rank                  int
	Scale                 float64
	Accumulation, MaxTokens, CheckpointEvery int
}
type DatasetRef struct{ SHA256 string; Bytes int64; Rows int }
type CheckpointRef struct{ SHA256 string; Bytes int64; Updates, MicroSteps int }
type Assignment struct {
	ID, Name, Base string
	Config         JobConfig
	Dataset        DatasetRef
	Checkpoint     *CheckpointRef
}
type HeartbeatReply struct{ Assign *Assignment; Cancel []string }

// hub/jobs/jobs.go
type State string // "queued", "training", "succeeded", "failed", "cancelled"
var ErrTransition error
type Dataset struct{ SHA256 string; Bytes int64; Rows, Labels int; System string }
type BadRow struct{ Line int; Reason string }
type Job struct{ /* the fields of section 2.3 */ }
func DefaultConfig() wire.JobConfig                 // 3, 1, 1e-4, 0, 8, 10, 4, 256, 25
func ValidateName(name string) error
func ValidateConfig(c wire.JobConfig) error         // epochs >= 1, 0 <= decay <= epochs, rate > 0, checkpointEvery >= 1
func ParseDataset(data []byte) (Dataset, []BadRow)
func Totals(rows int, c wire.JobConfig) (microSteps, updates int)
func (j *Job) To(s State, now time.Time) error
func (j *Job) Epoch() int
func (j *Job) Percent() float64
func (j *Job) ETA(now time.Time) (time.Duration, bool)

// hub/store/store.go
var ErrChecksum, ErrTooLarge error
type AdapterRecord struct {
	ID, Base, SHA256, System, Job string
	BaseIdentity                  wire.BaseIdentity
	Bytes                         int64
	Rank                          int
	Scale                         float64
}
type Store struct{ /* unexported */ }
func Open(dir string) (*Store, error)
func (s *Store) Jobs() []*jobs.Job                   // creation order
func (s *Store) SaveJob(j *jobs.Job) error
func (s *Store) WriteDataset(id string, data []byte) error
func (s *Store) DatasetPath(id string) string
func (s *Store) WriteCheckpoint(id string, r io.Reader, sha256 string, limit int64) (int64, error)
func (s *Store) CheckpointPath(id string) string
func (s *Store) WriteAdapter(rec AdapterRecord, r io.Reader, limit int64) error
func (s *Store) Adapter(id string) (AdapterRecord, string, bool) // record, file path, found
func (s *Store) DeleteJobFiles(id string) error      // dataset and checkpoint; keeps job.json

// hub/routing/routing.go
const StaleAfter = 10 * time.Second
var ErrNoNode error
type Node struct {
	Beat   wire.Heartbeat
	SeenAt time.Time
}
func Live(n Node, now time.Time) bool
func NextJob(n Node, all []*jobs.Job) *jobs.Job      // section 2.6
func Route(nodes []Node, base, adapter string, now time.Time) (Node, bool, error) // node, cached

// hub/api/api.go
type Server struct{ /* unexported */ }
func New(st *store.Store, key string, now func() time.Time, client *http.Client) *Server
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request)

// hub/cli/cli.go
type Env struct {
	Args           []string
	Stdin          io.Reader
	Stdout, Stderr io.Writer
	Getenv         func(string) string
	Now            func() time.Time
	HTTP           *http.Client
	TTY            bool
}
func Run(env Env) int
func RenderWatch(j jobs.Job, n *routing.Node, now time.Time) string
func RenderStatus(js []jobs.Job, ns []routing.Node, now time.Time) string
func Grade(content, expected string) bool
```

```swift
// Contract.swift: new cases; existing ones unchanged
public enum ULIError {
    case checkpoint(String)   // names the failed check
    case dataset(String)      // "line N: <rule>"
    case hub(String)          // route and status, or the transport error
}
extension TrainingConfig: Codable {}

// Checkpoint.swift (new)
public struct TrainerCheckpoint: @unchecked Sendable {
    public static let format = "uli-checkpoint"
    public static let version = 1
    public var job: String
    public var microSteps: Int, updates: Int, examples: Int
    public var config: TrainingConfig
    public var adapter: [String: MLXArray]
    public var moments: [String: [MLXArray]]   // per key: m, v, step, in innerState() order
    public func write(to url: URL) throws       // training thread only
    public static func read(from url: URL) throws -> TrainerCheckpoint
}

// Trainer.swift: additions (they read private state, so they live in this file)
extension Trainer {
    public var isAtUpdateBoundary: Bool { get }            // pending == 0
    public func checkpoint(job: String) throws -> TrainerCheckpoint   // ULIError.checkpoint("boundary") otherwise
    public func restore(_ checkpoint: TrainerCheckpoint) throws       // before the first micro-step only
}

// EngineScheduler.swift: additions
public enum JobEnd: Sendable, Equatable { case finished, failed(String) }
extension EngineScheduler {
    public func runOnIdle<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T
    public var queueDepth: Int { get }
    public func jobEnd(of trainer: Trainer) -> JobEnd?      // nil while attached and unfinished
}

// Hub/ChatTraining.swift (new)
public enum ChatTraining {
    public static let endOfTurn = "<|im_end|>"
    public struct Message: Codable, Sendable, Equatable { public var role: String; public var content: String }
    public struct Row: Codable, Sendable, Equatable { public var messages: [Message] }
    public static func parse(_ jsonl: Data) throws -> [Row]
    public static func example(_ row: Row, tokenizer: any MLXLMCommon.Tokenizer) throws -> TrainingExample
}

// Hub/HubWire.swift (new): Codable mirrors of hub/wire, same JSON keys
public struct HubHeartbeat, HubNodeJob, HubLosses, HubLoad, HubAdapters,
              HubJobConfig, HubDatasetRef, HubCheckpointRef, HubAssignment, HubHeartbeatReply
extension HubJobConfig {
    public var trainingConfig: TrainingConfig { get }
    public var adapterConfig: AdapterConfig { get }
}

// Hub/HubClient.swift (new)
public enum HubJobFile: String, Sendable { case dataset, checkpoint }
public struct HubAdapterInfo: Sendable, Equatable { public var sha256: String; public var rank: Int; public var scale: Float }
public protocol HubTransport: Sendable {
    func heartbeat(_ beat: HubHeartbeat) async throws -> HubHeartbeatReply
    func download(job: String, file: HubJobFile, to url: URL) async throws
    func uploadCheckpoint(job: String, from url: URL, updates: Int, microSteps: Int,
                          sha256: String, writeSeconds: Double) async throws
    func uploadAdapter(job: String, from url: URL, sha256: String) async throws
    func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo?   // nil on 404
}
public final class HubClient: HubTransport {
    public init(baseURL: URL, apiKey: String, session: URLSession = .shared)
}

// Hub/NodeLoad.swift (new)
public final class RequestMeter: @unchecked Sendable {
    public init()
    public func record(now: Double)
    public func perMinute(now: Double) -> Double
}

// Hub/JobRunner.swift (new)
public struct NodeIdentity: Sendable {
    public var node: String, instance: String, url: String, base: String
    public var baseIdentity: BaseIdentity
}
public final class JobRunner: @unchecked Sendable {
    public init(hub: any HubTransport, identity: NodeIdentity, scheduler: EngineScheduler,
                base: BaseModel, bank: AdapterBank, store: AdapterStore,
                jobsDirectory: URL, meter: RequestMeter)
    public func clearJobsDirectory() throws
    public func tick() async
    public func run() async           // clearJobsDirectory, then tick every 2 s until cancelled
    public var phase: String { get }  // idle, preparing, training, finishing, ended
}
```

`uli-node` gains the four flags of section 3.1 in `NodeOptions`, a
`JobRunner` started by `serve` when `--hub` is set, and in `NodeEngine` a
`RequestMeter` and the fetch of section 3.6.

Changes to shipped contracts, each deliberate:

1. `Trainer` gains public members; no existing signature or behaviour changes.
2. `EngineScheduler`'s idle call can run one `runOnIdle` closure. Design 0004
   invariant N-5 (one piece per idle call, none with a request outstanding)
   still holds: a closure counts as the call's work, like `loadOne`.
3. `NodeEngine.resolve` fetches before refusing, only with `--hub`.

## 9. Invariants

| # | Invariant | Tests |
|---|---|---|
| H-1 | One job per node: the hub never holds two `training` jobs on one node, and a node runs one job | HR5, HR6, NL1 |
| H-2 | Terminal states never change | HJ2, HP8 |
| H-3 | Every route needs the key | HP1, HR18 |
| H-4 | Routing never picks a stale node or one without the base | HR11 to HR16 |
| H-5 | An adapter is reachable through the hub only after its job succeeded | HR10 |
| H-6 | Job records survive a hub restart; the registry refills from heartbeats | HS1, HP12 |
| H-7 | The receiver of every file checks its sha256; the hub writes by temp file and rename | HS3, HP9, NL2, NH5 |
| J-1 | Training data exists on the node only under `jobs/<id>/` (0700), and is gone after success, failure, cancel and node start | NL1 to NL5, A10 |
| J-2 | Only the adapter, checkpoints and per-update losses leave the node | NL1 |
| J-3 | Every MLX call M2 adds on the node runs on the training thread through `runOnIdle` | NC7, review |
| J-4 | Every update is mlx's `AdamW.applySingle` | NC1, review of `Trainer.swift` |
| J-5 | Checkpoints are taken only at update boundaries | NC4 |
| J-6 | A resumed trainer computes bit-identical losses and arrays to an uninterrupted one | NC3, NL6 |
| J-7 | A failed restore leaves the trainer as built | NC5 |

Design 0004's invariants M-1 to M-7 and N-1 to N-14 still hold, and their
tests stay in the suite.

## 10. Tests

### 10.1 Tripwires

`scripts/test-node.sh` stays as it is (`scripts/test-node.sh`).
`scripts/test-hub.sh` (new) runs `go vet ./...` and then `go test -json
-count=1 ./...` in `hub/`. It fails when the test exit status is non-zero,
when no event has `"Action":"pass"` with a `Test` field, or when any event has
`"Action":"skip"`. A skipped test emits `skip` with a `Test` field, and a
package without tests emits `skip` without one [verified with Go 1.27.1 on
this Mac, 2026-10-29]. So every package, `cmd/uli` included, must have a test.
`demo/banking77`'s Python tests run with `python3 -m unittest discover
demo/banking77`.

### 10.2 Hub jobs, store and API (track T10)

Fake clock; `httptest`; a temporary directory as the hub directory.

| Id | Input | Expected |
|---|---|---|
| HJ1 | `Totals` for (2000 rows, 3 epochs, accumulation 4), (10, 1, 4), (16, 1, 4) | (6000, 1500), (10, 3), (16, 4) |
| HJ2 | Every pair of states through `To` | Only the six moves of section 2.3 succeed; the rest return `ErrTransition` and leave the job unchanged |
| HJ3 | 3 good rows, two with system "S" and one without; then 3 rows all with "S" | Rows 3, `labels` equal to distinct assistant contents, `system` empty then "S", `sha256` of the bytes |
| HJ4 | One file per rule: invalid JSON; no `messages`; two user messages; assistant before user; system second; empty assistant content; role `tool`; content a number; a blank line between rows | One `BadRow` each, with the right line; a single blank last line is not a bad row |
| HJ5 | `ValidateName` on `banking77`, `a`, `a.b-c_d`, `""`, `-a`, `A`, `a/b`, 65 characters | First three pass, rest fail |
| HJ6 | `ValidateConfig` on the defaults, epochs 0, decay 4 with epochs 3, rate 0, `checkpointEvery` 0 | Defaults pass, rest fail |
| HJ7 | Totals (6000, 1500), 2000 rows, microSteps 2460, updates 615, anchor (t0, 600), now t0 + 150 s; second case anchor (t0, 612) | `Percent` 41.0, `Epoch` 2, ETA 8,850 s; second case no ETA |
| HS1 | `Open` a new directory, save a job, `Open` again | Directory mode 0700; the reloaded job equals the saved one |
| HS2 | A leftover `job.json.tmp` beside a valid `job.json` | `Open` loads `job.json` and ignores the temp file |
| HS3 | `WriteCheckpoint` with a wrong sha256 after a good one | `ErrChecksum`; the earlier file unchanged; no temp file left |
| HS4 | `WriteCheckpoint` above `limit` | `ErrTooLarge`; no file |
| HS5 | `WriteAdapter`, then `Adapter` | Record equal; the file hashes to its sha256 |
| HS6 | `DeleteJobFiles` | Dataset and checkpoint gone, `job.json` kept |
| HS7 | `WriteDataset` | File mode 0600 |
| HP1 | Every route of 2.4 and 3.2 without a key, and with a wrong key | 401 `unauthorized` each |
| HP2 | `POST /v1/jobs` with a valid file; then `GET` by id and by name | 201; state `queued`; totals; dataset on disk with the record's sha256; both `GET`s equal |
| HP3 | Same name again; a 65 MiB body; `epochs=0`; a bad row on line 2 | 409 `name_taken`; 413 `too_large`; 400 `invalid_request`; 400 `invalid_dataset` naming line 2, and no job directory |
| HP4 | Heartbeat from an idle node with the job's base | Reply `assign` with config and dataset as in 3.3 and `checkpoint` null; job `training` on that node with `startedAt` |
| HP5 | Reports with `losses` from 1 [a, b], then from 2 [c, d], then from 2 [] | `losses` [a, b], then [a, c, d], then [a] |
| HP6 | Job `training` on N with a checkpoint at 4; heartbeat from N, new instance, no job; then a report from it with `losses.from` 5 | `assign` carries the checkpoint ref; after the report, one `resumes` entry with `fromUpdates` 4 |
| HP7 | The same instance reports no job while its job is `training` | The job is sent again; no `resumes` entry |
| HP8 | Cancel a queued job; cancel a training job, then N's next heartbeat, then N's report with outcome `cancelled` and `dataDeleted`; cancel a succeeded job | `cancelled`, `dataDeleted` true, dataset gone; reply `cancel` lists the id, then `dataDeleted` true; 409 `job_finished` |
| HP9 | `PUT` checkpoint at 25 with a good sha256; again at 25; one with a wrong sha256; one for a queued job; `GET` it | 200 and `checkpoint.updates` 25 with `writeSeconds`; 409 `stale_checkpoint`; 400 `checksum_mismatch`; 409 `job_finished`; the same bytes |
| HP10 | `PUT` adapter with a good sha256; `GET /v1/adapters/{name}` | `succeeded`, `endedAt`, `adapter` set, progress equal to totals, dataset and checkpoint deleted; bytes with `Uli-Sha256`, `Uli-Rank` 8, `Uli-Scale` 10, `Uli-Base` |
| HP11 | Report with outcome `failed`, error "x" | `failed`, `error` "x", dataset deleted |
| HP12 | A second `Server` over the same directory after HP4 and a report at update 3; then N's heartbeat reporting the job at update 4 | Job still `training` on N; `GET /v1/nodes` empty until the heartbeat; no new `assign`; `updates` 4 |
| HP13 | Adapter record with `system` "S". Chat to `<base>:<adapter>` with only a user message; with its own system message "T"; chat to `<base>` | The fake node receives [system "S", user]; [system "T", user] unchanged; the base request unchanged |
| HP14 | `POST /v1/jobs/{ref}/eval` with an adapter model, then with the base | `eval.adapter` and `eval.base` set |
| HP15 | Each fixture in `hub/testdata/wire/` | Decodes into its `wire` type and re-encodes to equal JSON |

### 10.3 A9: routing and assignment over fake nodes (track T11)

Fake nodes are `httptest` servers that answer `/v1/chat/completions` with
their own name in the content, registered through real heartbeats. Each row
of spec 0001 section 4.5 has a passing and a refusing case.

| Spec 4.5 row | Passing case | Refusing case |
|---|---|---|
| Jobs | HR1: `POST /v1/jobs` returns an id, state `queued` | HR2: a dataset with one bad row is refused with 400 and no job exists |
| Assignment, base | HR3: a node with the job's base receives it | HR4: a node with another base, idle, receives nothing; the job stays `queued` |
| Assignment, one job per node | HR5: of two queued jobs, an idle node receives the older | HR6: the same node, reporting the first job, receives nothing; a node holding a `training` job on the hub but reporting none receives that job again, never the second |
| Store | HR7: the dataset `GET` hashes to the job's sha256; the adapter `GET` to the adapter's | HR8: an adapter `PUT` with a wrong sha256 is refused; nothing is stored and the job stays `training` |
| Inference naming | HR9: `qwen:a` and `qwen` reach a fake node with the body intact apart from 2.7 step 5 | HR10: `qwen:A/../b` 400; `qwen:none` 404 `adapter_not_found`; `qwen:t` while job `t` is training 409 `adapter_training` |
| Routing, base | HR11: two nodes, bases `qwen` and `gemma`; `qwen` requests reach the `qwen` node | HR12: only a `gemma` node live gives 503; a `qwen` node silent for 11 s gives 503 |
| Routing, adapter cached | HR13: node A stores adapter `a` with queue depth 3, node B does not with depth 0; a request for `qwen:a` goes to A, header `Uli-Adapter-Cached` true | HR14: A silent for 11 s; the request goes to B with the header false |
| Routing, least busy | HR15: neither caches; depths 2 and 0; the request goes to the depth-0 node | HR16: depths equal; the lower node id is chosen and the other is not, over 10 requests |
| Nodes | HR17: a heartbeat registers a node; `GET /v1/nodes` shows every field of 3.3 and `live` true | HR18: a heartbeat without `base`, and one with a wrong key, are refused with 400 and 401; the node is absent |

### 10.4 CLI and demo data (track T12)

| Id | Input | Expected |
|---|---|---|
| HC1 | `RenderWatch` of a fixed training job (615 of 1,500, epoch 2 of 3, 615 losses, checkpoint at 600 three minutes before `now`) and node (12 requests per minute, share 0.42, longest piece 0.15 s) | Equals `hub/cli/testdata/watch-training.txt` |
| HC2 | `RenderWatch` of a succeeded job with both evals and `dataDeleted` | Equals `watch-succeeded.txt` |
| HC3 | `RenderStatus` of a succeeded, a training and a cancelled job, and one node | Equals `status.txt` |
| HC4 | `uli submit` against an `httptest` hub that assigns at once; then a file with bad rows on lines 2 and 5 | Prints the dataset, uploaded and assigned lines; second case prints both line numbers, exits 1, sends no request |
| HC5 | `Grade` of `"card_arrival\nmore"`, `" card_arrival "`, `"Card_arrival"`, `"card_arrival<|im_end|>"` against `card_arrival` | true, true, false, false |
| HC6 | `uli eval` over a 500-row file, `--every 5`; again with `--system-file` | Requests for rows 0, 5, ..., 495 only, 100 in all; user message only, then system plus user; `max_tokens` 32, `temperature` 0; `--record` posts the counts |
| HC7 | `uli chat qwen:a` with stdin `hello` then `/base hi` | First request to `qwen:a`, second to `qwen`; the connected line names the node from `Uli-Node` |
| HC8 | `uli watch` on jobs that end `succeeded`, `failed`, `cancelled` | Exit 0, 1, 1 |
| HC9 | Key from `ULI_API_KEY`; from `$HOME/.uli/hub/api-key`; from neither | Each sent as the bearer token; the third exits 2 |
| HC10 | `cmd/uli` with no arguments | Usage on stderr, exit 2 |
| DC1 | `to_chat.py` on 3 rows of `train.jsonl` | 3 chat rows, file order kept, system = instruction, user = `text`, assistant = `label` |
| DC2 | The instruction in `to_chat.py` | Equals the string literal parts of `A1Prompts.instruction` read from `node/Sources/uli-bench/Support.swift` |
| DC3 | `base-system.txt` from a 3-label `labels.json` | Instruction, blank line, `Intents:`, then `- <label>` in file order, joined by newlines, as `A1Prompts.baseSystem` builds it |

### 10.5 Node checkpoint and `runOnIdle` (track T13)

`node/Tests/ULINodeTests/CheckpointTests.swift` and `RunOnIdleTests.swift`.
Tiny base `Tiny.makeBase()`, a bank with adapter `t` from `create(seed: 1)`,
`Tiny.examples(8)`, `TrainingConfig(maxTokens: 64, accumulation: 2, seed: 0,
epochs: 3, decayEpochs: 1)`: 24 micro-steps, 12 updates.

| Id | Input | Expected |
|---|---|---|
| NC1 | Run 4 updates of `AdamW(learningRate: 1e-3, biasCorrection: true).applySingle` on seeded arrays `[64, 8]`; save the state's `innerState()`; build a new state with `newState` and `_updateInternal`; apply 3 more updates with rates 1e-3, 5e-4, 1e-4 to both states | Restored arrays bitwise equal the saved ones, step dtype int32; all 3 later parameters and states bitwise equal between the two |
| NC2 | Checkpoint after 10 micro-steps; `write`, then `read` | Counters 10 and 5, examples 8, config equal; every array bitwise equal with dtype and shape; metadata `format` and `version` |
| NC3 | Run A: 24 micro-steps. Run B: 10 micro-steps, write, drop trainer and bank, new bank with `t` from `create(seed: 2)`, new `Trainer`, `read`, `restore`, 14 micro-steps | Losses of micro-steps 11 to 24 bitwise equal; final adapter arrays and moments bitwise equal; `optimizerUpdates` 12 in both |
| NC4 | After 9 micro-steps; after 10 | `isAtUpdateBoundary` false and `checkpoint` throws `ULIError.checkpoint` naming `boundary`; then true and it succeeds |
| NC5 | `restore` with: 7 examples; `epochs` 2; a rank-4 adapter's arrays; a trainer after one micro-step; `version` 2 | `ULIError.checkpoint` naming `examples`, `config`, `shape`, `started`, `version`; the trainer's counters and arrays unchanged |
| NC6 | After 10 micro-steps, `advance` with `shouldYield` true for 3 pieces, then `checkpoint` | Equal to the checkpoint taken at micro-step 10 before the suspended step began |
| NC7 | Started `EngineScheduler` with a trainer attached; `runOnIdle` a closure that records `Thread.current` and the event log length; the piece hook records `Thread.current`; then a request with `maxTokens` 16 submitted before a second `runOnIdle` | The closure's thread is the piece thread; it ran between a `pieceEnd` and the next `pieceStart`; the second closure starts after the request finishes; the closure's return value arrives |
| NC8 | A trainer run to the end; a trainer whose adapter is removed from the bank mid-job | `jobEnd` `.finished`; `.failed` with a message naming the adapter |
| NC9 | Three requests submitted while the piece hook holds a piece for 200 ms | `queueDepth` 3 during the hold, 0 after all finish |

### 10.6 Node job lifecycle and hub client (track T14)

New target `node/Tests/ULINodeHubTests/`, with its own tiny support. A
`FakeHub` implements `HubTransport` in memory and records every call. The
dataset is 8 chat rows; every user message contains the marker
`ULI-MARKER-<uuid>`. Job config: 1 epoch, accumulation 2, `maxTokens` 64,
`checkpointEvery` 2, so 8 micro-steps and 4 updates. The node root is a
temporary directory with `jobs/` and `adapters/`. Tests call `tick()` until
the outcome is acknowledged or 200 ticks pass.

| Id | Input | Expected |
|---|---|---|
| NL1 | A job that succeeds | While training: `jobs/<id>/` has mode 0700 and `dataset.jsonl` mode 0600. After: the directory is gone; the hub got a checkpoint at update 2 or later and an adapter whose sha256 equals the store's file; the last heartbeat has outcome `succeeded` and `dataDeleted`; no file under the root contains the marker; the store holds the adapter with origin `local` |
| NL2 | Dataset bytes whose sha256 differs from the assignment | Outcome `failed`, error naming `sha256`; directory gone; no marker |
| NL3 | sha256 matches; line 5 has two user messages | Outcome `failed`, error naming line 5; directory gone; no marker |
| NL4 | `cancel` in the reply after 2 or more micro-steps | Outcome `cancelled`; directory gone; no adapter upload; the store lacks the id; `jobEnd` of the trainer is not nil; no marker |
| NL5 | A leftover `jobs/j-old/dataset.jsonl` with the marker before `run()` | Gone before the first heartbeat reaches the fake hub |
| NL6 | An assignment with a checkpoint written by an earlier run at update 2 (micro-step 4) | The first training heartbeat has `updates` 2 and `losses.from` 3; the job ends at 4 updates; final arrays bitwise equal to an uninterrupted run's |
| NL7 | `heartbeat` throws for 3 ticks mid-training, then works | Micro-steps advance during the outage; the outcome is sent until a heartbeat succeeds, then the runner is idle |
| NL8 | Any training heartbeat | `base`, `baseIdentity`, `adapters`, `queueDepth`, `load` present; each `losses` value equals the mean of its update's micro-step losses in `microStepReports` |
| NH1 | `HubClient.heartbeat` through a `URLProtocol` stub | `POST /v1/nodes/<node>/heartbeat`, bearer key, body JSON equal to `heartbeat.json` built from the same values; `heartbeat-reply.json` decodes with every field |
| NH2 | `heartbeat-reply.json`'s config | `trainingConfig` equals `TrainingConfig(seed: 0, epochs: 3, decayEpochs: 1)`, learning rate bitwise equal to `Float(1e-4)`; `adapterConfig` equals `AdapterConfig()` |
| NH3 | `uploadCheckpoint` answered 200, then 409 | Headers `Uli-Updates`, `Uli-Micro-Steps`, `Uli-Sha256`, `Uli-Write-Seconds` and the file bytes; then `ULIError.hub` naming the route and 409 |
| NH4 | `fetchAdapter` answered 200 with headers, then 404 | File written and info returned; then nil |
| NH5 | `NodeEngine` with a hub, adapter `x` not stored: a chat request for `tiny:x`; a second one; a hub answering 404; a hub sending bytes with the wrong sha256 | 200 and `x` stored with origin `hub`, one fetch; no second fetch; 404 `adapter_not_found`; 502 `adapter_fetch_failed` and nothing stored |
| NH6 | `NodeOptions.parse` with `--hub`, `--node-id mac`, `--advertise`, `--jobs`; with `--node-id A/B`; with no `--hub` | Parsed; refused; hub unset, so N38 and the M1 behaviour are unchanged |

## 11. Tracks, waves 14 to 16

Track ids continue the series in [TASKS](../TASKS.md). Implementers work in
worktrees under `~/Desktop/code/uli-wt/` on `owizdom/<slug>` branches.

### Wave 14: seam and failing tests

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 14a | C4 | Section 8 as compiling stubs; the wire fixtures; the new test target | `hub/go.mod`, `hub/wire/wire.go`, `hub/jobs/jobs.go`, `hub/store/store.go`, `hub/routing/routing.go`, `hub/api/api.go`, `hub/cli/cli.go`, `hub/cmd/uli/main.go`, `hub/testdata/wire/*.json`, `node/Sources/ULINode/Contract.swift`, `node/Sources/ULINode/Trainer.swift` (declarations only), `node/Sources/ULINode/EngineScheduler.swift` (declarations only), new `node/Sources/ULINode/Checkpoint.swift`, new `node/Sources/ULINode/Hub/*.swift`, `node/Package.swift` |
| 14b | T10 | HJ, HS, HP tests and the Go tripwire | `hub/jobs/*_test.go`, `hub/store/*_test.go`, `hub/api/api_test.go`, `hub/api/protocol_test.go`, `hub/wire/*_test.go`, `scripts/test-hub.sh` |
| 14b | T11 | A9: HR1 to HR18 | `hub/routing/*_test.go`, `hub/api/a9_test.go` |
| 14b | T12 | HC tests and goldens, DC tests | `hub/cli/*_test.go`, `hub/cli/testdata/**`, `hub/cmd/uli/*_test.go`, `demo/banking77/test_to_chat.py` |
| 14b | T13 | NC1 to NC9 | New `node/Tests/ULINodeTests/CheckpointTests.swift`, `RunOnIdleTests.swift` |
| 14b | T14 | NL1 to NL8, NH1 to NH6 | `node/Tests/ULINodeHubTests/**` |

Every 14b test fails on `unimplemented`, never on a compile error.

### Wave 15: implementation

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 15a | F23 | Hub core: jobs, store, API, proxy, key; T10 green | `hub/jobs/*.go`, `hub/store/*.go`, `hub/api/*.go`, `hub/wire/*.go` (not tests), new `docs/reference/hub-api.md`, `docs/reference/README.md` |
| 15a | F18 | `NextJob`, `Route`, `Live`; T11 green with F23 | `hub/routing/*.go` (not tests) |
| 15a | F19 | Checkpoint, restore, `runOnIdle`, `queueDepth`, `jobEnd`; T13 green | `node/Sources/ULINode/Trainer.swift`, `Checkpoint.swift`, `EngineScheduler.swift`, `docs/architecture/trainer.md`, `docs/architecture/scheduler.md` |
| 15a | F21 | The CLI; T12's HC tests green | `hub/cli/*.go`, `hub/cmd/uli/*.go` (not tests), new `docs/developer/hub-and-cli.md`, `docs/developer/README.md` |
| 15b | F20 | `ChatTraining`, `HubClient`, `JobRunner`, `RequestMeter`, `uli-node` flags, wiring and fetch; T14 green; needs F19 | `node/Sources/ULINode/Hub/*.swift`, `node/Sources/uli-node/**`, `docs/reference/node-api.md`, `docs/developer/run-node.md`, `docs/architecture/overview.md` |
| 15b | F22 | `to_chat.py`, `demo/e2e.sh` with `--smoke`, the evidence bundle; DC tests green | `demo/banking77/to_chat.py`, `demo/banking77/README.md`, new `demo/e2e.sh`, new `changelog.d/m2-hub.md` |

### Wave 16: review, measurement, close

Constraint during any measurement run: no builds or test runs on the machine.

| Step | Track | Scope | Writes |
|---|---|---|---|
| 16a | R4 | Independent read-only review of waves 14 and 15 against spec 0001 (G9 to G13, sections 3, 4.5, 4.6, 4.7) and this design, in scope per the review gate | Findings to the orchestrator; fixes go to a new F track with a regression test |
| 16b | | `scripts/test-node.sh` and `scripts/test-hub.sh`, full | Run logs with SHA in the journal |
| 16c | | `demo/e2e.sh --smoke` (7.1) | Evidence bundle; the overnight run waits for it to pass |
| 16d | | `demo/e2e.sh` overnight (7.2) | Evidence bundle and report |
| 16e | | M2 close against spec 0001 section 6 | `docs/reports/` |

## 12. Pre-mortem

It is M2's close and the approver does not accept it. Why, ranked:

| Rank | Reason | Countermeasure in this design |
|---|---|---|
| 1 | The overnight run fails late and costs a second night | The smoke run rehearses every step first, including a kill and resume on the real model (S4) and A1's first losses (S2); checkpoints every 25 updates bound a crash's loss; NC3 proves resume on the tiny model |
| 2 | The hub grew features nobody asked for | Section 1 ties every mechanism to a goal, test or sketch line, and lists the cuts; one mutex, files, one key; no reassignment, no web page |
| 3 | A8 misses A1's bar because the HTTP prompt differs from the training prompt | Chat rows carry A1's instruction; the hub adds it when a request has none; the node uses A1's template call; `eval` uses A1's grading rule; S2 catches a different training path before the long run |
| 4 | Resume is not exact, or M2 changed the trainer's numbers, so the graded A1 adapter no longer stands in | Option A keeps mlx's `applySingle` for every update; NC1, NC3, NL6; the adapter comparison with A1 round 2 in the evidence |
| 5 | Training data outlives the job somewhere | One directory, deleted before upload; a wipe at node start; marker scans in NL1 to NL5; the live `grep` in 7.2 step 6; no row logging |
| 6 | The 100-row grade is unrepresentative | Every fifth row covers all 77 labels; the base is graded on the same rows |
| 7 | A checkpoint write stalls serving | Written on the training thread at an idle call with no request outstanding; S1 measures each write against 0.25 s; if it fails, the fallback copies arrays to host memory on the training thread and writes from another thread |
| 8 | The Go and Swift sides disagree on a field name | One set of JSON fixtures read by both suites (HP15, NH1, NH2) |
| 9 | `_updateInternal` changes under a future `mlx-swift` pin | NC1 and NC3 fail at once; option B is designed as the fallback |
| 10 | A review finds the hub resembles Darkbloom's coordinator | The hub is written from spec 0001 section 4.5 and the Go standard library only; d-inference is never opened; R4 checks spec 0001 section 4.7 |

## 13. Alternatives not taken

| Alternative | Why not |
|---|---|
| uli's own AdamW (option B) | Moves the trainer's arithmetic into uli code; kept as the fallback (5.2) |
| A patched `mlx-swift` (option C) | A new vendored package, patch path and dependency override for two initialisers (5.2) |
| Hub pushes jobs to a node route | Opens a new route on the node, and needs node reachability and retries on the hub side; pull rides the heartbeat the spec already requires |
| Separate register, progress and outcome routes | Three routes carry what one heartbeat carries; registration then also survives a hub restart for free |
| A job-level instruction plus input and output rows | Needs a flag or a header the sketch does not have (4.2) |
| Clients must send the system message | A plain OpenAI client would get a different prompt from training; the hub rule is five lines (2.7) |
| Checkpoints kept on the node only | Spec 4.5 stores checkpoints on the hub, and one source of truth makes the start wipe safe |
| Checkpoint captured inside the update piece | Adds work to `Trainer.update`, the code A1's validity rests on |
| Checkpoint every update | About 197 MB every 17 s [INFERENCE] for a gain of at most 24 updates on a crash |
| The node grades held-out rows after training | Ships held-out data to the node and adds a grader in Swift; `uli eval` grades through the real API path A8 asks for |
| `GET /v1/models` on the hub | No goal, test or sketch line needs it |
| Moving a job off a silent node | Spec 0001 later goal L6; one node in v1 |
| Streaming `watch` over SSE | Polling every 2 s meets the sketch; one fewer mechanism |
| Deduplicating datasets by hash | Needs reference counts for deletion; no test needs it |

## 14. Open questions for the approver

1. The hub adds an adapter's training system message to requests that have
   none (2.7, step 5). Accept, or should clients always send it?
2. A8's rule: adapter at least base plus 15 points on the same 100 rows
   (proposed), or against A1's recorded base of 73.6% plus 15, so 88.6%?
3. The overnight run serves no other load, as A1 did. Run it under 0.2
   requests per second instead? Training would then get about 42% of the
   time [INFERENCE: the idle share in the M1 close], so the run would last
   more than twice as long.
4. Checkpoints every 25 updates, about 197 MB each, about 7 minutes apart on
   an idle Mac. Acceptable?
5. A job on a node that never returns stays `training`. Acceptable for v1?
6. The hub deletes a job's dataset and checkpoint when it ends, and keeps
   job records and adapters forever. Acceptable?
7. Job names are unique forever and become the adapter id. Acceptable?
8. If the hub rejects an adapter upload because the job was cancelled in the
   last seconds, the adapter stays in the node's store, which has no public
   remove (scout S4, not found 4). Add a remove now, or log it as a follow-up?

## Related

- [Spec 0001](../specs/0001-uli-v1.md)
- [Design 0004: M1, adapter serving on EngineV2](0004-m1-adapter-serving-on-enginev2.md)
- [Scout S4](../reports/2026-10-29-m2-scout-s4-node.md), [S5](../reports/2026-10-29-m2-scout-s5-checkpoint.md), [S6](../reports/2026-10-29-m2-scout-s6-conventions-prompts.md)
- [M1 close](../reports/2026-10-29-m1-close.md)
- [A1 round 2](../reports/2026-10-28-a1-three-epochs-decay.md)
- [Tasks](../TASKS.md)
