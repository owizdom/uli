# Hub HTTP API

> Last updated: 2026-11-03

The routes, parameters, headers and status codes of the uli hub, for anyone writing a client or a node. Every route needs the key. Routes are dispatched in `hub/api/api.go` (`Server.ServeHTTP`).

## Authentication

Every route, including the node routes, needs `Authorization: Bearer <key>`. The key is the operator key or an active tester key. A missing key, or one that matches neither, answers 401 `unauthorized` before the route is looked at (`Server.authorized`, `hub/api/api.go`).

## Keys

| Key | Where it lives | Reaches |
|---|---|---|
| Operator key | `ULI_API_KEY` on the hub, else the file `api-key` in the hub directory, which the hub creates with mode 0600 on first start (`hubKey`, `hub/cli/commands.go`) | Every route |
| Tester key | Its SHA-256 is one entry in `testers.json` in the hub directory; the key is printed once by `uli tester add` and never stored (`AddTester`, `hub/api/testers.go`) | The customer routes, as the table below sets out |

`testers.json` is a JSON array of `{name, sha256, created, revoked}` objects (`tester`, `hub/api/testers.go`). `uli tester revoke` sets `revoked` (`RevokeTester`). The file is written with mode 0600 through a temporary file and a rename (`writeTesters`).

The hub reads the file again when its modification time or size changes (`testerCache.lookup`), so an added or revoked key works on the next request with no restart. A revoked entry is skipped, and a file that does not parse admits no tester key. Without the file only the operator key is accepted.

A job's `owner` is the tester's name. It is absent for a job the operator created (`Job.Owner`, `hub/jobs/jobs.go`).

### Tester key by route

Each route with a tester key. Node routes are refused for every tester.

| Route | With a tester key |
|---|---|
| `POST /v1/jobs` | Sets `owner` to the tester's name (`createJob`, `hub/api/jobs.go`) |
| `GET /v1/jobs` | Lists only jobs whose `owner` is the tester (`listJobs`, `visible`, `hub/api/jobs.go`) |
| `GET /v1/jobs/{ref}`, `POST /v1/jobs/{ref}/cancel`, `POST /v1/jobs/{ref}/eval` | 404 `job_not_found` for a job owned by another tester (`getJob`, `cancelJob`, `recordEval`) |
| `GET /v1/jobs/{ref}/dataset`, `GET` and `PUT /v1/jobs/{ref}/checkpoint`, `PUT /v1/jobs/{ref}/adapter` | 404 `job_not_found` for any job (`jobAction`, `hub/api/api.go`) |
| `POST /v1/nodes/{node}/heartbeat`, `GET /v1/adapters/{id}` | 404 `not_found` (`ServeHTTP`, `hub/api/api.go`) |
| `GET /v1/nodes` | The same list, with each node's current job (`beat.job`) removed and its adapter lists (`beat.adapters.stored`, `beat.adapters.resident`) holding only the tester's own adapters (`listNodes`) |
| `POST /v1/chat/completions` with `<base>` | Proxied, as for the operator key |
| `POST /v1/chat/completions` with `<base>:<adapter>` | 404 `adapter_not_found` when the adapter's job has another owner, whatever its state (`Server.chat`, `hub/api/nodes.go`) |

## Job ids

A job id is `j-` followed by eight lowercase hex digits, for example `j-7f3a0c11`. The hub makes ids only in `Server.newID` (`hub/api/jobs.go`), and it accepts a stored id only when it matches `jobIDPattern`, `^j-[0-9a-f]{8}$` (`hub/store/store.go`).

| Where | Rule |
|---|---|
| Hub load | `Store.Open` skips a stored `job.json` whose `id` does not match, logs `store: skipping`, and loads the other jobs |
| Node assignment | A node refuses an assignment whose id fails `isValidJobID` (`node/Sources/ULINode/Hub/JobRunner.swift`). The job fails with an assignment error |
| Node disk | The node builds no job directory from a refused id and writes no file for it; `prepare` uses the fixed placeholder `.rejected` (`node/Sources/ULINode/Hub/JobRunner.swift`). On failure, `end` passes `.rejected` and `.upload-<id>.safetensors` to `removeDirectChild`, which removes a path only when it resolves to a direct child of the jobs folder. For an id containing `/`, the upload path can resolve to no direct child (`.upload-a/b.safetensors` removes nothing) or to another one (`.upload-/../x.safetensors` removes `x.safetensors` in the jobs folder). Nothing outside the jobs folder is removed |

## Errors

An error is `{"error": {"message", "type", "code"}}`. `type` is `invalid_request_error` below 500 and `server_error` from 500 (`fail` in `hub/api/api.go`).

| Status | `code` | When |
|---|---|---|
| 400 | `invalid_request` | Bad JSON, a missing or unparsable parameter, a heartbeat without `base` or `instance` |
| 400 | `invalid_dataset` | A dataset row breaks a rule; the message names the first bad line |
| 400 | `invalid_name` | A job name or adapter id fails `^[a-z0-9][a-z0-9._-]{0,63}$` (`jobs.ValidateName`) |
| 400 | `checksum_mismatch` | Uploaded bytes do not hash to `Uli-Sha256` |
| 401 | `unauthorized` | Missing or wrong key |
| 404 | `job_not_found`, `adapter_not_found`, `file_not_found`, `checkpoint_not_found`, `not_found` | The job, adapter, file or route does not exist |
| 405 | `method_not_allowed` | Wrong method on a known route |
| 409 | `name_taken` | A job of that name exists, finished or not |
| 409 | `job_finished` | Cancel, checkpoint or adapter upload for a job that is not `training` (a queued job can be cancelled) |
| 409 | `stale_checkpoint` | The checkpoint's `Uli-Updates` is not above the stored one |
| 409 | `adapter_training` | Chat names an adapter whose job is `queued` or `training` |
| 413 | `too_large` | Body above the route's cap |
| 502 | `node_unreachable` | The proxy could not reach the node |
| 503 | `no_node_for_model` | No live node holds the base |

## Customer routes

| Route | Body | Answer |
|---|---|---|
| `POST /v1/jobs?name=&base=&epochs=&decay_epochs=&learning_rate=&seed=&checkpoint_every=` | The dataset JSONL, at most 64 MiB | 201 and the job record. `name` and `base` are required; other parameters take `jobs.DefaultConfig` |
| `GET /v1/jobs` | | Every job record, newest first; a tester key gets its own jobs only (see Keys) |
| `GET /v1/jobs/{ref}` | | One job record; `ref` is the job id or name |
| `POST /v1/jobs/{ref}/cancel` | | 200 and the record |
| `POST /v1/jobs/{ref}/eval` | `{"model", "correct", "total"}` | 200 and the record; stored as `eval.adapter` when `model` contains a colon, else `eval.base` |
| `GET /v1/nodes` | | Every node heard from since the hub started: `beat`, `seenAt` and `live` |
| `POST /v1/chat/completions` | OpenAI chat request, at most 1 MiB | The node's answer, streamed through, with headers `Uli-Node` and `Uli-Adapter-Cached` |

Progress figures `epoch`, `percent`, `elapsedSeconds` and `etaSeconds` are computed on each read (`Server.view`); `etaSeconds` is null until 5 updates have run since the job was last sent to a node process (`Job.ETA`). Cancelling a queued job sets `dataDeleted`. Cancelling a training job leaves it false until the node confirms in a heartbeat.

## Node routes

| Route | Purpose |
|---|---|
| `POST /v1/nodes/{node}/heartbeat` | Registers the node and reports its job. The reply carries `assign` and `cancel` (`wire.HeartbeatReply`). `node` in the body must equal the path |
| `GET /v1/jobs/{ref}/dataset` | The dataset bytes, with `Uli-Sha256`. 404 once the job's files are deleted |
| `GET /v1/jobs/{ref}/checkpoint` | The latest checkpoint bytes, with `Uli-Sha256` |
| `PUT /v1/jobs/{ref}/checkpoint` | A new checkpoint, at most 1 GiB. Headers `Uli-Updates`, `Uli-Micro-Steps`, `Uli-Sha256`, `Uli-Write-Seconds` |
| `PUT /v1/jobs/{ref}/adapter` | The trained adapter, at most 512 MiB. Header `Uli-Sha256`, and `Uli-Tokens` with the node's final count of tokens trained, which raises the job's `tokens` when larger (`putAdapter`). The job becomes `succeeded` and its dataset and checkpoint are deleted |
| `GET /v1/adapters/{id}` | Adapter bytes. Headers `Uli-Sha256`, `Uli-Rank`, `Uli-Scale`, `Uli-Base` |

Only the operator key reaches these routes. A tester key gets 404 on each of them, as the Keys section lists.

The receiver of each file checks its sha256. The hub writes through a temporary file and a rename, so a refused upload leaves the earlier file in place (`hub/store/store.go`, `writeStream`).

## Chat routing

The `model` field is `<base>` or `<base>:<adapter>` (`Server.chat` in `hub/api/nodes.go`).

1. An adapter id that fails the name rule answers 400.
2. A named adapter must be stored with the same base. Otherwise a job of that name that is `queued` or `training` answers 409 `adapter_training`, and anything else answers 404 `adapter_not_found`. With a tester key, an adapter whose job has another owner counts as not stored (`Server.chat`).
3. `routing.Route` picks among live nodes holding the base: adapter stored first, then lower `queueDepth`, then lower node id.
4. When the adapter's record has a `system` text and no message has role `system`, the hub inserts that message first.
5. The request is forwarded to the node's `/v1/chat/completions` through `httputil.ReverseProxy` with flushing on, so SSE streams through. The hub's `Authorization` header is not forwarded.

## Assignment and reports

On each heartbeat the hub first applies the node's job report, then asks `routing.NextJob` for a job (`Server.heartbeat`).

| Rule | Behavior |
|---|---|
| Losses | `losses.values` are written from index `losses.from` minus 1 and the history is cut after the last one, so a repeated report changes nothing (`Server.applyReport`) |
| Resend | A `training` job whose node reports no job is sent again with its latest checkpoint. A new `instance` moves the ETA anchor and the next report adds a `resumes` entry with `fromUpdates` equal to `losses.from` minus 1 |
| Outcome `failed` | The job becomes `failed` with the node's `error`, and the hub deletes its dataset and checkpoint |
| Outcome `cancelled` | A job still `training` becomes `cancelled` |
| Outcome `succeeded` | No state change; the job succeeds when the adapter upload verifies |
| `cancel` | Lists the reported job id when the hub does not hold it as `training` on that node |

## Usage metrics

The hub appends one JSON line per event to `metrics/YYYY-MM-DD.jsonl` in its directory, by UTC day, with mode 0600 (`hub/api/metrics.go`). Every line has `event`, `time` and `tester` (empty for the operator). Lines hold counts and timings only: no dataset rows, prompts, answers, labels or keys. A write failure is logged and never fails the request.

| Event | Written when | Fields |
|---|---|---|
| `job_created` | `POST /v1/jobs` succeeds | `job`, `base`, `rows`, `labels`, `bytes`, `epochs` |
| `job_started` | The job is first assigned to a node | `job`, `node`, `node_kind` |
| `job_ended` | The job succeeds, fails or is cancelled | `job`, `outcome`, `updates`, `examples`, `tokens`, `epochs`, `error_code`, `node_kind` |
| `eval_recorded` | `POST /v1/jobs/{ref}/eval` succeeds | `job`, `side` (`adapter` or `base`), `correct`, `total` |
| `chat` | Every chat request with a valid key: a proxied response closes, or the hub refuses it (400, 404, 409, 413, 502, 503). A request refused before routing (400 to 413, 503) names no node; a 502 names the node it could not reach. A 401 or 405 writes no event | `model_kind` (`base` or `adapter`), `job`, `node`, `node_kind`, `status`, `stream`, `prompt_tokens`, `completion_tokens`, `ttfb_ms`, `total_ms` |

`node_kind` is `darkbloom-provider` for the node hosted inside the patched Darkbloom provider and `uli-node` for the standalone node; a heartbeat without `kind` counts as `uli-node`. Chat tokens come from the node's `usage`: the JSON body, or the final usage chunk of a stream that asked for it; otherwise both are `null`. `tokens` on a job is the node's running total of training tokens, summed from each micro-step and kept through checkpoints. `uli stats` reads these files ([CLI guide](../developer/hub-and-cli.md)).

## Related

- [Node API](node-api.md): the routes the hub proxies chat to.
- [Spec 0001](../specs/0001-uli-v1.md): section 4.5 is the hub's contract.
