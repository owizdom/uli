# Run the node

> Last updated: 2026-10-29

How to start `uli-node` on a Mac, import an M0 adapter, query the server and join a hub. For developers and operators with a built node.

## Prerequisites

1. The node builds; see [Build the node](build.md).
2. A Qwen3.5 MLX artifact, by default in `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp`.
3. `vendor/mlx.metallib` copied beside the executable. `swift build` compiles no Metal kernels, so run `cp vendor/mlx.metallib node/.build/debug/` after a debug build.

## Steps

1. Import an adapter file written by an M0 run. The command loads the base to validate the file against it, then copies it into the store:

   ```sh
   node/.build/debug/uli-node import-adapter runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors --id intents
   ```

   `--rank` and `--scale` default to 8 and 10, the v1 config. The id must match `^[a-z0-9][a-z0-9._-]{0,63}$`.

2. Start the server:

   ```sh
   node/.build/debug/uli-node serve --port 8080
   ```

   `serve` is the default command. It prints `uli-node: serving <base-id> on http://127.0.0.1:8080` once the base is loaded.

3. Ask the base, then the base with the adapter:

   ```sh
   curl -s localhost:8080/v1/chat/completions -d '{"model":"Qwen3.5-9B-MLX-4bit-mtp","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
   curl -s localhost:8080/v1/chat/completions -d '{"model":"Qwen3.5-9B-MLX-4bit-mtp:intents","messages":[{"role":"user","content":"hello"}],"max_tokens":16}'
   ```

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--model DIR` | `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp` | Base artifact |
| `--base-id ID` | the `--model` directory name | Name clients use for the base |
| `--host HOST` | `127.0.0.1` | Bind address; the node has no auth |
| `--port N` | 8080 | Listen port |
| `--adapters DIR` | `~/.uli/node/adapters` | Adapter store |
| `--kv-mib N` | 768 | KV cache budget in MiB |
| `--hub URL` | unset | Hub to register with. Unset keeps the node standalone |
| `--node-id ID` | the host name, lowercased, other characters replaced by `-` | Name the hub knows the node by; must match `^[a-z0-9][a-z0-9._-]{0,63}$` |
| `--advertise URL` | `http://<host>:<port>` | URL the hub reaches the node at |
| `--jobs DIR` | `~/.uli/node/jobs` | Where job files live while a job runs |

Defaults are in `NodeOptions` (`node/Sources/uli-node/NodeOptions.swift`).

## Join a hub

1. Start the hub; see [Run the hub and the uli CLI](hub-and-cli.md). A node on the hub's Mac needs its own port, for example `--port 8081`.
2. Give the node the hub's key: `ULI_API_KEY`, else the file `~/.uli/hub/api-key`. The node exits with status 2 before loading the model when neither exists.
3. Start the node with the hub flags:

   ```sh
   node/.build/debug/uli-node serve --port 8081 --hub http://127.0.0.1:8080 --node-id mac
   ```

The node deletes everything under its jobs directory before its first heartbeat. A job in progress at a restart therefore restarts from the hub's latest checkpoint. The job directory `<jobs>/<id>/` has mode 0700, holds the dataset with mode 0600, and is deleted when the job succeeds, fails or is cancelled.

## Verify

`curl -s localhost:8080/health` returns `{"status":"ok", ...}`, and `curl -s localhost:8080/v1/models` lists the base and `<base-id>:intents`. With a hub, `GET /v1/nodes` on the hub shows the node with `live` true within a few seconds.

## Troubleshooting

- Metal library not found: the metallib is missing beside the executable; see the prerequisites.
- 404 on a valid adapter: `GET /v1/models` shows what the store holds. An adapter stored under a different base revision is listed but fails its load check, and the request answers 500.
- `--node-id must match` or `--hub needs a URL` at startup: fix the flag; the node validates both before loading the model.
- The node never appears on the hub: check the key, that `--hub` is reachable from the node, and that the base id matches the base the job names.
- Out of memory on a 16 GiB Mac: lower `--kv-mib`, and close other model processes.

## Related

- [Node HTTP API](../reference/node-api.md)
- [Hub and CLI](hub-and-cli.md)
- [Adapter file format](../reference/adapter-format.md)
- [Run a measurement](measure.md)
