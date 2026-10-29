# Run the node

> Last updated: 2026-10-29

How to start `uli-node` on a Mac, import an M0 adapter and query the server. For developers and operators with a built node.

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

Defaults are in `NodeOptions` (`node/Sources/uli-node/NodeOptions.swift`).

## Verify

`curl -s localhost:8080/health` returns `{"status":"ok", ...}`, and `curl -s localhost:8080/v1/models` lists the base and `<base-id>:intents`.

## Troubleshooting

- Metal library not found: the metallib is missing beside the executable; see the prerequisites.
- 404 on a valid adapter: `GET /v1/models` shows what the store holds. An adapter stored under a different base revision is listed but fails its load check, and the request answers 500.
- Out of memory on a 16 GiB Mac: lower `--kv-mib`, and close other model processes.

## Related

- [Node HTTP API](../reference/node-api.md)
- [Adapter file format](../reference/adapter-format.md)
- [Run a measurement](measure.md)
