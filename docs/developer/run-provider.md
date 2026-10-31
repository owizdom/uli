# Run the research provider

> Last updated: 2026-10-31

How to build the patched Darkbloom provider, run it with a uli node hosted inside it, and drive it from the uli hub. The contract is [design 0006](../design/0006-m3-darkbloom-provider-patch.md) section 10. The provider is a local research build under the Darkbloom License Agreement and never part of the node or the hub; see [upstream patches](../../patches/README.md).

## Prerequisites

1. The research provider builds; see [Build the node](build.md#build-the-research-provider). A Swift 6.3 toolchain builds it because patch `0000` removes the two shadowing closures.
2. A Qwen3.5 MLX artifact the provider can find in the Hugging Face cache layout, for example a snapshot directory symlinked to `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp`. The symlink gives M2's identity, so M2's adapters load.
3. For hub-driven training, a running hub; see [Run the hub and the CLI](hub-and-cli.md).

## Steps

1. Bootstrap and build. This resets `vendor/d-inference` and applies patches `0000` to `0003`; do not run it while a provider is running from that tree:

   ```sh
   scripts/bootstrap-provider.sh
   ```

2. Set `mtp_mode` to `off` in `~/.config/darkbloom/provider.toml`. Under `auto` a `qwen3_5` head activates its MTP assistant, and the host refuses a slot with an assistant:

   ```toml
   [backend]
   mtp_mode = "off"
   ```

3. Start the provider. The host is inert unless `DARKBLOOM_ULI_RESEARCH` is exactly `1`:

   ```sh
   DARKBLOOM_ULI_RESEARCH=1 \
   ULI_HUB_URL=http://127.0.0.1:8080 \
   vendor/d-inference/provider-swift/.build/debug/darkbloom start \
     --local --no-auth --port 8000 --model <provider model id>
   ```

   On a 16 GB Mac add `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM=1`. It sets the `--local` load gate's headroom to 0 so the 9B model loads; the KV gate and the reslice floor are unchanged.

   `--no-auth` is required because the hub's proxy deletes `Authorization` before it forwards, and the local endpoint otherwise demands its own bearer token. Port 8000 is the production build's default and the port the host advertises.

4. Read the log on standard error. A good start prints `uli-research: attached <model id> sites=<N>`. A refusal prints `uli-research: not attached <model id>: <reason>` and the provider serves the model unchanged.

5. Check the adapter route. A base request names the base id alone and an adapter request names `<base>:<adapter>`:

   ```sh
   curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"<base>:banking77","messages":[{"role":"user","content":"hello"}]}'
   ```

## How the hub drives the provider

The host starts uli's `JobRunner` and `HubClient` inside the provider when `ULI_HUB_URL` is set. The runner registers with the hub and heartbeats the url `http://127.0.0.1:8000`. The hub reaches the node only at that url plus `/v1/chat/completions`, so `uli submit` sends a job to the runner and `uli chat <base>:<adapter>` reaches the provider's local server. The node opens no job route. Without `ULI_HUB_URL` no runner starts and only chat serves.

When the slot leaves the server, the host stops the node. The next eligible slot build attaches a new node with a new instance, and the hub re-sends the training job with its checkpoint.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `DARKBLOOM_ULI_RESEARCH` | Unset | Must be `1` for the host to register |
| `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM` | Unset | `1` sets the `--local` load gate's headroom to 0 |
| `ULI_BASE_ID` | The slot's provider model id | Heartbeat `base`, and `<base>` in chat model names |
| `ULI_HUB_URL` | Unset | Hub base URL. Unset runs no `JobRunner` |
| `ULI_API_KEY` | `~/.uli/hub/api-key` | Hub key. Required when `ULI_HUB_URL` is set |
| `ULI_NODE_ID` | `darkbloom-local` | Heartbeat `node` |
| `ULI_ADVERTISE_URL` | `http://127.0.0.1:<port>` for bind `127.0.0.1` or `0.0.0.0`, else `http://<bind>:<port>` | Heartbeat `url` |
| `ULI_ADAPTERS_DIR` | `~/.uli/node/adapters` | The adapter store |
| `ULI_JOBS_DIR` | `~/.uli/node/jobs` | Job folders, wiped when the runner starts |

## What the host refuses

| Case | Result |
|---|---|
| Slot has an MTP assistant | Not attached; set `mtp_mode = "off"` |
| Model is not a `Qwen35Model` (non-MoE) or `Qwen35TextModel` | Not attached |
| A second slot while one is attached | Not attached |
| Adapter request with image, video or audio | 400 `media_unsupported` |
| Adapter request with `tools` | 400 `tools_unsupported` |
| Unknown adapter | 404 `adapter_not_found` |

The batch and Responses routes do not carry adapters; `<base>:<adapter>` there is an unknown model. See [Provider host](../reference/provider-host.md) for the full refusal table.

## On a fresh Mac

Found on the rented 24 GiB Mac for M3 (macOS 27.2, Swift 6.4, Command Line Tools only):

- SwiftPM 6.4 builds with `swiftbuild` by default, which compiles `.metal` files and needs Xcode. Pass `--build-system native` to every `swift build` and copy the prebuilt metallibs from a Mac that has them; check their sha256 after the copy.
- `darkbloom start --local` runs under AppKit and hangs without a logged-in desktop session. Log in once over VNC, then start it from SSH with `sudo launchctl asuser <uid> sudo -u <user> ...`.
- The Hugging Face cache needs `refs/main` naming the snapshot directory, or the provider lists no EngineV2-capable model.
- huggingface_hub 1.8 writes no `.cache/huggingface/trees/<commit>.json`. Without it the provider reports no revision for the model and the host refuses every adapter as "base identity differs". Copy the file from a cache that has it.
- The provider's load gate counts the page cache as unavailable memory. Run `sudo purge` before each start, or the load fails with `token_budget_exhausted`; `demo/m3-provider.sh` does this.
- The provider's own test suites need XCTest, which the Command Line Tools do not ship. They build only with Xcode.

## Related

- [Build the node](build.md)
- [Run the hub and the CLI](hub-and-cli.md)
- [Provider host reference](../reference/provider-host.md)
