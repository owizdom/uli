# Adapter file format

> Last updated: 2026-10-29

What an adapter looks like on disk in the node's store and in the `LoRAContainer` export. For people writing or reading adapter files, and for tools that import them.

## Store layout

The store is one directory, passed to `AdapterStore.init`. Each adapter is a subdirectory named by its id.

| Item | Rule | Code |
|---|---|---|
| Adapter id | Matches `^[a-z0-9][a-z0-9._-]{0,63}$`; anything else throws `ULIError.invalidAdapterID` before any path is built | `node/Sources/ULINode/AdapterStore.swift` (`AdapterStore.validate`) |
| Weights file | `adapter.safetensors` | `AdapterStore.weightsName` |
| Sidecar file | `adapter.json` | `AdapterStore.sidecarName` |
| Stored adapters | Subdirectories that hold an `adapter.json` | `AdapterStore.storedIDs` |

## Weights file

The weights file is the file `AdapterBank.save` writes (`node/Sources/ULINode/AdapterBank.swift`, `save`).

| Property | Value | Code |
|---|---|---|
| Keys | `layers.<i>.<target>.lora_a` and `.lora_b`, where i is the decoder layer index and target is in the sidecar's `targets` | `AdapterBank.validate` |
| `lora_a` shape | `[input dims, rank]` | `AdapterBank.validate` |
| `lora_b` shape | `[rank, output dims]` | `AdapterBank.validate` |
| Key set | Exactly the wrapped sites for the targets; no extra and no missing key | `AdapterBank.validate` |
| Dtype | Every array float32 | `AdapterBank.validate` |
| Values | Every value finite | `AdapterBank.validate` |

## Sidecar fields

`adapter.json` is a JSON object written by `AdapterStore.importFile`.

| Field | Type and value | Checked on load |
|---|---|---|
| `format` | `"uli-adapter"` | Yes |
| `version` | `1` | Yes |
| `id` | The directory name | Yes |
| `rank` | Integer; 8 for v1 | Used for the shape check |
| `scale` | Number; 10.0 for v1 | Used as the low-rank scale |
| `targets` | The target keys; `AdapterConfig.v1Targets` for v1 | Used for the key set |
| `dtype` | `"float32"` | Yes |
| `base` | Object with `artifact`, `revision`, `weightHash` | Must equal the resident `BaseIdentity` |
| `sha256` | Hex SHA-256 of `adapter.safetensors` | Yes |
| `bytes` | Size of `adapter.safetensors` | Yes |
| `origin` | `"local"` or `"hub"` | Decides disk eviction |
| `createdAt` | RFC 3339 time | No |

## Load checks

`AdapterStore.acquire` runs these in order. Each failure throws `ULIError.adapterFile` whose message names the check.

| Order | Check | Message names |
|---|---|---|
| 1 | Sidecar parses; `format`, `version`, `id`, `dtype`, `origin` are valid | the field |
| 2 | The weights file is readable; its SHA-256 and byte count equal the sidecar | `sha256` |
| 3 | `base` equals the store's `BaseIdentity` | `base` |
| 4 | Key set equals the wrapped sites | `key set` |
| 5 | Each array has the shape the sidecar's rank implies | `shape` |
| 6 | Every array is `float32` | `dtype` |
| 7 | Every value is finite | `finite` |

`AdapterStore.importFile` runs checks 4 to 7 on the source file before it copies anything, and computes `sha256` and `bytes` itself. An M0 file with no sidecar imports through that method.

## Limits

| Limit | Default | Behaviour | Code |
|---|---|---|---|
| `maxResident` | 4 | The least recently released unpinned adapter leaves memory; none unpinned throws `ULIError.adapterCacheFull` | `AdapterStore.acquire` |
| `maxDiskBytes` | 4 GiB | Counts weights files. Least recently used `"hub"` adapters are removed to fit; `"local"` adapters are never removed, and an import that cannot fit throws `ULIError.adapterStoreFull` | `AdapterStore.makeRoom` |

## LoRAContainer export

`AdapterStore.exportLoRAContainer` writes the layout `LoRAContainer.from(directory:)` reads (`vendor/mlx-swift-lm/Libraries/MLXLMCommon/Adapters/LoRA/LoRAContainer.swift`).

| File | Contents |
|---|---|
| `adapter_config.json` | `num_layers` (the decoder layer count), `fine_tune_type` `"lora"`, and `lora_parameters` with `rank`, `scale`, `dropout` 0.0 and `keys` (the sidecar's targets) |
| `adapters.safetensors` | The same arrays, each keyed by the wrapped layer's `namedModules()` path from the model root plus `.lora_a` or `.lora_b` (`AdapterBank.exportLayout`) |

## Related

- [Adapter layer and bank](../architecture/adapter-layer.md)
- [Design 0004: M1 adapter serving](../design/0004-m1-adapter-serving-on-enginev2.md)
