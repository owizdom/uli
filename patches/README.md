# Upstream patches

Changes uli makes to code it does not own live here as patch files, apart from uli's own code, so a reviewer can see exactly what is uli's and what is upstream's.

| Directory | Upstream | License | Base commit | How patches are made | Where they may run |
|---|---|---|---|---|---|
| `mlx-swift-lm/` | Layr-Labs/mlx-swift-lm | MIT | `aee6ebb6` | Commits on a private mirror branch from the base, exported with `git format-patch` | Anywhere, including the uli node |
| `d-inference/` | Layr-Labs/d-inference | Darkbloom License Agreement | `bab16fe8a` | Patch files against the base, with the Darkbloom `LICENSE` copied beside the first patch | Only a local checkout, for research, and as contributions offered upstream. Never in the uli product path |

The Darkbloom License Agreement limits derivative works of d-inference to the Darkbloom platform (section 1), permits academic and security research and contributions (section 2), and bars competing hosted services (section 3). Spec 0001 section 4.7 records the rules uli follows; see [docs/specs/0001-uli-v1.md](../docs/specs/0001-uli-v1.md).

No patches exist yet. The goal for M0 is zero `mlx-swift-lm` patches.
