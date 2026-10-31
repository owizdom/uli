# Contributing to uli

uli is research code that trains LoRA adapters inside a live inference engine on Apple Silicon. Issues and pull requests are welcome. This page says what a change needs before it is merged.

## What you need

- An Apple Silicon Mac. Every measurement so far comes from a 16 GB M1 Pro. The base model, Qwen3.5-9B at 4 bits, is 6.09 GB of weights (spec 0001, decision D4).
- Xcode command line tools and Swift for `node/`, Go for `hub/`, Python 3 for the scripts and `demo/`.

## Build and test

```sh
scripts/bootstrap.sh        # clones the pinned engines into vendor/, applies patches/, builds mlx.metallib
scripts/test-node.sh        # node tests; fails if zero tests ran or any test was skipped
scripts/test-hub.sh         # hub tests, same rule
make docs-check             # documentation lint
```

A pull request is ready for review when all four pass on your machine. Paste the test counts into the pull request.

## How a change is made

1. Open an issue first for anything larger than a fix. Say what is wrong or missing and how you would test it.
2. Write the failing test before the code. A bug fix comes with a regression test that fails without it.
3. Keep pull requests small and about one thing.
4. Move the docs with the code. A change to behaviour updates the page under `docs/` that describes it, and a user-visible change adds a fragment under `changelog.d/`.
5. A number in the docs, the paper or the site cites the report or evidence bundle under `docs/reports/` it came from. Do not round or restate a measurement without its source.

Larger features follow the same steps uli was built with: a spec in `docs/specs/` or a design in `docs/design/`, agreed in an issue, before code.

## Code that is not uli's

- Changes to `mlx-swift-lm`, the MIT-licensed engine uli builds on, live only as patch files in `patches/mlx-swift-lm/`. Keep upstream copyright headers intact.
- Layr-Labs/d-inference, Darkbloom's provider, is under the Darkbloom License Agreement, not MIT. Never copy its source, tests or docs into uli. Research patches to it live only in `patches/d-inference/`, with its licence beside them, and are offered upstream; see [patches/README.md](patches/README.md).

## Licence

uli is under the [MIT License](LICENSE). By opening a pull request you agree that your contribution is licensed under it too.
