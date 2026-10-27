# Working in this repository

Rules for humans and agents. Documentation rules are in [docs/AGENTS.md](docs/AGENTS.md).

1. Spec before tests, failing tests before code. A spec in `docs/specs/` needs the approver's OK; state lives in `docs/TASKS.md` and `docs/JOURNAL.md`.
2. The writer of a change never reviews it. Review and verification run in fresh contexts.
3. No Layr-Labs/d-inference source, tests or doc text in uli's own directories. Changes to d-inference exist only as patch files under `patches/d-inference/`. Changes to the MIT `mlx-swift-lm` fork live under `patches/mlx-swift-lm/` with upstream headers intact.
4. Branches are `owizdom/<slug>`. Commits are small and dependency-ordered: a module and its tests together, green in order.
5. A test run with zero tests or any skipped test fails.
6. Every claim cites a file and symbol or a live result. Measured numbers go in `docs/reports/`.
7. Run `make docs-check` before any commit that touches `docs/`.
