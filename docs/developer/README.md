# Developer guides

> Last updated: 2026-10-31

How to build, test and run uli.

- [Build the node](build.md): vendor checkouts, patches, `mlx.metallib`, `swift build`.
- [Test the node](test.md): `scripts/test-node.sh`, the three test targets, the tripwire.
- [Run the node](run-node.md): `uli-node serve`, `import-adapter`, options, a first request.
- [Run a measurement](measure.md): `uli-bench` runs, evidence bundles, reports.
- [Run the hub and the CLI](hub-and-cli.md): `uli hub`, `submit`, `watch`, `status`, `chat`, `cancel`, `eval`.
- [Run the research provider](run-provider.md): `bootstrap-provider.sh`, `DARKBLOOM_ULI_RESEARCH=1`, port 8000, how the hub drives it.
- Docs: `make docs-check`, described in the [documentation rules](../AGENTS.md).
