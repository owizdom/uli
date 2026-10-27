# Architecture

> Last updated: 2026-10-27

Explanations of built mechanisms: context, mechanism, invariants, failure
modes, code map. A page lands here when its code lands; planned mechanisms are
in [spec 0001](../specs/0001-uli-v1.md).

- [Adapter layer and bank](adapter-layer.md): many adapters on one resident base, one chosen per forward pass.
- [Scheduler](scheduler.md): one loop that serves requests first and trains in the gaps.
