# Commit map, 2026-10-28

> Last updated: 2026-10-28

On 2026-10-28 the 42 commits on `main` after `1b2e2ce` were rewritten to
remove a co-author trailer from their messages. Every tree is unchanged, so
each new commit holds exactly the files of the old one. Frozen reports, the
journal log and evidence bundles cite the old hashes; this table resolves
them. The old commits remain in the local backup branch
`backup/pre-strip-562da16`.

| Old | New | Subject |
|---|---|---|
| `c6b2494d` | `60923f0b` | docs: lock a1 threshold at +15 before the 2-epoch result |
| `89cd5834` | `9619efb0` | docs: design 0002 amendment for system-wide samples, wave 7 tasks f8 and 7d |
| `a6baf1e7` | `1200188a` | node: failing tests for system-wide sample fields (design 0002 amendments 4 to 7) |
| `6770f451` | `9c54b9ee` | docs: a2 report after the head fix, evidence bundle |
| `6753bd6d` | `cb4aebea` | docs: m0 before m1 decision, design 0003 amendments 13 to 15 (sublayer pieces, piece timing), wave 8 |
| `f1f863b3` | `7418aaa3` | node: system-wide sample fields and system summary (design 0002 amendments 4 to 7) |
| `be639df4` | `f7424e50` | bench: system summary per a2 arm and over the a1 run |
| `d9d27fb1` | `7115d7a9` | docs: measure page names the system sample fields |
| `a421bd69` | `806c0e45` | Merge branch 'main' into owizdom/f9-sublayer-pieces |
| `708aeab5` | `8ecc5731` | node: failing tests for sublayer pieces and piece timing (design 0003 amendments 13 to 15) |
| `13a3cea6` | `ae784faf` | docs: journal, the job darkbloom cannot take yet |
| `de504ea8` | `8cc67eaf` | patches: 0002 adds sublayers to the layerwise protocol (design 0003 amendment 13) |
| `1e84f57c` | `134b8f55` | node: sublayer pieces and piece timing (design 0003 amendments 13 to 15) |
| `4eff8d38` | `d960420b` | bench: piece events in a2 candidate arms |
| `33bf9257` | `80c31983` | docs: trainer page and glossary for sublayer pieces |
| `739441c3` | `4f46ecda` | docs: a1 tuning round 1 report (+12.4, fail), evidence, readme and journal |
| `56fdb4aa` | `c1906e09` | bench: a1 summary lists every wrong completion (design 0002 amendment 8) |
| `8a4c63e1` | `0155b5db` | measure: arm system window counts swap-outs from the sample before the arm, through the drain (review r1) |
| `eb4218cd` | `9ab73f4f` | node: split a literal expectation the type checker timed out on |
| `91b5871d` | `008496fb` | docs: measure page states the arm swap-out window at the sampling grain |
| `7db5afde` | `e9b8e32e` | merge f8: system-wide samples, per-arm system summary, a1 misses (design 0002 amendments 4 to 8) |
| `bc097063` | `adebb619` | node: label every piece of every micro-step, including a lone update (review f9-r1) |
| `7564ff74` | `8dc06769` | merge f9: sublayer pieces and piece timing (design 0003 amendments 13 to 15) |
| `91862668` | `a6bb9887` | docs: journal, f8 and f9 merged with their review rounds, 8b folded into a2 |
| `be94de67` | `45763e88` | docs: journal, a1 tuning round 2 registered before it runs (3 epochs, local) |
| `281fdbc5` | `e62f2446` | docs: journal, a1 round 2 re-registered before running (3 epochs, decay in epoch 3), the checks behind it |
| `e42ddbb3` | `d3a6c0b4` | node: failing tests for learning-rate decay over the last epochs (f10) |
| `1882da26` | `1d8e34ad` | docs: prior-art survey (llmstation, deltaserve, local), journal |
| `fd65ff3e` | `ca6511c3` | papers: related work updated from the prior-art survey |
| `37f5bd39` | `7b931189` | papers: readme updated |
| `0e2770ad` | `281fb1d8` | node: learning rate decays linearly over the last epochs (f10) |
| `e102e863` | `69eb0d10` | bench: --decay-epochs, lr per update in events, a1 saves the trained adapter |
| `4142f748` | `59864159` | docs: trainer and measure pages for the decay and the saved adapter |
| `122caf85` | `c13febb5` | docs: a2 report with sublayer pieces, evidence, readme and journal |
| `720936f4` | `73897db3` | merge f10: learning-rate decay over the last epochs, adapter saved after a1 |
| `2ac7bfcb` | `2cd5cbba` | docs: tasks and journal, f10 merged |
| `a427c49c` | `4b11c5eb` | docs: a1 round 2 passes, +17.4 against the locked +15; evidence, readme, tasks and journal |
| `df444b2b` | `6540766a` | docs: design 0003 amendments 16 to 22, time-chunked gated-delta backward, approved |
| `b0db4330` | `8a85745a` | docs: a2 passes on a quiet machine, longest piece p99 0.136 s; evidence, readme, tasks and journal |
| `19441ab5` | `a516eef9` | docs: park f11, repeat a2 before closing m0 (approver decisions) |
| `cbf9c719` | `4bfeafb4` | docs: a2 quiet-machine repeat passes; real-model a3 and a5 tests pass at 19441ab |
| `562da16d` | `05dfcecf` | docs: m0 close, every m0 acceptance test passes; a3 evidence at cbf9c71 |
