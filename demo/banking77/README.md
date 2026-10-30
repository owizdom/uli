# Banking77 data for test A1

`prepare.py` builds the fixed training and held-out sets that acceptance test A1 uses. Python 3 standard library only.

```
python3 -I demo/banking77/prepare.py [--out DIR]
```

It downloads `train.csv` and `test.csv` from PolyAI `task-specific-datasets` at commit `57ec275d`, checks their sha256 and stops on a mismatch. It then draws a stratified sample with `random.Random(0)`: 2,000 rows from train and 500 from test. Each label gets floor(N/77) rows and the remainder goes to the lowest label ids. Label ids follow the 77 category names sorted case-insensitively.

Outputs go to `~/.uli/data/banking77/` by default, outside the repo, because the data is not ours to commit:

- `train.jsonl`, `heldout.jsonl`: one object per line with `text`, `label`, `label_id`, `source_row` (0-based data row in the source CSV)
- `labels.json`: names in id order
- `manifest.json`: source commit, input and output sha256, seed, counts per label
- `raw/`: the downloaded CSVs

Two runs give byte-identical outputs.

Tests: `python3 -I -m unittest discover -s demo/banking77 -v`. One integration test downloads the real files and fails when offline.

License: Banking77 is CC BY 4.0, PolyAI. Cite Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", arXiv 2003.04807.

## Chat format for hub jobs

`to_chat.py` turns the files above into the chat rows `uli submit` takes. Python 3 standard library only.

```
python3 -I demo/banking77/to_chat.py [--dir DIR]
```

It reads `train.jsonl`, `heldout.jsonl` and `labels.json` from DIR (default `~/.uli/data/banking77/`) and writes beside them:

- `train.chat.jsonl`, `heldout.chat.jsonl`: one `{"messages": [...]}` object per row in source order, with A1's instruction as the system message, `text` as the user message and `label` as the assistant message
- `base-system.txt`: the instruction, a blank line, `Intents:`, then `- <label>` per label in `labels.json` order. It is the base model's system message for the comparison in test A8

The instruction text is the one in `A1Prompts.instruction` (`node/Sources/uli-bench/Support.swift`); `test_to_chat.py` reads that file and fails if the two differ.

## End-to-end run

`demo/e2e.sh` runs these files through the hub, a node and the `uli` CLI for tests A7 and A8, and `demo/e2e.sh --smoke` runs the short version first. See [Run the hub and the uli CLI](../../docs/developer/hub-and-cli.md).
