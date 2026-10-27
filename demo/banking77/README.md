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

The prompt format A1 uses is not decided here.
