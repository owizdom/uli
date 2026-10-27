"""Fixed Banking77 data for acceptance test A1. Standard library only.

Usage: python3 -I demo/banking77/prepare.py [--out DIR]
"""
import argparse
import csv
import hashlib
import json
import os
import random
import urllib.request

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BASE_URL = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data/"
EXPECTED = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
SEED = 0
N_TRAIN = 2000
N_HELDOUT = 500
DEFAULT_OUT = os.path.join("~", ".uli", "data", "banking77")


class HashMismatch(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path, expected):
    got = sha256_file(path)
    if got != expected:
        raise HashMismatch(f"{path}: sha256 {got}, expected {expected}")


def read_rows(path):
    """Return [(text, category)] in file order. Text is stripped."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != ["text", "category"]:
            raise ValueError(f"{path}: unexpected header")
        return [(text.strip(), category) for text, category in reader]


def label_order(names):
    """Sorted case-insensitively, the canonical PolyAI order."""
    return sorted(set(names), key=lambda s: (s.lower(), s))


def allocation(n, num_labels):
    """floor(n / labels) each; the remainder goes to the lowest ids."""
    base, extra = divmod(n, num_labels)
    return [base + (1 if i < extra else 0) for i in range(num_labels)]


def sample(rows, label_ids, n, rng):
    """Stratified sample without replacement. Returns [(label_id, source_row)] sorted."""
    by_label = [[] for _ in label_ids]
    for index, (_, category) in enumerate(rows):
        by_label[label_ids[category]].append(index)
    picked = []
    for label_id, k in enumerate(allocation(n, len(label_ids))):
        if k > len(by_label[label_id]):
            raise ValueError(f"label {label_id} has {len(by_label[label_id])} rows, need {k}")
        picked += [(label_id, i) for i in rng.sample(by_label[label_id], k)]
    return sorted(picked)


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_jsonl(path, rows, picked, labels):
    lines = []
    for label_id, source_row in picked:
        obj = {"text": rows[source_row][0], "label": labels[label_id],
               "label_id": label_id, "source_row": source_row}
        lines.append(json.dumps(obj, ensure_ascii=False, sort_keys=True))
    write_text(path, "".join(line + "\n" for line in lines))


def counts_by_label(picked, labels):
    counts = {name: 0 for name in labels}
    for label_id, _ in picked:
        counts[labels[label_id]] += 1
    return counts


def prepare(train_path, test_path, out, expected, n_train=N_TRAIN, n_heldout=N_HELDOUT):
    """Verify inputs, sample, and write all outputs to out."""
    paths = {"train.csv": train_path, "test.csv": test_path}
    for name, path in paths.items():
        verify_sha256(path, expected[name])
    train = read_rows(train_path)
    test = read_rows(test_path)
    labels = label_order(c for _, c in train)
    if set(c for _, c in test) != set(labels):
        raise ValueError("train and test label sets differ")
    label_ids = {name: i for i, name in enumerate(labels)}
    rng = random.Random(SEED)
    train_pick = sample(train, label_ids, n_train, rng)
    heldout_pick = sample(test, label_ids, n_heldout, rng)

    os.makedirs(out, exist_ok=True)
    write_jsonl(os.path.join(out, "train.jsonl"), train, train_pick, labels)
    write_jsonl(os.path.join(out, "heldout.jsonl"), test, heldout_pick, labels)
    write_text(os.path.join(out, "labels.json"), json.dumps(labels, indent=2) + "\n")
    manifest = {
        "source": "https://github.com/PolyAI-LDN/task-specific-datasets",
        "source_commit": COMMIT,
        "seed": SEED,
        "inputs": {name: {"sha256": expected[name]} for name in paths},
        "counts": {"train": counts_by_label(train_pick, labels),
                   "heldout": counts_by_label(heldout_pick, labels)},
        "outputs": {name: {"sha256": sha256_file(os.path.join(out, name))}
                    for name in ["train.jsonl", "heldout.jsonl", "labels.json"]},
    }
    write_text(os.path.join(out, "manifest.json"), json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def download(name, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, name)
    req = urllib.request.Request(BASE_URL + name, headers={"User-Agent": "uli-prepare"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as f:
        f.write(resp.read())
    return dest


def run(out, cache_dir=None):
    out = os.path.expanduser(out)
    cache_dir = cache_dir or os.path.join(out, "raw")
    train = download("train.csv", cache_dir)
    test = download("test.csv", cache_dir)
    return prepare(train, test, out, EXPECTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    manifest = run(args.out)
    for split in ("train", "heldout"):
        print(split, sum(manifest["counts"][split].values()), "rows")


if __name__ == "__main__":
    main()
