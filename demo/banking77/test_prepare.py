import csv
import hashlib
import json
import os
import tempfile
import unittest

import prepare


def write_fake_csv(path, labels, per_label, prefix):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "category"])
        for label in labels:
            for i in range(per_label):
                text = f"  {prefix} {label} {i}\nsecond line " if i == 0 else f"{prefix} {label} {i}"
                w.writerow([text, label])


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fake_labels():
    names = [f"label_{i:02d}" for i in range(75)]
    return names + ["Refund_not_showing_up", "reverted_card_payment?"]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.train = os.path.join(self.dir, "train.csv")
        self.test = os.path.join(self.dir, "test.csv")
        write_fake_csv(self.train, fake_labels(), 30, "tr")
        write_fake_csv(self.test, fake_labels(), 10, "te")
        self.hashes = {"train.csv": sha(self.train), "test.csv": sha(self.test)}

    def run_prepare(self, name):
        out = os.path.join(self.dir, name)
        prepare.prepare(self.train, self.test, out, self.hashes, n_train=770, n_heldout=154)
        return out


class AllocationTest(unittest.TestCase):
    def test_train_allocation(self):
        counts = prepare.allocation(2000, 77)
        self.assertEqual(len(counts), 77)
        self.assertEqual(sum(counts), 2000)
        self.assertEqual(counts[:75], [26] * 75)
        self.assertEqual(counts[75:], [25, 25])

    def test_heldout_allocation(self):
        counts = prepare.allocation(500, 77)
        self.assertEqual(sum(counts), 500)
        self.assertEqual(counts[:38], [7] * 38)
        self.assertEqual(counts[38:], [6] * 39)


class LabelOrderTest(unittest.TestCase):
    def test_case_insensitive_order(self):
        names = ["reverted_card_payment?", "Refund_not_showing_up", "refund_not", "zeta", "Alpha", "beta"]
        got = prepare.label_order(names)
        self.assertEqual(got, ["Alpha", "beta", "refund_not", "Refund_not_showing_up", "reverted_card_payment?", "zeta"])
        self.assertNotEqual(got, sorted(names))

    def test_special_names_between_neighbours(self):
        got = prepare.label_order(fake_labels())
        self.assertEqual(len(got), 77)
        self.assertLess(got.index("Refund_not_showing_up"), got.index("reverted_card_payment?"))
        self.assertEqual(got[-2:], ["Refund_not_showing_up", "reverted_card_payment?"])


class ReadRowsTest(Fixture):
    def test_embedded_newline_and_strip(self):
        rows = prepare.read_rows(self.train)
        self.assertEqual(len(rows), 77 * 30)
        text, _ = rows[0]
        self.assertEqual(text, text.strip())
        self.assertIn("\nsecond line", text)


class VerifyTest(Fixture):
    def test_wrong_hash_refused(self):
        with self.assertRaises(prepare.HashMismatch):
            prepare.verify_sha256(self.train, "0" * 64)

    def test_prepare_refuses_and_writes_nothing(self):
        out = os.path.join(self.dir, "out")
        bad = {"train.csv": "0" * 64, "test.csv": self.hashes["test.csv"]}
        with self.assertRaises(prepare.HashMismatch):
            prepare.prepare(self.train, self.test, out, bad, n_train=770, n_heldout=154)
        self.assertFalse(os.path.exists(os.path.join(out, "train.jsonl")))

    def test_good_hash_accepted(self):
        prepare.verify_sha256(self.train, self.hashes["train.csv"])


class PipelineTest(Fixture):
    def test_deterministic(self):
        a = self.run_prepare("a")
        b = self.run_prepare("b")
        for name in ["train.jsonl", "heldout.jsonl", "labels.json", "manifest.json"]:
            with open(os.path.join(a, name), "rb") as fa, open(os.path.join(b, name), "rb") as fb:
                self.assertEqual(fa.read(), fb.read(), name)

    def test_outputs(self):
        out = self.run_prepare("o")
        labels = load(os.path.join(out, "labels.json"))
        self.assertEqual(len(labels), 77)
        for name, n in [("train.jsonl", 770), ("heldout.jsonl", 154)]:
            rows = load_lines(os.path.join(out, name))
            self.assertEqual(len(rows), n)
            for r in rows:
                self.assertEqual(sorted(r), ["label", "label_id", "source_row", "text"])
                self.assertIn(r["label"], labels)
                self.assertEqual(labels[r["label_id"]], r["label"])
            keys = [(r["label_id"], r["source_row"]) for r in rows]
            self.assertEqual(keys, sorted(keys))
            self.assertEqual(len(set(keys)), n)

    def test_no_heldout_in_train(self):
        out = self.run_prepare("o")
        tr = {r["text"] for r in load_lines(os.path.join(out, "train.jsonl"))}
        he = {r["text"] for r in load_lines(os.path.join(out, "heldout.jsonl"))}
        self.assertFalse(tr & he)

    def test_manifest(self):
        out = self.run_prepare("o")
        m = load(os.path.join(out, "manifest.json"))
        self.assertEqual(m["seed"], 0)
        self.assertEqual(m["inputs"]["train.csv"]["sha256"], self.hashes["train.csv"])
        self.assertEqual(m["outputs"]["train.jsonl"]["sha256"], sha(os.path.join(out, "train.jsonl")))
        self.assertEqual(sum(m["counts"]["train"].values()), 770)
        self.assertEqual(sum(m["counts"]["heldout"].values()), 154)


class IntegrationTest(unittest.TestCase):
    """Full pipeline against the real files. Needs the network; fails without it."""

    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            prepare.run(out, cache_dir=os.path.join(d, "raw"))
            m = load(os.path.join(out, "manifest.json"))
            self.assertEqual(sum(m["counts"]["train"].values()), 2000)
            self.assertEqual(sum(m["counts"]["heldout"].values()), 500)
            self.assertEqual(len(load(os.path.join(out, "labels.json"))), 77)
            labels = load(os.path.join(out, "labels.json"))
            self.assertEqual(labels, sorted(labels, key=str.lower))
            self.assertNotEqual(labels, sorted(labels))
            self.assertIn("Refund_not_showing_up", labels)
            self.assertIn("reverted_card_payment?", labels)


if __name__ == "__main__":
    unittest.main()
