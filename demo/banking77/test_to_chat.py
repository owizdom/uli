import json
import os
import re
import tempfile
import unittest

import to_chat

SUPPORT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "node", "Sources", "uli-bench", "Support.swift"
)


def write_lines(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def make_rows(prefix, labels):
    return [
        {"text": f"{prefix} query {i}", "label": label, "label_id": i, "source_row": 10 + i}
        for i, label in enumerate(labels)
    ]


def swift_instruction():
    with open(SUPPORT, encoding="utf-8") as f:
        text = f.read()
    start = text.index("static let instruction")
    statement = text[start:].split("\n\n", 1)[0]
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', statement)
    return "".join(parts)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.labels = ["lost_card", "Card_arrival", "refund?"]
        self.train = make_rows("train", ["refund?", "lost_card", "Card_arrival"])
        self.heldout = make_rows("held", ["Card_arrival", "refund?", "lost_card"])
        write_lines(os.path.join(self.dir, "train.jsonl"), self.train)
        write_lines(os.path.join(self.dir, "heldout.jsonl"), self.heldout)
        with open(os.path.join(self.dir, "labels.json"), "w", encoding="utf-8") as f:
            json.dump(self.labels, f)


class DC1(Fixture):
    def test_rows_in_file_order_with_instruction_user_assistant(self):
        to_chat.run(self.dir)
        for name, rows in (("train.chat.jsonl", self.train), ("heldout.chat.jsonl", self.heldout)):
            got = read_lines(os.path.join(self.dir, name))
            self.assertEqual(len(got), 3)
            for row, src in zip(got, rows):
                self.assertEqual(
                    row,
                    {
                        "messages": [
                            {"role": "system", "content": to_chat.INSTRUCTION},
                            {"role": "user", "content": src["text"]},
                            {"role": "assistant", "content": src["label"]},
                        ]
                    },
                )


class DC2(unittest.TestCase):
    def test_instruction_equals_the_swift_literal(self):
        self.assertEqual(to_chat.INSTRUCTION, swift_instruction())
        self.assertTrue(to_chat.INSTRUCTION.startswith("You are an intent classifier"))


class DC3(Fixture):
    def test_base_system_lists_labels_in_file_order(self):
        to_chat.run(self.dir)
        with open(os.path.join(self.dir, "base-system.txt"), encoding="utf-8") as f:
            got = f.read()
        want = (
            to_chat.INSTRUCTION
            + "\n\nIntents:\n"
            + "\n".join(["- lost_card", "- Card_arrival", "- refund?"])
        )
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
