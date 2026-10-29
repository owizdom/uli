"""Converts the Banking77 files from prepare.py into chat-format job datasets.
Standard library only.

Usage: python3 -I demo/banking77/to_chat.py [--dir DIR]

Reads train.jsonl, heldout.jsonl and labels.json from DIR and writes train.chat.jsonl,
heldout.chat.jsonl and base-system.txt beside them.
"""
import argparse
import json
import os

DEFAULT_DIR = os.path.join("~", ".uli", "data", "banking77")

# Keep equal to A1Prompts.instruction in node/Sources/uli-bench/Support.swift; test_to_chat.py checks it.
INSTRUCTION = (
    "You are an intent classifier for a banking assistant. Classify the customer's message "
    "into one intent. Reply with the intent name only, exactly as written, and nothing else."
)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chat_row(row):
    return {
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": row["label"]},
        ]
    }


def write_chat(src, dst):
    rows = read_rows(src)
    with open(dst, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(chat_row(row), ensure_ascii=False) + "\n")


def base_system(labels):
    return INSTRUCTION + "\n\nIntents:\n" + "\n".join(f"- {label}" for label in labels)


def run(directory):
    directory = os.path.expanduser(directory)
    write_chat(os.path.join(directory, "train.jsonl"), os.path.join(directory, "train.chat.jsonl"))
    write_chat(os.path.join(directory, "heldout.jsonl"), os.path.join(directory, "heldout.chat.jsonl"))
    with open(os.path.join(directory, "labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    with open(os.path.join(directory, "base-system.txt"), "w", encoding="utf-8") as f:
        f.write(base_system(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", default=DEFAULT_DIR)
    run(parser.parse_args().dir)


if __name__ == "__main__":
    main()
