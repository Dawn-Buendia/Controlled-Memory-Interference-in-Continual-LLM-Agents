#!/usr/bin/env python3
"""Prepare deterministic evidence candidates for LongMemEval old-value extraction."""

import argparse
import csv
import json
import re
from pathlib import Path


STOP = {"what", "when", "where", "which", "who", "how", "did", "does", "was", "were", "the", "a", "an",
        "i", "my", "me", "to", "of", "in", "on", "for", "with", "after", "before", "have", "has"}


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text).casefold())) - STOP


def sentence_candidates(query, text, count=3):
    query_tokens = tokens(query)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    ranked = sorted(enumerate(sentences), key=lambda item: (-len(tokens(item[1]) & query_tokens), item[0]))
    return [sentence for _, sentence in ranked[:count]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bases = [json.loads(line) for line in args.bases.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["base_id", "query", "current_value", "old_session", "candidate_sentence_1", "candidate_sentence_2",
              "candidate_sentence_3", "extracted_old_value", "extraction_status", "review_note"]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in bases:
            candidates = sentence_candidates(row["query"], row["old"])
            writer.writerow({"base_id": row["base_id"], "query": row["query"], "current_value": row["current"],
                             "old_session": row["old"], **{f"candidate_sentence_{i + 1}": value for i, value in enumerate(candidates)},
                             "extracted_old_value": "", "extraction_status": "unresolved", "review_note": ""})
    print(json.dumps({"rows": len(bases), "resolved": 0, "unresolved": len(bases),
                      "status": "requires blind structured extraction or manual review"}))


if __name__ == "__main__":
    main()
