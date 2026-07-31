#!/usr/bin/env python3
"""Build HorizonBench data with the frozen Travel-isomorphic CMI protocol."""

from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_external_travel_isomorphic import write_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = [json.loads(line) for line in args.candidates.read_text(encoding="utf-8").splitlines() if line.strip()]
    bases = []
    for item in candidates:
        domain = item["preference_domain"].replace("_", " ")
        slot = item["slot"].replace("_", " ")
        bases.append({
            "base_id": item["base_id"],
            "group_id": item["user_id"],
            # Keep the query role-neutral: temporal validity must come from memory content,
            # not lexical overlap with "current" or "persistent" template markers.
            "query": f"What is this user's {slot} preference in the {domain} domain?",
            "current": str(item["current_value"]),
            "old": str(item["old_value"]),
            "evidence": f"The current {slot} preference is {item['current_value']}.",
            "domain": "horizonbench",
            "source_id": item["source_id"],
            "preference_domain": item["preference_domain"],
            "slot": item["slot"],
        })
    write_dataset("horizonbench", bases, args.output)


if __name__ == "__main__":
    main()
