#!/usr/bin/env python3
"""Build MEME Tracking data with the frozen Travel-isomorphic CMI protocol."""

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
        entity = item["entity"].replace("_", " ")
        bases.append({
            "base_id": item["base_id"], "group_id": item["group_id"],
            "query": f"What is the user's {entity}?",
            "current": item["current"], "old": item["old"],
            "evidence": f"The user's {entity} is {item['current']}.",
            "domain": f"meme_{item['domain']}", "source_episode_id": item["source_episode_id"],
            "entity": item["entity"], "source_history": item["history"],
        })
    write_dataset("meme_tracking", bases, args.output)


if __name__ == "__main__":
    main()
