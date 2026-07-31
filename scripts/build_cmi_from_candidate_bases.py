#!/usr/bin/env python3
"""Rebuild a CMI dataset from the normalized candidate-base release schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_external_travel_isomorphic import write_dataset


REQUIRED = {"base_id", "group_id", "query", "current", "old", "domain"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = [
        json.loads(line)
        for line in args.candidates.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, candidate in enumerate(candidates):
        missing = sorted(REQUIRED - set(candidate))
        if missing:
            raise ValueError(f"candidate row {index} is missing fields: {missing}")
    write_dataset(args.name, candidates, args.output)


if __name__ == "__main__":
    main()
