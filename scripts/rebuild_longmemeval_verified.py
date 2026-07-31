#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_external_travel_isomorphic import write_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bases", type=Path, required=True)
    parser.add_argument("--extractions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bases = {row["base_id"]: row for row in (json.loads(line) for line in args.bases.read_text(encoding="utf-8").splitlines() if line.strip())}
    extracted = list(csv.DictReader(args.extractions.open(encoding="utf-8")))
    accepted, rejected = [], []
    for row in extracted:
        if str(row["accepted"]).casefold() == "true":
            base = bases[row["base_id"]]
            base["old"] = row["old_value"]
            base["old_evidence_quote"] = row["evidence_quote"]
            base["old_extraction_confidence"] = float(row["confidence"])
            base["domain"] = "longmemeval_verified"
            accepted.append(base)
        else:
            rejected.append(row)
    write_dataset("longmemeval_verified", accepted, args.output)
    directory = args.output / "longmemeval_verified"
    with (directory / "rejected_old_value_extractions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(extracted[0])); writer.writeheader(); writer.writerows(rejected)
    report = {"source_candidates": len(extracted), "accepted_bases": len(accepted), "rejected_bases": len(rejected),
              "extraction_model": "deepseek-v4-pro", "selection_used_gold_current_only_for_exclusion": True}
    (directory / "semantic_extraction_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
