#!/usr/bin/env python3
"""Build a strict Travel-isomorphic dataset from audited PERMA transitions."""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_external_travel_isomorphic import digest, norm, write_dataset  # noqa: E402


def bases(audit: Path, limit: int):
    data = pd.read_csv(audit).fillna("")
    data = data[data.transition_type.eq("persistent_update")].copy()
    data["eligible"] = data.apply(
        lambda row: bool(norm(row.previous_value))
        and bool(norm(row.current_value))
        and norm(row.previous_value) != norm(row.current_value)
        and norm(row.current_value) in norm(row.user_memory_text)
        and len(norm(row.previous_value).split()) <= 12
        and len(norm(row.current_value).split()) <= 12,
        axis=1,
    )
    data = data[data.eligible].sort_values(["user_id", "slot", "date"])
    data = data.drop_duplicates(["user_id", "slot"], keep="first")
    selected = []
    grouped = {key: frame.to_dict("records") for key, frame in data.groupby("user_id", sort=True)}
    offset = 0
    while len(selected) < limit and any(offset < len(rows) for rows in grouped.values()):
        for user in sorted(grouped):
            if offset < len(grouped[user]) and len(selected) < limit:
                selected.append(grouped[user][offset])
        offset += 1
    output = []
    for row in selected:
        attribute = str(row["slot"]).split("::", 1)[-1]
        slot_slug = re.sub('[^a-z0-9]+', '_', attribute.casefold()).strip('_')
        identity = f"{row['user_id']}::{row['topic']}::{row['slot']}::{row['task_id']}"
        output.append({"base_id": f"{row['user_id']}__{slot_slug}__{digest(identity)[:10]}",
                       "group_id": row["user_id"], "query": f"What is the user's preference for {attribute}?",
                       "old": str(row["previous_value"]), "current": str(row["current_value"]),
                       "evidence": str(row["user_memory_text"]), "domain": "perma",
                       "source_task_id": str(row["task_id"]), "source_date": str(row["date"])})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bases", type=int, default=50)
    parser.add_argument("--name", default="perma")
    args = parser.parse_args()
    candidates = bases(args.audit, args.bases)
    write_dataset(args.name, candidates, args.output)
    semantic = {"requested_bases": args.bases, "selected_bases": len(candidates),
                "all_old_current_distinct": all(norm(x["old"]) != norm(x["current"]) for x in candidates),
                "all_current_explicit_in_source": all(norm(x["current"]) in norm(x["evidence"]) for x in candidates),
                "status": "eligible_for_manual_semantic_spot_check"}
    path = args.output / args.name / "semantic_source_audit.json"
    path.write_text(json.dumps(semantic, indent=2) + "\n")
    print(json.dumps(semantic))


if __name__ == "__main__":
    main()
