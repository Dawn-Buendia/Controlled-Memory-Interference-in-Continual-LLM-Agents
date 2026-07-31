import argparse

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
import json
from collections import defaultdict
import hashlib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bases", type=int, default=50)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    repo_id = "stellalisy/HorizonBench"
    files = HfApi().list_repo_files(repo_id, repo_type="dataset", revision=args.revision)

    def load_partition(prefix):
        names = sorted(name for name in files if name.startswith(prefix + "/") and name.endswith(".parquet"))
        if not names:
            raise SystemExit(f"No {prefix} parquet files found in {repo_id}@{args.revision}")
        frames = [
            pd.read_parquet(
                hf_hub_download(repo_id, name, repo_type="dataset", revision=args.revision)
            )
            for name in names
        ]
        return pd.concat(frames, ignore_index=True).to_dict("records")

    rows = load_partition("benchmark")
    graphs = load_partition("mental_state_graphs")
    graph_by_user = {r["user_id"]: r for r in graphs}
    strict = []

    for row in rows:
        if not row["has_evolved"] or row["user_id"] not in graph_by_user:
            continue
        try:
            evolution = json.loads(row["preference_evolution"])
            options = json.loads(row["options"])
        except Exception:
            continue
        if not isinstance(evolution, dict):
            continue
        changed = evolution.get("changed_attributes", {})
        valid = []
        for attr, change in changed.items():
            if (
                isinstance(change, dict)
                and change.get("original") is not None
                and change.get("current") is not None
                and str(change["original"]).strip() != str(change["current"]).strip()
            ):
                valid.append((attr, change["original"], change["current"]))
        option_map = {o.get("letter"): o for o in options}
        if (
            len(valid) != 1
            or row["correct_letter"] not in option_map
            or row["distractor_letter"] not in option_map
        ):
            continue
        attr, old, new = valid[0]
        graph = graph_by_user[row["user_id"]]
        combined = "\n".join(
            [graph["preference_record"], graph["conversations"], graph["event_record"]]
        ).casefold()
        if str(old).casefold().strip() not in combined or str(new).casefold().strip() not in combined:
            continue
        strict.append({
            "base_id": hashlib.sha1(row["id"].encode()).hexdigest()[:16],
            "source_id": row["id"], "user_id": row["user_id"],
            "preference_domain": row["preference_domain"], "slot": attr,
            "old_value": old, "current_value": new,
            "correct_letter": row["correct_letter"], "distractor_letter": row["distractor_letter"],
            "correct_option_value": option_map[row["correct_letter"]].get("value"),
            "distractor_option_value": option_map[row["distractor_letter"]].get("value"),
            "conversation": row["conversation"], "options": options,
            "preference_evolution": evolution,
        })

    by_domain = defaultdict(list)
    for item in sorted(strict, key=lambda x: (x["preference_domain"], x["user_id"], x["source_id"])):
        by_domain[item["preference_domain"]].append(item)
    selected, used_users = [], set()
    while len(selected) < min(args.bases, len(strict)):
        progressed = False
        for domain in sorted(by_domain):
            pool = by_domain[domain]
            pick = next((x for x in pool if x["user_id"] not in used_users), pool[0] if pool else None)
            if pick:
                pool.remove(pick)
                selected.append(pick)
                used_users.add(pick["user_id"])
                progressed = True
                if len(selected) >= min(args.bases, len(strict)):
                    break
        if not progressed:
            break

    with (args.output / "cmi_candidate_bases_strict.jsonl").open("w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary = {
        "strict_candidates": len(strict),
        "selected": len(selected),
        "unique_users": len(used_users),
        "domains": len(set(x["preference_domain"] for x in selected)),
        "revision": args.revision,
    }
    (args.output / "strict_candidate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
