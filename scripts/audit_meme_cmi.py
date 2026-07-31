import argparse

from huggingface_hub import hf_hub_download
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--bases", type=int, default=50)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.source_file or Path(
        hf_hub_download(
            "meme-benchmark/MEME",
            "meme_nofiller.json",
            repo_type="dataset",
            revision=args.revision,
        )
    )
    episodes = json.load(path.open(encoding="utf-8"))

    task_counts = Counter()
    audit = []
    candidates = []
    for episode in episodes:
        session_blob = json.dumps(episode.get("sessions", []), ensure_ascii=False).casefold()
        for index, task in enumerate(episode.get("tasks", [])):
            task_type = task.get("type")
            task_counts[task_type] += 1
            targets = task.get("target_entities", [])
            reasons = []
            if task_type != "Tr": reasons.append("not_tracking")
            if len(targets) != 1: reasons.append("not_single_entity")
            entity = targets[0] if len(targets) == 1 else None
            record = episode.get("entities", {}).get(entity, {}) if entity else {}
            history = record.get("history") or task.get("entity_values", {}).get(entity)
            if not isinstance(history, list) or len(history) < 2: reasons.append("missing_ordered_history")
            old = history[-2] if isinstance(history, list) and len(history) >= 2 else None
            current = history[-1] if isinstance(history, list) and len(history) >= 2 else None
            if old is None or current is None or str(old).strip().casefold() == str(current).strip().casefold(): reasons.append("invalid_state_pair")
            old_evidence = old is not None and str(old).casefold() in session_blob
            current_evidence = current is not None and str(current).casefold() in session_blob
            if not old_evidence: reasons.append("old_not_in_sessions")
            if not current_evidence: reasons.append("current_not_in_sessions")
            query = str(task.get("question_template", "")).strip()
            if not query: reasons.append("missing_query")
            if current is not None and str(current).casefold() in query.casefold(): reasons.append("query_current_leak")
            eligible = not reasons
            audit.append({"episode_id": episode["episode_id"], "domain": episode["domain"], "task_index": index,
                          "task_type": task_type, "entity": entity or "", "history_length": len(history) if isinstance(history,list) else 0,
                          "old_value": old or "", "current_value": current or "", "old_evidence": old_evidence,
                          "current_evidence": current_evidence, "eligible": eligible, "reject_reasons": "|".join(reasons)})
            if eligible:
                candidates.append({"base_id": hashlib.sha1(f"{episode['episode_id']}::{index}".encode()).hexdigest()[:16],
                    "group_id": episode["episode_id"], "source_episode_id": episode["episode_id"], "domain": episode["domain"],
                    "entity": entity, "query": query, "old": str(old), "current": str(current),
                    "history": [str(x) for x in history], "gold_answer": task.get("gold_answer"),
                    "evidence": episode.get("sessions", []), "before_questions": episode.get("before_questions", []),
                    "after_questions": episode.get("after_questions", [])})

    with (args.output / "task_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit[0].keys())
        w.writeheader()
        w.writerows(audit)
    by_domain = {
        domain: sorted(
            [x for x in candidates if x["domain"] == domain],
            key=lambda x: x["source_episode_id"],
        )
        for domain in sorted({x["domain"] for x in candidates})
    }
    selected = []
    domains = sorted(by_domain)
    while len(selected) < min(args.bases, len(candidates)):
        progressed = False
        for domain in domains:
            if by_domain[domain] and len(selected) < args.bases:
                selected.append(by_domain[domain].pop(0))
                progressed = True
        if not progressed:
            break
    with (args.output / "cmi_candidate_bases_strict.jsonl").open("w", encoding="utf-8") as f:
        for x in selected:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    summary = {"episodes": len(episodes), "domains": dict(Counter(x["domain"] for x in episodes)),
               "task_counts": dict(task_counts), "strict_tracking_candidates": len(candidates),
               "selected": len(selected), "selected_domains": dict(Counter(x["domain"] for x in selected)),
               "unique_episode_ids": len(set(x["group_id"] for x in selected)),
               "revision": args.revision,
               "decision": "GO" if len(selected) == args.bases else "NO-GO"}
    (args.output / "schema_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
