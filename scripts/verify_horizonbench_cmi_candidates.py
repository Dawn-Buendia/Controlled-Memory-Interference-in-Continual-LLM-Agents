from datasets import load_dataset
from pathlib import Path
import csv
import json

ROOT = Path("analysis/cmi_horizonbench_schema_audit")
graphs = load_dataset("stellalisy/HorizonBench", "mental_state_graphs", split="test")
graph_by_user = {r["user_id"]: r for r in graphs}
candidates = [json.loads(line) for line in (ROOT / "cmi_candidate_bases.jsonl").read_text(encoding="utf-8").splitlines()]

audit = []
for item in candidates:
    graph = graph_by_user[item["user_id"]]
    haystacks = {
        "preference_record": graph["preference_record"],
        "conversations": graph["conversations"],
        "event_record": graph["event_record"],
    }
    old = str(item["old_value"]).casefold().strip()
    new = str(item["current_value"]).casefold().strip()
    old_hits = [name for name, text in haystacks.items() if old and old in text.casefold()]
    new_hits = [name for name, text in haystacks.items() if new and new in text.casefold()]
    audit.append({
        "base_id": item["base_id"],
        "source_id": item["source_id"],
        "user_id": item["user_id"],
        "domain": item["preference_domain"],
        "slot": item["slot"],
        "old_value": item["old_value"],
        "current_value": item["current_value"],
        "old_exact_evidence": bool(old_hits),
        "current_exact_evidence": bool(new_hits),
        "old_evidence_sources": "|".join(old_hits),
        "current_evidence_sources": "|".join(new_hits),
        "strict_evidence_pass": bool(old_hits and new_hits),
    })

with (ROOT / "graph_linkage_audit.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=audit[0].keys())
    writer.writeheader(); writer.writerows(audit)

summary = {
    "pilot_rows": len(audit),
    "old_exact_evidence": sum(x["old_exact_evidence"] for x in audit),
    "current_exact_evidence": sum(x["current_exact_evidence"] for x in audit),
    "strict_both_exact": sum(x["strict_evidence_pass"] for x in audit),
    "strict_both_rate": sum(x["strict_evidence_pass"] for x in audit) / len(audit),
}
(ROOT / "graph_linkage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
