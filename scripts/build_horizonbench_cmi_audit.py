from datasets import load_dataset
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter, defaultdict

OUT = Path("analysis/cmi_horizonbench_schema_audit")
OUT.mkdir(parents=True, exist_ok=True)

rows = load_dataset("stellalisy/HorizonBench", "benchmark", split="test")
graphs = load_dataset("stellalisy/HorizonBench", "mental_state_graphs", split="test")
graph_users = {r["user_id"] for r in graphs}

audited = []
candidates = []
domain_counts = Counter()
changed_counts = Counter()
rejects = Counter()

for row in rows:
    domain_counts[row["preference_domain"]] += 1
    try:
        options = json.loads(row["options"])
    except Exception:
        options = []
    try:
        evolution = json.loads(row["preference_evolution"])
    except Exception:
        evolution = None
    option_by_letter = {str(o.get("letter")): o for o in options}
    correct = option_by_letter.get(row["correct_letter"], {})
    distractor = option_by_letter.get(row["distractor_letter"], {})
    changed = (evolution or {}).get("changed_attributes", {}) if isinstance(evolution, dict) else {}
    original = (evolution or {}).get("original_attributes", {}) if isinstance(evolution, dict) else {}
    current = (evolution or {}).get("current_attributes", {}) if isinstance(evolution, dict) else {}
    valid_changes = []
    for attr, change in changed.items():
        if isinstance(change, dict):
            old = change.get("original")
            new = change.get("current")
            if old is not None and new is not None and str(old).strip() != str(new).strip():
                valid_changes.append((attr, old, new))
    for attr, _, _ in valid_changes:
        changed_counts[attr] += 1

    linked = row["user_id"] in graph_users
    reasons = []
    if not row["has_evolved"]:
        reasons.append("not_evolved")
    if not linked:
        reasons.append("missing_graph")
    if len(valid_changes) != 1:
        reasons.append("not_single_changed_attribute")
    if not correct:
        reasons.append("missing_correct_option")
    if not distractor:
        reasons.append("missing_distractor_option")
    for reason in reasons:
        rejects[reason] += 1

    audited.append({
        "id": row["id"],
        "user_id": row["user_id"],
        "preference_domain": row["preference_domain"],
        "has_evolved": row["has_evolved"],
        "graph_linked": linked,
        "num_changed_attributes": len(valid_changes),
        "changed_attributes": "|".join(x[0] for x in valid_changes),
        "correct_letter": row["correct_letter"],
        "distractor_letter": row["distractor_letter"],
        "correct_value": correct.get("value", ""),
        "distractor_value": distractor.get("value", ""),
        "eligible_single_slot": not reasons,
        "reject_reasons": "|".join(reasons),
    })
    if not reasons:
        attr, old, new = valid_changes[0]
        candidates.append({
            "base_id": hashlib.sha1(row["id"].encode()).hexdigest()[:16],
            "source_id": row["id"],
            "user_id": row["user_id"],
            "preference_domain": row["preference_domain"],
            "slot": attr,
            "old_value": old,
            "current_value": new,
            "correct_letter": row["correct_letter"],
            "distractor_letter": row["distractor_letter"],
            "correct_option_value": correct.get("value"),
            "distractor_option_value": distractor.get("value"),
            "conversation": row["conversation"],
            "options": options,
            "preference_evolution": evolution,
        })

# Deterministic round-robin across domains and users for a diverse 50-base pilot.
by_domain = defaultdict(list)
for item in sorted(candidates, key=lambda x: (x["preference_domain"], x["user_id"], x["source_id"])):
    by_domain[item["preference_domain"]].append(item)
selected = []
used_users = set()
domains = sorted(by_domain)
while len(selected) < 50:
    progressed = False
    for domain in domains:
        pool = by_domain[domain]
        pick = next((x for x in pool if x["user_id"] not in used_users), None)
        if pick is None and pool:
            pick = pool[0]
        if pick is not None:
            pool.remove(pick)
            selected.append(pick)
            used_users.add(pick["user_id"])
            progressed = True
            if len(selected) == 50:
                break
    if not progressed:
        break

with (OUT / "sample_field_audit.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=audited[0].keys())
    writer.writeheader(); writer.writerows(audited)
with (OUT / "cmi_candidate_bases.jsonl").open("w", encoding="utf-8") as f:
    for item in selected:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

summary = {
    "dataset": "stellalisy/HorizonBench",
    "benchmark_rows": len(rows),
    "graph_users": len(graphs),
    "benchmark_unique_users": len(set(rows["user_id"])),
    "graph_link_rate": sum(x["graph_linked"] for x in audited) / len(audited),
    "evolved_rows": sum(bool(x) for x in rows["has_evolved"]),
    "single_slot_eligible_rows": len(candidates),
    "single_slot_eligible_users": len(set(x["user_id"] for x in candidates)),
    "pilot_rows": len(selected),
    "pilot_unique_users": len(set(x["user_id"] for x in selected)),
    "pilot_domains": len(set(x["preference_domain"] for x in selected)),
    "rejection_counts": dict(rejects),
    "top_domains": domain_counts.most_common(20),
    "top_changed_attributes": changed_counts.most_common(20),
}
(OUT / "schema_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

decision = "GO" if len(selected) == 50 and summary["graph_link_rate"] == 1.0 else "NO-GO"
report = f"""# HorizonBench CMI feasibility audit

## Decision

**{decision} for a 50-base CMI pilot.**

HorizonBench supplies explicit original/current preference attributes and a designated pre-evolution distractor. This permits deterministic construction of old-state and current-state annotations without another LLM extraction pass.

## Audit summary

- Benchmark rows: {summary['benchmark_rows']}
- Users: {summary['benchmark_unique_users']}
- Mental-state graph linkage: {summary['graph_link_rate']:.3f}
- Evolved rows: {summary['evolved_rows']}
- Strict single-changed-attribute candidates: {summary['single_slot_eligible_rows']}
- Candidate users: {summary['single_slot_eligible_users']}
- Pilot: {summary['pilot_rows']} rows, {summary['pilot_unique_users']} users, {summary['pilot_domains']} domains

## CMI mapping

- `old_state`: the changed attribute's `original` value.
- `current_state`: the changed attribute's `current` value.
- `same-slot conflict`: additional memories expressing the old value for the same preference attribute.
- `redundancy`: paraphrases supporting the current or old state, generated under the frozen CMI protocol.
- `unrelated noise`: memories sampled from unrelated preference domains/users with leakage checks.
- `matched neutral`: same token/count budget without a same-slot value claim.

## Remaining safeguards before generation

- Derive the diagnostic query and atomic target text from the preference domain/attribute, not from the multiple-choice answer text.
- Verify old/current values occur or are supported in the user's timeline conversations.
- Split by user ID to prevent preference-history leakage.
- Preserve the Travel L0-L6 memory-count profile, count schedule, and evaluator definitions exactly.
"""
(OUT / "go_no_go_report.md").write_text(report, encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
