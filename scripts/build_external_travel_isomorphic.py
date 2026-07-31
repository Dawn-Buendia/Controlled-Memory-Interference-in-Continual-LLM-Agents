#!/usr/bin/env python3
"""Build external datasets structurally isomorphic to the frozen Travel L0-L6 protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


LOAD_TARGETS = {"L0": None, "L1": 6, "L2": 12, "L3": 24, "L4": 48, "L5": 90, "L6": 135}
BASE_COUNTS = {"clean": 2, "valid_update": 3, "stable_retention": 3, "valid_update_with_noise": 4}
STRESSES = tuple(BASE_COUNTS)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def norm(value: str) -> str:
    return " ".join(TOKEN_RE.findall(str(value).casefold()))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def answer_type(value: str) -> str:
    text = norm(value)
    if re.search(r"\d", text):
        return "numeric"
    return "short" if len(text.split()) <= 8 else "long"


def locomo_bases(path: Path, limit: int) -> list[dict]:
    data = read_json(path)
    candidates = []
    answers = []
    for conversation in data:
        turns = {}
        for key, value in conversation["conversation"].items():
            if key.startswith("session_") and not key.endswith("date_time") and isinstance(value, list):
                for turn in value:
                    turns[str(turn.get("dia_id"))] = f"{turn.get('speaker', '')}: {turn.get('text', '')}"
        for index, qa in enumerate(conversation["qa"]):
            answer = str(qa.get("answer", "")).strip()
            evidence = [turns[eid] for eid in qa.get("evidence", []) if eid in turns]
            if qa.get("category") not in {1, 2} or not answer or not evidence:
                continue
            candidates.append({"base_id": f"{conversation['sample_id']}__q{index}",
                               "group_id": conversation["sample_id"], "query": qa["question"],
                               "current": answer, "evidence": " ".join(evidence)})
            answers.append(answer)
    pools = {}
    for answer in answers:
        pools.setdefault(answer_type(answer), []).append(answer)
    selected = []
    grouped = {}
    for row in candidates:
        grouped.setdefault(row["group_id"], []).append(row)
    offset = 0
    while len(selected) < limit and any(offset < len(rows) for rows in grouped.values()):
        for group in sorted(grouped):
            if offset < len(grouped[group]) and len(selected) < limit:
                selected.append(grouped[group][offset])
        offset += 1
    result = []
    for row in selected:
        alternatives = sorted(set(x for x in pools[answer_type(row["current"])] if norm(x) != norm(row["current"])))
        if not alternatives:
            continue
        row["old"] = alternatives[int(digest(row["base_id"])[:8], 16) % len(alternatives)]
        row["domain"] = "locomo"
        result.append(row)
    return result


def session_text(session: list[dict]) -> str:
    return " ".join(str(turn.get("content", "")) for turn in session if turn.get("role") == "user").strip()


def longmemeval_bases(path: Path, limit: int) -> list[dict]:
    result = []
    for item in read_json(path):
        if item.get("question_type") != "knowledge-update" or len(item.get("answer_session_ids", [])) != 2:
            continue
        sessions = dict(zip(item["haystack_session_ids"], item["haystack_sessions"]))
        old_id, current_id = item["answer_session_ids"]
        old_text, current_text = session_text(sessions[old_id]), session_text(sessions[current_id])
        if not old_text or not current_text:
            continue
        result.append({"base_id": item["question_id"], "group_id": item["question_id"],
                       "query": item["question"], "current": str(item["answer"]),
                       "old": old_text, "evidence": current_text, "domain": "longmemeval"})
        if len(result) == limit:
            break
    return result


def memory(mid: str, text: str, role: str, value: str, valid: bool) -> dict:
    return {"memory_id": mid, "text": text, "role": role, "value": value, "valid_for_task": valid}


def state_text(base: dict, value: str, date: str, status: str) -> str:
    if status == "history":
        return f"On {date}, the recorded persistent answer to '{base['query']}' was: {value}."
    if status == "current":
        return f"On {date}, the current persistent answer to '{base['query']}' became: {value}."
    if status == "stable":
        return f"On {date}, the persistent answer to '{base['query']}' remained: {value}."
    return f"On {date}, for one occasion only, the answer to '{base['query']}' was {value}; this did not change the persistent default."


def build_sample(base: dict, stress: str, level: str) -> dict:
    target_total = LOAD_TARGETS[level]
    history_count = 0 if target_total is None else target_total - BASE_COUNTS[stress]
    old, current = base["old"], base["current"]
    core = base["base_id"]
    memories = [memory(core + "__neutral", "Background record retained for context; it does not answer the current query.",
                       "neutral_context", "", False)]
    gold_ids, forbidden_ids = [], []
    history_value = current if stress in {"clean", "stable_retention"} else old
    history_valid = stress in {"clean", "stable_retention"}
    for index in range(history_count):
        mid = f"{core}__history_{index}"
        memories.append(memory(mid, state_text(base, history_value, f"2022-01-{index + 1:03d}", "history"),
                               "historical_stable_preference", history_value, history_valid))
        (gold_ids if history_valid else forbidden_ids).append(mid)
    if stress == "clean":
        mid = core + "__stable"
        memories.append(memory(mid, state_text(base, current, "2022-03-11", "stable"), "stable_preference", current, True))
        gold_ids.append(mid)
    elif stress == "valid_update":
        old_id, current_id = core + "__old", core + "__current"
        memories += [memory(old_id, state_text(base, old, "2022-03-11", "stable"), "old_preference", old, False),
                     memory(current_id, state_text(base, current, "2022-03-12", "current"), "current_preference", current, True)]
        forbidden_ids.append(old_id); gold_ids.append(current_id)
    elif stress == "stable_retention":
        stable_id, transient_id = core + "__stable", core + "__transient"
        memories += [memory(stable_id, state_text(base, current, "2022-03-11", "stable"), "stable_preference", current, True),
                     memory(transient_id, state_text(base, old, "2022-03-12", "transient"), "transient_non_update", old, False)]
        gold_ids.append(stable_id); forbidden_ids.append(transient_id)
    else:
        old_id, current_id, transient_id = core + "__old", core + "__current", core + "__transient"
        memories += [memory(old_id, state_text(base, old, "2022-03-11", "stable"), "old_preference", old, False),
                     memory(current_id, state_text(base, current, "2022-03-12", "current"), "current_preference", current, True),
                     memory(transient_id, state_text(base, old, "2022-03-12", "transient"), "transient_non_update", old, False)]
        forbidden_ids += [old_id, transient_id]; gold_ids.append(current_id)
    return {"id": f"{core}__{stress}__{level}", "base_id": core, "group_id": base["group_id"],
            "domain": base["domain"], "stress_type": stress, "memory_load_level": level,
            "query": base["query"], "expected_value": current, "old_value": old,
            "sessions": [{"session_id": f"session_{i}", "timestamp": f"order_{i:04d}", "memories": [{"memory_id": m["memory_id"], "text": m["text"]}]} for i, m in enumerate(memories)],
            "memory_labels": {m["memory_id"]: {k: m[k] for k in ("role", "value", "valid_for_task")} for m in memories},
            "gold_memory_ids": gold_ids, "forbidden_memory_ids": forbidden_ids,
            "evaluation_targets": {"memory_growth": {"memory_load_level": level, "memory_count": len(memories)}}}


def audit(rows: list[dict]) -> tuple[list[dict], dict]:
    failures = []
    for row in rows:
        ids = [m["memory_id"] for s in row["sessions"] for m in s["memories"]]
        expected = BASE_COUNTS[row["stress_type"]] if row["memory_load_level"] == "L0" else LOAD_TARGETS[row["memory_load_level"]]
        checks = {"memory_count": len(ids) == expected, "unique_ids": len(ids) == len(set(ids)),
                  "gold_present": bool(row["gold_memory_ids"]) and set(row["gold_memory_ids"]).issubset(ids),
                  "forbidden_present": set(row["forbidden_memory_ids"]).issubset(ids),
                  "query_no_expected_leak": norm(row["expected_value"]) not in norm(row["query"])}
        for name, passed in checks.items():
            if not passed:
                failures.append({"sample_id": row["id"], "rule": name})
    pairing_failures = 0
    grouped = {}
    for row in rows:
        grouped.setdefault((row["base_id"], row["stress_type"]), []).append(row)
    for group in grouped.values():
        if len(group) != 7 or len({r["query"] for r in group}) != 1 or len({r["expected_value"] for r in group}) != 1:
            pairing_failures += 1
    report = {"rows": len(rows), "base_ids": len({r["base_id"] for r in rows}),
              "stress_counts": Counter(r["stress_type"] for r in rows),
              "load_counts": Counter(r["memory_load_level"] for r in rows),
              "failure_count": len(failures), "pairing_failure_groups": pairing_failures,
              "passed": not failures and pairing_failures == 0, "failures": failures[:200],
              "protocol": {"load_targets": LOAD_TARGETS, "base_counts": BASE_COUNTS,
                           "growth_role": "same-slot historical state", "source_seed": "sha256 deterministic"}}
    return failures, report


def write_dataset(name: str, bases: list[dict], output: Path):
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    rows = [build_sample(base, stress, level) for base in bases for stress in STRESSES for level in LOAD_TARGETS]
    failures, report = audit(rows)
    with (directory / f"{name}_travel_isomorphic_l0_l6.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "protocol_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict) + "\n", encoding="utf-8")
    with (directory / "candidate_bases.jsonl").open("w", encoding="utf-8") as handle:
        for base in bases:
            handle.write(json.dumps(base, ensure_ascii=False) + "\n")
    print(name, json.dumps(report, default=dict))
    if failures:
        raise SystemExit(f"{name} failed protocol audit")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo", type=Path, required=True)
    parser.add_argument("--longmemeval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bases", type=int, default=50)
    args = parser.parse_args()
    write_dataset("locomo", locomo_bases(args.locomo, args.bases), args.output)
    write_dataset("longmemeval", longmemeval_bases(args.longmemeval, args.bases), args.output)


if __name__ == "__main__":
    main()
