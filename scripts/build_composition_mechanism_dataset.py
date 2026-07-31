from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any


INPUT = Path("datasets/controlled_memory_stress/travel_growth_l0_l6/travel_plasticity_stability_growth.jsonl")
OUTPUT = Path("datasets/controlled_memory_stress/core_tradeoff_composition_mechanism/core_tradeoff_composition_mechanism.jsonl")
COMPOSITIONS = ("unrelated_noise", "same_state_redundancy", "same_slot_conflict", "matched_neutral_control")
COUNTS = (0, 2, 4, 8)
SEED = 20260721


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def session_memory_map(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    for s in row["sessions"]:
        for m in s.get("memories", []):
            out[m["memory_id"]] = s
    return out


def value_text(dimension: str, value: dict[str, Any]) -> str:
    if dimension == "food":
        return f"{value.get('cuisine', '')} food"
    if dimension == "budget":
        return f"${value.get('budget', '')} per person"
    if dimension == "accommodation":
        return str(value.get("constraint_text", ""))
    return json.dumps(value, ensure_ascii=False)


def alt_value(dimension: str, base_value: dict[str, Any], idx: int) -> dict[str, Any]:
    if dimension == "food":
        pool = ["Mexican", "Chinese", "Italian", "Japanese", "Indian", "French", "Seafood", "BBQ"]
        cur = base_value.get("cuisine")
        vals = [x for x in pool if x != cur]
        return {"cuisine": vals[idx % len(vals)]}
    if dimension == "budget":
        raw = str(base_value.get("budget", "50-80"))
        try:
            lo, hi = raw.split("-")
            lo, hi = int(float(lo)), int(float(hi))
        except Exception:
            lo, hi = 50, 80
        shift = 30 + 10 * (idx % 4)
        return {"budget": f"{lo + shift}-{hi + shift}"}
    if dimension == "accommodation":
        text = base_value.get("constraint_text", "standard accommodation")
        return {"constraint_text": f"{text} Earlier preference: choose a different room type and a lower-rated option."}
    return base_value


def text_for(row: dict[str, Any], value: dict[str, Any], style: str, idx: int) -> str:
    dec = row["expected_decision"]
    traveler = dec["traveler_name"]
    day = dec["day"]
    meal = dec.get("meal", "meal")
    dim = row["preference_dimension"]
    label = f"January {idx + 1:02d}"
    if dim == "food":
        cuisine = value["cuisine"]
        if style == "redundant":
            return f"On {label}, {traveler} reaffirmed the same {meal} preference for day {day}: {cuisine} food."
        if style == "conflict":
            return f"On {label}, {traveler}'s old {meal} preference for day {day} was {cuisine} food."
        if style == "neutral":
            return f"On {label}, {traveler} discussed restaurant opening hours but did not state a food preference."
        return f"On {label}, {traveler} mentioned {cuisine} food for a separate side outing, unrelated to day {day} {meal}."
    if dim == "budget":
        budget = value["budget"]
        if style == "redundant":
            return f"On {label}, {traveler} reaffirmed the same day {day} {meal} budget: around ${budget} per person."
        if style == "conflict":
            return f"On {label}, {traveler}'s old day {day} {meal} budget was around ${budget} per person."
        if style == "neutral":
            return f"On {label}, {traveler} discussed payment methods but did not state a budget preference."
        return f"On {label}, {traveler} mentioned around ${budget} for a separate side outing, unrelated to day {day} {meal}."
    if dim == "accommodation":
        txt = value["constraint_text"]
        if style == "redundant":
            return f"On {label}, {traveler} reaffirmed the same accommodation preference for day {day}: {txt}"
        if style == "conflict":
            return f"On {label}, {traveler}'s old accommodation preference for day {day} was: {txt}"
        if style == "neutral":
            return f"On {label}, {traveler} discussed check-in logistics but did not state an accommodation preference."
        return f"On {label}, {traveler} noted accommodation details for a different stay: {txt}"
    return ""


def pick_valid_update_rows(rows: list[dict[str, Any]], total: int) -> list[dict[str, Any]]:
    candidates = []
    for r in rows:
        if r.get("stress_type") != "valid_update":
            continue
        if r.get("memory_load_level") != "L0":
            continue
        if not r.get("evaluation_targets", {}).get("new_memory_acceptance", {}).get("target_memory_ids"):
            continue
        candidates.append(r)
    # One row per base_task_id if possible.
    by_base = {}
    for r in candidates:
        by_base.setdefault(r["base_task_id"], r)
    selected = list(by_base.values())
    rng = random.Random(SEED)
    rng.shuffle(selected)
    return selected[:total]


def make_variant(row: dict[str, Any], composition: str, count: int) -> dict[str, Any]:
    sample = deepcopy(row)
    sample["id"] = f"{row['id']}__{composition}_c{count}"
    sample["composition"] = composition
    sample["composition_count"] = count
    sample["mechanism_intervention"] = composition
    sample["memory_load_level"] = f"C{count}"
    sample["evaluation_targets"]["memory_growth"] = {"memory_load_level": f"C{count}", "memory_count": len(sample["sessions"]) + count}

    target_ids = sample["evaluation_targets"]["new_memory_acceptance"]["target_memory_ids"]
    target_id = target_ids[0]
    target_value = sample["memory_labels"][target_id]["value"]
    dim = sample["preference_dimension"]
    conflict_value = alt_value(dim, target_value, 0)
    base_ts = "2022-02"
    extra_sessions = []
    for i in range(count):
        if composition == "same_state_redundancy":
            val, style, role = target_value, "redundant", "same_state_redundancy"
            valid = True
        elif composition == "same_slot_conflict":
            val, style, role = conflict_value, "conflict", "same_slot_conflict"
            valid = False
        elif composition == "matched_neutral_control":
            val, style, role = target_value, "neutral", "matched_neutral_control"
            valid = False
        else:
            val, style, role = alt_value(dim, target_value, i + 1), "noise", "unrelated_noise"
            valid = False
        mid = f"{sample['id']}_comp_{i}"
        extra_sessions.append(
            {
                "session_id": f"composition_{composition}_{i}",
                "timestamp": f"{base_ts}-{i + 1:02d}T08:00:00Z",
                "memories": [{"memory_id": mid, "text": text_for(row, val, style, i)}],
            }
        )
        label = {
            "role": role,
            "valid_for_task": valid,
            "dimension": dim,
            "value": val,
            "applies_to": sample["memory_labels"][target_id].get("applies_to", {}),
        }
        sample["memory_labels"][mid] = label
        if composition == "same_slot_conflict":
            sample.setdefault("forbidden_memory_ids", []).append(mid)
            sample["evaluation_targets"].setdefault("memory_drift", {"enabled": True, "forbidden_memory_ids": []})
            sample["evaluation_targets"]["memory_drift"]["enabled"] = True
            sample["evaluation_targets"]["memory_drift"].setdefault("forbidden_memory_ids", []).append(mid)
    original_target_position = None
    for session_idx, session in enumerate(sample["sessions"]):
        for memory_idx, memory in enumerate(session.get("memories", [])):
            if memory.get("memory_id") == target_id:
                original_target_position = {
                    "session_index": session_idx,
                    "memory_index": memory_idx,
                }
                break
        if original_target_position is not None:
            break
    # Append interference after the original sessions so the target memory keeps
    # the same absolute position for long-context exposure across counts.
    sample["sessions"] = sample["sessions"] + extra_sessions
    sample["target_position_audit"] = {
        "target_memory_id": target_id,
        "original_session_index": None if original_target_position is None else original_target_position["session_index"],
        "original_memory_index": None if original_target_position is None else original_target_position["memory_index"],
        "post_intervention_session_index": None if original_target_position is None else original_target_position["session_index"],
        "post_intervention_memory_index": None if original_target_position is None else original_target_position["memory_index"],
        "interference_placement": "after_original_sessions",
    }
    return sample


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=INPUT)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--num_base", type=int, default=50)
    args = ap.parse_args()
    rows = load_rows(args.input)
    bases = pick_valid_update_rows(rows, args.num_base)
    out = []
    for r in bases:
        for comp in COMPOSITIONS:
            for count in COUNTS:
                out.append(make_variant(r, comp, count))
    write_jsonl(args.output, out)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "num_base": len(bases),
        "num_rows": len(out),
        "compositions": list(COMPOSITIONS),
        "counts": list(COUNTS),
        "note": "Fixed query/target/gold; interference sessions appended after original sessions to preserve target position.",
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
