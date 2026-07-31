#!/usr/bin/env python3
"""Audit PERMA clean dialogues for persistent updates and temporary exceptions."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def slot_prefixes(profile):
    prefixes = []
    for domain, attributes in profile.get("affinities", {}).items():
        for attribute in attributes:
            prefixes.append((domain, attribute, f"{domain}-{attribute}-"))
    return sorted(prefixes, key=lambda x: len(x[2]), reverse=True)


def parse_preferences(text, prefixes):
    text = str(text or "").strip()
    hits = []
    for domain, attribute, prefix in prefixes:
        for match in re.finditer(re.escape(prefix), text, flags=re.IGNORECASE):
            hits.append((match.start(), match.end(), domain, attribute))
    hits.sort()
    parsed = {}
    for index, (start, end, domain, attribute) in enumerate(hits):
        next_start = hits[index + 1][0] if index + 1 < len(hits) else len(text)
        value = text[end:next_start].strip(" ,;\n")
        parsed[f"{domain}::{attribute}"] = value
    return parsed


def flatten_user_text(dialog):
    return "\n".join(
        item.get("content", "") for item in dialog.get("conversation", []) if item.get("role") == "user"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    data_root = args.repo / "data_hf" if (args.repo / "data_hf/profile").exists() else args.repo
    profile_root = data_root / "profile"
    task_root = data_root / "tasks"
    if not profile_root.exists() or not task_root.exists():
        raise SystemExit(
            "PERMA source layout not found. Expected profile/ and tasks/ either "
            f"under {args.repo} or {args.repo / 'data_hf'}."
        )

    records = []
    for profile_path in sorted(profile_root.glob("user*/profile.json")):
        user_id = profile_path.parent.name
        profile = json.loads(profile_path.read_text())
        prefixes = slot_prefixes(profile)
        raw_path = task_root / user_id / "raw_dialogues_c.json"
        raw = json.loads(raw_path.read_text())
        persistent_state = {}
        previous_source = {}
        for topic in raw:
            for event_index, dialog in enumerate(topic.get("dialogs", [])):
                effective_text = dialog.get("new_preferences") or dialog.get("preferences") or ""
                parsed = parse_preferences(effective_text, prefixes)
                for slot, value in parsed.items():
                    prior = persistent_state.get(slot)
                    lower = value.lower()
                    is_temporary = any(word in lower for word in ("temporary", "one-time", "one time", "occasion"))
                    transition = "observation"
                    if is_temporary and prior and prior.lower() != lower:
                        transition = "temporary_exception"
                    elif prior is None:
                        transition = "initialize"
                    elif prior.lower() != lower:
                        transition = "persistent_update"
                    elif prior.lower() == lower:
                        transition = "reaffirm"

                    records.append({
                        "user_id": user_id,
                        "topic": topic.get("topic"),
                        "event_index": event_index,
                        "date": dialog.get("date"),
                        "task_id": dialog.get("task_id"),
                        "event_type": dialog.get("event_type"),
                        "slot": slot,
                        "previous_value": prior,
                        "current_value": value,
                        "transition_type": transition,
                        "previous_source_task_id": previous_source.get(slot),
                        "preference_source": "new_preferences" if dialog.get("new_preferences") else "preferences",
                        "user_memory_text": flatten_user_text(dialog),
                        "selected_noise": dialog.get("selected_noise"),
                    })
                    if not is_temporary:
                        persistent_state[slot] = value
                        previous_source[slot] = dialog.get("task_id")

    out = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    summary = {
        "rows": len(out),
        "users": int(out.user_id.nunique()),
        "transition_counts": out.transition_type.value_counts().to_dict(),
        "persistent_update_unique_slots": int(out.loc[out.transition_type == "persistent_update", "slot"].nunique()),
        "temporary_exception_unique_slots": int(out.loc[out.transition_type == "temporary_exception", "slot"].nunique()),
        "warnings": [
            "Transition labels are reconstructed from structured preference strings, not event_type.",
            "Persistent-update candidates require manual semantic validation before full evaluation.",
        ],
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
