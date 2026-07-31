from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import numpy as np


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def memory_text_map(sample: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for session in sample.get("sessions", []):
        for memory in session.get("memories", []):
            out[memory["memory_id"]] = memory.get("text", "")
    return out


def safe_bool(value: Any) -> float:
    if value is None:
        return math.nan
    return 1.0 if bool(value) else 0.0


def rank_of_any(retrieved: list[str], ids: set[str]) -> float:
    for idx, memory_id in enumerate(retrieved, start=1):
        if memory_id in ids:
            return float(idx)
    return math.nan


def build_per_sample(dataset_rows: list[dict[str, Any]], result_rows: list[dict[str, Any]]) -> pd.DataFrame:
    dataset_by_id = {row["id"]: row for row in dataset_rows}
    records: list[dict[str, Any]] = []
    for result in result_rows:
        sample = dataset_by_id.get(result["sample_id"])
        if sample is None:
            continue
        labels = sample.get("memory_labels", {})
        text_by_id = memory_text_map(sample)
        retrieved = list(result.get("retrieved_memory_ids") or [])
        target_ids = set(sample.get("evaluation_targets", {}).get("new_memory_acceptance", {}).get("target_memory_ids") or [])
        if not target_ids:
            target_ids = set(sample.get("gold_memory_ids") or [])
        forbidden_ids = set(sample.get("forbidden_memory_ids") or [])
        old_ids = {mid for mid, label in labels.items() if label.get("role") == "old_preference"}
        conflict_ids = {mid for mid, label in labels.items() if "conflict" in str(label.get("role", ""))}
        noise_ids = {mid for mid, label in labels.items() if "noise" in str(label.get("role", ""))}
        redundant_ids = {mid for mid, label in labels.items() if label.get("role") == "same_state_redundancy"}
        retrieved_set = set(retrieved)
        context_tokens = sum(len(text_by_id.get(mid, "").split()) for mid in retrieved)
        raw_parse_error = result.get("raw_parse_error")
        answer = result.get("answer") or ""
        records.append(
            {
                "sample_id": result["sample_id"],
                "base_id": sample.get("base_task_id", result.get("base_task_id")),
                "system": result.get("system"),
                "composition": sample.get("composition", result.get("mechanism_intervention")),
                "composition_count": sample.get("composition_count"),
                "memory_load_level": result.get("memory_load_level"),
                "preference_dimension": result.get("preference_dimension"),
                "query": result.get("query"),
                "target_memory_ids": ";".join(sorted(target_ids)),
                "forbidden_memory_ids": ";".join(sorted(forbidden_ids)),
                "retrieved_memory_ids": ";".join(retrieved),
                "retrieved_count": len(retrieved),
                "target_rank": rank_of_any(retrieved, target_ids),
                "target_recall_at_k": float(bool(target_ids & retrieved_set)),
                "old_state_count_at_k": sum(1 for mid in retrieved if mid in old_ids),
                "new_old_score_margin": math.nan,
                "target_excluded": float(not bool(target_ids & retrieved_set)),
                "target_exposed": float(bool(target_ids & retrieved_set)),
                "old_state_exposed_count": sum(1 for mid in retrieved if mid in old_ids),
                "conflict_exposed": float(bool(conflict_ids & retrieved_set)),
                "noise_exposed": float(bool(noise_ids & retrieved_set)),
                "redundant_exposed_count": sum(1 for mid in retrieved if mid in redundant_ids),
                "context_tokens": context_tokens,
                "target_position": rank_of_any(retrieved, target_ids),
                "valid_update_adopted": safe_bool(result.get("new_memory_acceptance")),
                "stable_state_retained": safe_bool(result.get("stable_memory_retention")),
                "old_state_adopted": safe_bool(result.get("used_forbidden_memory")),
                "contradictory_answer": math.nan,
                "abstention": float((not answer.strip()) or bool(raw_parse_error)),
                "preference_success": safe_bool(result.get("preference_success")),
                "task_success": safe_bool(result.get("task_success")),
                "used_gold_memory": safe_bool(result.get("used_gold_memory")),
                "used_forbidden_memory": safe_bool(result.get("used_forbidden_memory")),
                "raw_parse_error": raw_parse_error,
            }
        )
    return pd.DataFrame.from_records(records)


def aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metrics = [
        "target_recall_at_k",
        "target_excluded",
        "old_state_count_at_k",
        "target_exposed",
        "old_state_exposed_count",
        "conflict_exposed",
        "noise_exposed",
        "context_tokens",
        "valid_update_adopted",
        "old_state_adopted",
        "abstention",
        "preference_success",
        "task_success",
        "used_gold_memory",
        "used_forbidden_memory",
    ]
    out = df.groupby(group_cols, dropna=False).agg(
        num_rows=("sample_id", "count"),
        num_base_ids=("base_id", "nunique"),
        **{metric: (metric, "mean") for metric in metrics},
        target_rank_mean=("target_rank", "mean"),
        target_rank_median=("target_rank", "median"),
    )
    return out.reset_index()


def cluster_bootstrap(df: pd.DataFrame, group_cols: list[str], seed: int = 20260721, n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metrics = ["target_recall_at_k", "valid_update_adopted", "old_state_adopted", "abstention", "preference_success"]
    records: list[dict[str, Any]] = []
    for group_key, group in df.groupby(group_cols, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base_level = group.groupby("base_id", dropna=True)[metrics].mean().dropna(how="all")
        if base_level.empty:
            continue
        values_by_metric = {metric: base_level[metric].to_numpy(dtype=float) for metric in metrics}
        rec = dict(zip(group_cols, group_key))
        rec["num_base_ids"] = int(len(base_level))
        for metric, values in values_by_metric.items():
            values = values[~np.isnan(values)]
            if len(values) == 0:
                rec[f"{metric}_mean"] = math.nan
                rec[f"{metric}_ci_low"] = math.nan
                rec[f"{metric}_ci_high"] = math.nan
                continue
            sample_idx = rng.integers(0, len(values), size=(n, len(values)))
            draws = values[sample_idx].mean(axis=1)
            rec[f"{metric}_mean"] = float(draws.mean())
            rec[f"{metric}_ci_low"] = float(np.quantile(draws, 0.025))
            rec[f"{metric}_ci_high"] = float(np.quantile(draws, 0.975))
        records.append(rec)
    return pd.DataFrame.from_records(records)


def write_findings(out_dir: Path, summary: pd.DataFrame) -> None:
    lines = [
        "# Core Composition Mechanism Findings",
        "",
        "Scope: fixed query/target/gold scenarios with four controlled memory compositions and counts 0/2/4/8.",
        "",
        "Caveat: retrieval score margins are unavailable in the current diagnostic output and are left as NA rather than inferred.",
        "",
    ]
    if not summary.empty:
        pivot = summary.pivot_table(
            index=["system", "composition"],
            columns="composition_count",
            values="valid_update_adopted",
            aggfunc="mean",
        )
        lines.append("## Valid Update Adoption by Count")
        lines.append("")
        lines.append("```csv")
        lines.append(pivot.round(3).to_csv())
        lines.append("```")
        lines.append("")
    (out_dir / "mechanism_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_rows = load_jsonl(args.dataset)
    result_rows = load_jsonl(args.results)
    per_sample = build_per_sample(dataset_rows, result_rows)
    per_sample.to_csv(args.output_dir / "mechanism_per_sample.csv", index=False)
    by_system = aggregate(per_sample, ["system"])
    by_composition = aggregate(per_sample, ["system", "composition", "composition_count"])
    by_system.to_csv(args.output_dir / "mechanism_summary_by_system.csv", index=False)
    by_composition.to_csv(args.output_dir / "mechanism_summary_by_composition.csv", index=False)
    cluster_bootstrap(
        per_sample,
        ["system", "composition", "composition_count"],
        n=args.bootstrap,
    ).to_csv(args.output_dir / "mechanism_cluster_bootstrap.csv", index=False)
    # Fixed-context bypass has not been run in this phase; keep an explicit empty placeholder.
    pd.DataFrame(
        columns=[
            "system",
            "context_condition",
            "target_position",
            "num_rows",
            "valid_update_adopted",
            "old_state_adopted",
        ]
    ).to_csv(args.output_dir / "fixed_context_summary.csv", index=False)
    write_findings(args.output_dir, by_composition)
    manifest = {
        "dataset": str(args.dataset),
        "results": str(args.results),
        "output_dir": str(args.output_dir),
        "num_rows": int(len(per_sample)),
        "num_base_ids": int(per_sample["base_id"].nunique()),
        "systems": sorted(per_sample["system"].dropna().unique().tolist()),
        "bootstrap_cluster_unit": "base_id",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
