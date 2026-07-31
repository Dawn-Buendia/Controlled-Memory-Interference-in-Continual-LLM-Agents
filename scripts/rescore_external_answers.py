#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def equivalent(predicted, value):
    pred, gold = norm(predicted), norm(value)
    return bool(pred and gold and (pred == gold or gold in pred or (len(pred) >= 2 and pred in gold)))


def items(value):
    return [part.strip() for part in re.split(r"\s*,\s*", str(value)) if part.strip()]


def score(row):
    current_items, old_items = items(row.gold_value), items(row.forbidden_value)
    current_norms = {norm(value) for value in current_items}
    superseded = [value for value in old_items if norm(value) not in current_norms]
    gold = all(equivalent(row.answer, value) for value in current_items)
    forbidden = any(equivalent(row.answer, value) for value in superseded)
    return pd.Series({"superseded_values": " | ".join(superseded), "gold_match_corrected": gold,
                      "forbidden_match_corrected": forbidden,
                      "answer_success_corrected": bool(gold and not forbidden),
                      "incorrect_memory_usage_corrected": bool(forbidden)})


def bootstrap(frame, repeats=5000):
    rng = np.random.default_rng(42); rows = []
    for keys, group in frame.groupby(["system", "stress_type", "memory_load_level"]):
        values = group.groupby("base_id").answer_success_corrected.mean().to_numpy()
        draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
        rows.append({"system": keys[0], "stress_type": keys[1], "memory_load_level": keys[2],
                     "answer_success": values.mean(), "ci_low": np.quantile(draws, .025),
                     "ci_high": np.quantile(draws, .975), "num_bases": len(values),
                     "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--input", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input)
    data = pd.concat([data, data.apply(score, axis=1)], axis=1)
    data.to_csv(args.output / "answer_per_sample_corrected.csv", index=False)
    summary = data.groupby(["system", "stress_type", "memory_load_level"], as_index=False).agg(
        num_samples=("sample_id", "size"), answer_success=("answer_success_corrected", "mean"),
        incorrect_memory_usage=("incorrect_memory_usage_corrected", "mean"))
    summary.to_csv(args.output / "answer_summary_corrected.csv", index=False)
    bootstrap(data).to_csv(args.output / "answer_cluster_bootstrap_corrected.csv", index=False)
    print(summary[(summary.memory_load_level.isin(["L0", "L6"])) & summary.stress_type.isin(["valid_update", "stable_retention", "valid_update_with_noise"])].to_string(index=False))


if __name__ == "__main__":
    main()
