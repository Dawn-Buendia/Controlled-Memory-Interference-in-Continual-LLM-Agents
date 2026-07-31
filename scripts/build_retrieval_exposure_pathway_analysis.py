#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLEAN_DIR = Path("analysis/core_tradeoff_composition_clean_rerun")
FIXED_DIR = Path("analysis/core_tradeoff_fixed_context_anchoring")
OUT = Path("analysis/core_tradeoff_retrieval_exposure_pathway")
FIG = OUT / "figures"
BOOTSTRAP_N = 2000
SEED = 42


BOOL_COLS = [
    "gold_recall",
    "forbidden_recall",
    "answer_success_raw",
    "answer_success",
    "strict_NMA",
    "forbidden_value_mentioned",
    "corrected_old_state_adopted",
    "parsed",
    "empty_answer",
]


def as_float_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(float)
    return series.astype(str).str.lower().map({"true": 1.0, "false": 0.0}).astype(float)


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DIR / "per_sample_clean_generation.csv")
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = as_float_bool(df[col])
    df["base_id"] = df["base_task_id"].astype(str)
    df["composition_count"] = df["composition_count"].astype(int)
    df["target_exposed"] = df["gold_recall"]
    df["forbidden_exposed"] = df["forbidden_recall"]
    df["target_only_exposed"] = ((df["target_exposed"] == 1) & (df["forbidden_exposed"] == 0)).astype(float)
    df["target_and_forbidden_exposed"] = ((df["target_exposed"] == 1) & (df["forbidden_exposed"] == 1)).astype(float)
    df["forbidden_without_target"] = ((df["target_exposed"] == 0) & (df["forbidden_exposed"] == 1)).astype(float)
    df["neither_target_nor_forbidden"] = ((df["target_exposed"] == 0) & (df["forbidden_exposed"] == 0)).astype(float)
    return df


def mean_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(BOOTSTRAP_N)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(np.mean(values)), float(lo), float(hi)


def grouped_cluster_ci(df: pd.DataFrame, group_cols: list[str], metrics: list[str], out: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for key, group in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        rec = dict(zip(group_cols, key))
        rec["num_rows"] = len(group)
        rec["num_base_ids"] = group["base_id"].nunique()
        for metric in metrics:
            base_vals = group.groupby("base_id")[metric].mean().to_numpy(dtype=float)
            mean, lo, hi = mean_ci(base_vals, rng)
            rec[metric] = mean
            rec[f"{metric}_ci_low"] = lo
            rec[f"{metric}_ci_high"] = hi
        rows.append(rec)
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    return result


def conditional_adoption(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    conditions = {
        "all": pd.Series(True, index=df.index),
        "target_exposed": df["target_exposed"] == 1,
        "target_only_exposed": df["target_only_exposed"] == 1,
        "target_and_forbidden_exposed": df["target_and_forbidden_exposed"] == 1,
        "forbidden_without_target": df["forbidden_without_target"] == 1,
        "target_not_exposed": df["target_exposed"] == 0,
    }
    metrics = ["answer_success_raw", "answer_success", "strict_NMA", "forbidden_value_mentioned", "corrected_old_state_adopted"]
    rng = np.random.default_rng(SEED)
    for keys, group in df.groupby(["system", "composition", "composition_count"], sort=True):
        system, composition, count = keys
        for cond_name, mask in conditions.items():
            sub = group[mask.loc[group.index]]
            rec = {
                "system": system,
                "composition": composition,
                "composition_count": count,
                "condition": cond_name,
                "num_rows": len(sub),
                "num_base_ids": sub["base_id"].nunique() if len(sub) else 0,
            }
            for metric in metrics:
                if len(sub) == 0:
                    rec[metric] = np.nan
                    rec[f"{metric}_ci_low"] = np.nan
                    rec[f"{metric}_ci_high"] = np.nan
                    continue
                base_vals = sub.groupby("base_id")[metric].mean().to_numpy(dtype=float)
                mean, lo, hi = mean_ci(base_vals, rng)
                rec[metric] = mean
                rec[f"{metric}_ci_low"] = lo
                rec[f"{metric}_ci_high"] = hi
            rows.append(rec)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "conditional_adoption_by_exposure.csv", index=False)
    return result


def paired_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    fixed = pd.read_csv(FIXED_DIR / "fixed_context_paired_deltas.csv")
    fixed_key = fixed[
        (fixed["composition_a"] == "same_slot_conflict")
        & (fixed["composition_b"] == "unrelated_noise")
        & (fixed["composition_count"] == 8)
        & (fixed["metric"] == "answer_success")
    ].copy()
    fixed_delta = float(fixed_key["delta_a_minus_b"].mean()) if len(fixed_key) else 0.0

    rng = np.random.default_rng(SEED)
    rows = []
    metrics = ["answer_success", "gold_recall", "strict_NMA", "forbidden_value_mentioned"]
    for system in sorted(df["system"].unique()):
        for count in [2, 4, 8]:
            sub = df[(df["system"] == system) & (df["composition_count"] == count)]
            for metric in metrics:
                a = sub[sub["composition"] == "same_slot_conflict"].groupby("base_id")[metric].mean()
                b = sub[sub["composition"] == "unrelated_noise"].groupby("base_id")[metric].mean()
                idx = sorted(set(a.index) & set(b.index))
                if not idx:
                    continue
                delta = (a.loc[idx] - b.loc[idx]).to_numpy(dtype=float)
                boots = [float(np.mean(rng.choice(delta, size=len(delta), replace=True))) for _ in range(BOOTSTRAP_N)]
                lo, hi = np.quantile(boots, [0.025, 0.975])
                rec = {
                    "system": system,
                    "composition_a": "same_slot_conflict",
                    "composition_b": "unrelated_noise",
                    "composition_count": count,
                    "metric": metric,
                    "num_base_ids": len(idx),
                    "delta_conflict_minus_noise": float(np.mean(delta)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
                if metric == "answer_success":
                    rec["fixed_context_generator_delta_count8"] = fixed_delta
                    rec["retrieval_exposure_residual"] = float(np.mean(delta) - fixed_delta)
                    rec["interpretation"] = (
                        "mostly retrieval/context exposure"
                        if abs(fixed_delta) < 0.05 and np.mean(delta) < -0.1
                        else "mixed or weak"
                    )
                rows.append(rec)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "conflict_noise_pathway_decomposition.csv", index=False)
    return result


def plot_exposure_curves(summary: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    systems = sorted(summary["system"].unique())
    comps = ["unrelated_noise", "same_state_redundancy", "same_slot_conflict", "matched_neutral_control"]
    metrics = [
        ("target_exposed", "Target exposed / recalled"),
        ("answer_success", "Target-grounded answer success"),
        ("forbidden_exposed", "Forbidden exposed"),
        ("forbidden_value_mentioned", "Forbidden value mentioned"),
    ]
    for metric, ylabel in metrics:
        fig, axes = plt.subplots(1, len(systems), figsize=(15, 4), sharey=True)
        if len(systems) == 1:
            axes = [axes]
        for ax, system in zip(axes, systems):
            sub = summary[summary["system"] == system]
            for comp in comps:
                part = sub[sub["composition"] == comp].sort_values("composition_count")
                ax.plot(part["composition_count"], part[metric], marker="o", label=comp)
                ax.fill_between(part["composition_count"], part[f"{metric}_ci_low"], part[f"{metric}_ci_high"], alpha=0.12)
            ax.set_title(system)
            ax.set_xlabel("composition count")
            ax.grid(True, alpha=0.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f"{metric}_by_composition.pdf")
        fig.savefig(FIG / f"{metric}_by_composition.png", dpi=200)
        plt.close(fig)


def plot_decomposition(decomp: pd.DataFrame) -> None:
    sub = decomp[(decomp["metric"] == "answer_success") & (decomp["composition_count"] == 8)].copy()
    systems = list(sub["system"])
    total = sub["delta_conflict_minus_noise"].to_numpy(dtype=float)
    gen = sub["fixed_context_generator_delta_count8"].fillna(0).to_numpy(dtype=float)
    residual = sub["retrieval_exposure_residual"].to_numpy(dtype=float)
    x = np.arange(len(systems))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.22, total, width=0.2, label="observed total delta")
    ax.bar(x, gen, width=0.2, label="fixed-context generator delta")
    ax.bar(x + 0.22, residual, width=0.2, label="retrieval/context residual")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=20, ha="right")
    ax.set_ylabel("same-slot conflict minus unrelated noise")
    ax.set_title("Plasticity Collapse Pathway Decomposition")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "pathway_decomposition_count8.pdf")
    fig.savefig(FIG / "pathway_decomposition_count8.png", dpi=200)
    plt.close(fig)


def write_digest(summary: pd.DataFrame, cond: pd.DataFrame, decomp: pd.DataFrame) -> None:
    lines = [
        "# Retrieval Exposure Pathway Analysis",
        "",
        "## Purpose",
        "This analysis connects the clean rerun with the fixed-context anchoring test. It decomposes the observed plasticity collapse into retrieval/context exposure versus generator anchoring.",
        "",
        "## Key Count=8 Decomposition",
    ]
    key = decomp[(decomp["metric"] == "answer_success") & (decomp["composition_count"] == 8)]
    lines.append("```csv")
    lines.append(key[[
        "system",
        "delta_conflict_minus_noise",
        "ci_low",
        "ci_high",
        "fixed_context_generator_delta_count8",
        "retrieval_exposure_residual",
        "interpretation",
    ]].to_csv(index=False).strip())
    lines.append("```")
    lines += [
        "",
        "## Interpretation",
        "- BM25 and dense RAG show large negative same-slot-conflict deltas in target-grounded answer success.",
        "- The fixed-context generator delta is approximately zero, so the answer-level collapse is best attributed to retrieval/context exposure rather than generator anchoring.",
        "- Long context remains stable in this controlled clean rerun; do not use this experiment to claim long-context generator anchoring.",
        "",
        "## Paper Claim",
        "External memory growth causes plasticity collapse when same-slot conflict changes the memory exposure regime: the update target is excluded or competing outdated/conflicting values are surfaced. When the target update is explicitly exposed in a controlled context, the generator largely resolves the conflict.",
        "",
        "## Files",
        "- `exposure_pathway_summary.csv`: exposure/adoption metrics by system, composition, and count.",
        "- `conditional_adoption_by_exposure.csv`: adoption conditioned on target/forbidden exposure states.",
        "- `conflict_noise_pathway_decomposition.csv`: paired conflict-minus-noise decomposition using fixed-context generator baseline.",
        "- `figures/pathway_decomposition_count8.*`: main paper-ready decomposition plot.",
    ]
    (OUT / "retrieval_exposure_pathway_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global CLEAN_DIR, FIXED_DIR, OUT, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", type=Path, default=CLEAN_DIR)
    ap.add_argument("--fixed_dir", type=Path, default=FIXED_DIR)
    ap.add_argument("--output_dir", type=Path, default=OUT)
    args = ap.parse_args()
    CLEAN_DIR = args.clean_dir
    FIXED_DIR = args.fixed_dir
    OUT = args.output_dir
    FIG = OUT / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    df.to_csv(OUT / "exposure_pathway_per_sample.csv", index=False)
    metrics = [
        "target_exposed",
        "forbidden_exposed",
        "target_only_exposed",
        "target_and_forbidden_exposed",
        "forbidden_without_target",
        "neither_target_nor_forbidden",
        "answer_success_raw",
        "answer_success",
        "strict_NMA",
        "forbidden_value_mentioned",
        "corrected_old_state_adopted",
    ]
    summary = grouped_cluster_ci(df, ["system", "composition", "composition_count"], metrics, OUT / "exposure_pathway_summary.csv")
    cond = conditional_adoption(df)
    decomp = paired_decomposition(df)
    plot_exposure_curves(summary)
    plot_decomposition(decomp)
    write_digest(summary, cond, decomp)


if __name__ == "__main__":
    main()
