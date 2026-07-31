#!/usr/bin/env python3
"""Summarize frozen IAAR transfer across native-4096 embedding backends."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BACKENDS = ["Qwen3-Embedding-8B", "E5-Mistral-7B", "NV-Embed-v2", "Linq-Embed-Mistral"]
METHODS = ["BM25", "Dense RAG", "Fixed hybrid", "RRF", "IAAR-deployable"]
STYLE = {
    "BM25": ("#222222", "o", "-"),
    "Dense RAG": ("#1b5e8a", "s", "--"),
    "Fixed hybrid": ("#d46b08", "^", ":"),
    "RRF": ("#2e7d32", "D", "-."),
    "IAAR-deployable": ("#6a3d9a", "P", "-"),
}


def load_qwen(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame.method.isin(METHODS)].copy()
    return pd.DataFrame(
        {
            "backend": "Qwen3-Embedding-8B",
            "method": frame.method,
            "sample_id": frame.sample_id,
            "base_id": frame.base_id.astype(str),
            "event_group": frame.event_group,
            "composition": frame.composition,
            "count": frame.intensity,
            "alpha": frame.alpha,
            "target_recall": frame.target_recall,
            "forbidden_recall": frame.forbidden_recall,
            "co_exposure": frame.co_exposure_rate,
            "preference_order": frame.retrieval_preference_order,
            "target_mrr": frame.MRR,
        }
    )


def bootstrap(frame: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for backend in BACKENDS:
        part = frame[frame.backend.eq(backend)]
        for baseline in ["BM25", "Dense RAG", "Fixed hybrid", "RRF"]:
            pair = part[part.method.isin(["IAAR-deployable", baseline])]
            for metric in ["preference_order", "target_mrr", "target_recall", "forbidden_recall", "co_exposure"]:
                pivot = pair.groupby(["base_id", "method"])[metric].mean().unstack().dropna()
                differences = pivot["IAAR-deployable"] - pivot[baseline]
                ids = differences.index.to_numpy()
                draws = [float(differences.loc[rng.choice(ids, len(ids), replace=True)].mean()) for _ in range(repeats)]
                rows.append(
                    {
                        "backend": backend,
                        "comparison": f"IAAR-deployable vs {baseline}",
                        "metric": metric,
                        "difference": float(differences.mean()),
                        "ci95_low": float(np.quantile(draws, 0.025)),
                        "ci95_high": float(np.quantile(draws, 0.975)),
                        "num_base_ids": len(ids),
                        "bootstrap_unit": "base_id",
                        "bootstrap_repeats": repeats,
                        "seed": seed,
                    }
                )
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    x = np.arange(len(BACKENDS))
    for method in METHODS:
        part = summary[summary.method.eq(method)].set_index("backend").reindex(BACKENDS)
        color, marker, linestyle = STYLE[method]
        for axis, metric in zip(axes, ["preference_order", "target_mrr"]):
            axis.plot(x, part[metric], color=color, marker=marker, linestyle=linestyle,
                      linewidth=1.6, markersize=5.5, markerfacecolor="white", label=method)
    labels = ["Qwen3", "E5", "NV", "Linq"]
    for axis, title in zip(axes, ["Preference ordering", "Target MRR"]):
        axis.set_xticks(x, labels)
        axis.set_ylim(0.35, 0.88)
        axis.set_title(title, fontweight="bold")
        axis.grid(True, color="#bdbdbd", alpha=0.45, linewidth=0.6)
        axis.set_xlabel("Dense embedding backend")
    axes[0].set_ylabel("Retrieval score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--e5", type=Path, required=True)
    parser.add_argument("--nv", type=Path, required=True)
    parser.add_argument("--linq", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bootstrap_repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.concat(
        [load_qwen(args.qwen)]
        + [pd.read_csv(path).assign(base_id=lambda x: x.base_id.astype(str)) for path in [args.e5, args.nv, args.linq]],
        ignore_index=True,
    )
    frame.to_csv(args.output_dir / "iaar_encoder_swap_per_sample.csv", index=False)
    summary = frame.groupby(["backend", "method"], as_index=False).agg(
        num_samples=("sample_id", "size"), preference_order=("preference_order", "mean"),
        target_mrr=("target_mrr", "mean"), target_recall=("target_recall", "mean"),
        forbidden_recall=("forbidden_recall", "mean"), co_exposure=("co_exposure", "mean"),
        mean_alpha=("alpha", "mean"),
    )
    summary["backend"] = pd.Categorical(summary.backend, BACKENDS, ordered=True)
    summary["method"] = pd.Categorical(summary.method, METHODS, ordered=True)
    summary = summary.sort_values(["backend", "method"])
    summary.to_csv(args.output_dir / "iaar_encoder_swap_summary.csv", index=False)
    boot = bootstrap(frame, args.bootstrap_repeats, args.seed)
    boot.to_csv(args.output_dir / "iaar_encoder_swap_bootstrap.csv", index=False)
    alphas = frame[frame.method.eq("IAAR-deployable")].groupby(
        ["backend", "event_group", "alpha"], as_index=False
    ).size().rename(columns={"size": "num_samples"})
    alphas.to_csv(args.output_dir / "iaar_encoder_swap_alpha_distribution.csv", index=False)
    plot(summary, args.output_dir / "figures/iaar_encoder_swap")

    key = boot[(boot.metric == "preference_order") & boot.comparison.eq("IAAR-deployable vs Fixed hybrid")]
    lines = [
        "# Frozen IAAR encoder-swap audit", "",
        "The paper-cutoff Qwen-trained deployable router is frozen and transferred without retraining.",
        "All runs use native unprojected 4096-dimensional embeddings, per-query min-max fusion, alpha in {0,.25,.5,.75,1}, and the same 10-base test split.", "",
        "## IAAR minus fixed-hybrid preference ordering", "",
    ]
    for row in key.itertuples(index=False):
        lines.append(f"- {row.backend}: {row.difference:+.3f} (95% base-cluster CI [{row.ci95_low:+.3f}, {row.ci95_high:+.3f}]).")
    lines += ["", "## Interpretation", "",
              "The experiment tests frozen-router transfer, not encoder-specific retraining. Failure to transfer indicates calibration dependence of the Qwen-trained IAAR features and does not imply that adaptive retrieval is impossible for another encoder."]
    (args.output_dir / "iaar_encoder_swap_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
