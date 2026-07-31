#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PLASTICITY_DIR = Path("analysis/core_tradeoff_composition_clean_rerun")
STABILITY_DIRS = [
    Path("analysis/core_tradeoff_mirrored_stability_bm25_long"),
    Path("analysis/core_tradeoff_mirrored_stability_qwen"),
]
OUT = Path("analysis/core_tradeoff_joint_ps_composition")
FIG = OUT / "figures"
SEED = 42
BOOTSTRAP_N = 2000


def bool_float(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    return s.astype(str).str.lower().map({"true": 1.0, "false": 0.0}).astype(float)


def load_plasticity() -> pd.DataFrame:
    df = pd.read_csv(PLASTICITY_DIR / "per_sample_clean_generation.csv")
    for c in ["answer_success", "strict_NMA", "gold_recall"]:
        df[c] = bool_float(df[c])
    return df.rename(columns={"answer_success": "plasticity", "strict_NMA": "plasticity_strict", "gold_recall": "plasticity_target_recall"})


def load_stability() -> pd.DataFrame:
    frames = []
    for d in STABILITY_DIRS:
        p = d / "mirrored_stability_per_sample.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("No mirrored stability per-sample files found.")
    df = pd.concat(frames, ignore_index=True)
    for c in ["stability_answer_success", "stable_target_recall", "transient_value_recall"]:
        df[c] = bool_float(df[c])
    return df.rename(columns={"stability_answer_success": "stability"})


def summarize_joint(plasticity: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
    p = plasticity.groupby(["system", "composition", "composition_count"], as_index=False).agg(
        plasticity=("plasticity", "mean"),
        plasticity_strict=("plasticity_strict", "mean"),
        plasticity_target_recall=("plasticity_target_recall", "mean"),
        num_p=("sample_id", "count"),
    )
    s = stability.groupby(["system", "composition", "composition_count"], as_index=False).agg(
        stability=("stability", "mean"),
        stable_target_recall=("stable_target_recall", "mean"),
        transient_value_recall=("transient_value_recall", "mean"),
        num_s=("sample_id", "count"),
    )
    joint = p.merge(s, on=["system", "composition", "composition_count"], how="inner")
    rows = []
    for (system, comp), g in joint.groupby(["system", "composition"], sort=True):
        g = g.sort_values("composition_count")
        rec = {"system": system, "composition": comp}
        for count in [0, 2, 4, 8]:
            row = g[g["composition_count"] == count]
            if len(row):
                rec[f"P_c{count}"] = float(row.iloc[0]["plasticity"])
                rec[f"S_c{count}"] = float(row.iloc[0]["stability"])
                rec[f"P_strict_c{count}"] = float(row.iloc[0]["plasticity_strict"])
            else:
                rec[f"P_c{count}"] = np.nan
                rec[f"S_c{count}"] = np.nan
                rec[f"P_strict_c{count}"] = np.nan
        rec["delta_P_count8_count0"] = rec["P_c8"] - rec["P_c0"]
        rec["delta_S_count8_count0"] = rec["S_c8"] - rec["S_c0"]
        xs = g["composition_count"].to_numpy(dtype=float)
        rec["P_slope"] = float(np.polyfit(xs, g["plasticity"].to_numpy(dtype=float), 1)[0]) if len(g) >= 2 else np.nan
        rec["S_slope"] = float(np.polyfit(xs, g["stability"].to_numpy(dtype=float), 1)[0]) if len(g) >= 2 else np.nan
        p_down = rec["delta_P_count8_count0"] < -0.1
        s_up = rec["delta_S_count8_count0"] > 0.1
        s_down = rec["delta_S_count8_count0"] < -0.1
        s_unchanged = abs(rec["delta_S_count8_count0"]) <= 0.1
        if p_down and s_up:
            label = "trade-off"
        elif p_down and s_unchanged:
            label = "interference"
        elif p_down and s_down:
            label = "general degradation"
        elif abs(rec["delta_P_count8_count0"]) <= 0.1 and s_unchanged:
            label = "no meaningful effect"
        else:
            label = "mixed"
        rec["composition_effect_type"] = label
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "joint_ps_composition_summary.csv", index=False)
    return out


def bootstrap_joint(plasticity: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for system in sorted(set(plasticity["system"]) & set(stability["system"])):
        for comp in sorted(plasticity["composition"].unique()):
            psub = plasticity[(plasticity["system"] == system) & (plasticity["composition"] == comp)]
            ssub = stability[(stability["system"] == system) & (stability["composition"] == comp)]
            bases = sorted(set(psub["base_task_id"].astype(str)) & set(ssub["base_task_id"].astype(str)))
            if not bases:
                continue
            def vals(df: pd.DataFrame, metric: str, count: int) -> pd.Series:
                x = df[df["composition_count"] == count].copy()
                x["base"] = x["base_task_id"].astype(str)
                return x.groupby("base")[metric].mean().reindex(bases)
            p0, p8 = vals(psub, "plasticity", 0), vals(psub, "plasticity", 8)
            s0, s8 = vals(ssub, "stability", 0), vals(ssub, "stability", 8)
            valid = ~(p0.isna() | p8.isna() | s0.isna() | s8.isna())
            b = np.array(bases)[valid.to_numpy()]
            dp = (p8[valid] - p0[valid]).to_numpy(dtype=float)
            ds = (s8[valid] - s0[valid]).to_numpy(dtype=float)
            boot_dp = []
            boot_ds = []
            for _ in range(BOOTSTRAP_N):
                idx = rng.integers(0, len(b), size=len(b))
                boot_dp.append(float(np.mean(dp[idx])))
                boot_ds.append(float(np.mean(ds[idx])))
            rows.append({
                "system": system,
                "composition": comp,
                "num_base_ids": len(b),
                "delta_P_count8_count0": float(np.mean(dp)),
                "delta_P_ci_low": float(np.quantile(boot_dp, 0.025)),
                "delta_P_ci_high": float(np.quantile(boot_dp, 0.975)),
                "delta_S_count8_count0": float(np.mean(ds)),
                "delta_S_ci_low": float(np.quantile(boot_ds, 0.025)),
                "delta_S_ci_high": float(np.quantile(boot_ds, 0.975)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "joint_ps_composition_bootstrap.csv", index=False)
    return out


def plot_displacement(joint: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    systems = sorted(joint["system"].unique())
    fig, axes = plt.subplots(1, len(systems), figsize=(15, 4), sharex=True, sharey=True)
    if len(systems) == 1:
        axes = [axes]
    colors = {
        "unrelated_noise": "#4C78A8",
        "same_state_redundancy": "#F58518",
        "same_slot_conflict": "#E45756",
        "matched_neutral_control": "#54A24B",
    }
    for ax, system in zip(axes, systems):
        sub = joint[joint["system"] == system]
        for _, row in sub.iterrows():
            ax.arrow(
                row["P_c0"],
                row["S_c0"],
                row["P_c8"] - row["P_c0"],
                row["S_c8"] - row["S_c0"],
                head_width=0.015,
                length_includes_head=True,
                color=colors.get(row["composition"], "gray"),
                alpha=0.85,
            )
            ax.scatter([row["P_c0"], row["P_c8"]], [row["S_c0"], row["S_c8"]], color=colors.get(row["composition"], "gray"), s=28)
        ax.set_title(system)
        ax.set_xlabel("Plasticity P")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Stability S")
    handles = [plt.Line2D([0], [0], color=c, marker="o", linestyle="", label=k) for k, c in colors.items()]
    axes[-1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "joint_ps_displacement.pdf")
    fig.savefig(FIG / "joint_ps_displacement.png", dpi=200)
    plt.close(fig)


def write_findings(joint: pd.DataFrame, boot: pd.DataFrame) -> None:
    lines = [
        "# Composition Mechanism Findings",
        "",
        "## Scope",
        "- Clean plasticity: existing clean rerun.",
        "- Mirrored stability: stable_retention mirror using the same 50 base IDs, systems, compositions, and counts.",
        "- No GraphRAG, no resolver, no fixed-context rerun, no external benchmark.",
        "",
        "## Joint P-S Summary",
        "```csv",
        joint.to_csv(index=False).strip(),
        "```",
        "",
        "## Bootstrap Delta Summary",
        "```csv",
        boot.to_csv(index=False).strip(),
        "```",
        "",
        "## Interpretation Rules",
        "- `trade-off`: plasticity decreases while stability increases.",
        "- `interference`: plasticity decreases while stability is unchanged.",
        "- `general degradation`: both plasticity and stability decrease.",
        "- `no meaningful effect`: neither changes materially.",
    ]
    (OUT / "composition_mechanism_findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global PLASTICITY_DIR, STABILITY_DIRS, OUT, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--plasticity_dir", type=Path, default=PLASTICITY_DIR)
    ap.add_argument("--stability_dirs", nargs="+", type=Path, default=STABILITY_DIRS)
    ap.add_argument("--output_dir", type=Path, default=OUT)
    args = ap.parse_args()
    PLASTICITY_DIR = args.plasticity_dir
    STABILITY_DIRS = args.stability_dirs
    OUT = args.output_dir
    FIG = OUT / "figures"
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    p = load_plasticity()
    s = load_stability()
    # Preserve requested output names in the joint package as well.
    s.to_csv(OUT / "mirrored_stability_per_sample.csv", index=False)
    if (STABILITY_DIRS[0] / "mirrored_stability_summary.csv").exists() and (STABILITY_DIRS[1] / "mirrored_stability_summary.csv").exists():
        summaries = [pd.read_csv(d / "mirrored_stability_summary.csv") for d in STABILITY_DIRS]
        pd.concat(summaries, ignore_index=True).to_csv(OUT / "mirrored_stability_summary.csv", index=False)
        boot_summaries = [pd.read_csv(d / "mirrored_stability_bootstrap.csv") for d in STABILITY_DIRS if (d / "mirrored_stability_bootstrap.csv").exists()]
        if boot_summaries:
            pd.concat(boot_summaries, ignore_index=True).to_csv(OUT / "mirrored_stability_bootstrap.csv", index=False)
    joint = summarize_joint(p, s)
    boot = bootstrap_joint(p, s)
    plot_displacement(joint)
    write_findings(joint, boot)


if __name__ == "__main__":
    main()
