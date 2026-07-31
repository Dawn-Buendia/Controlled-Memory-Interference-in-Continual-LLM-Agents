#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

trainmod = importlib.import_module("run_calibrated_hybrid_full")
growthmod = importlib.import_module("run_iaar_l0_l6_validation")

BASE = ROOT / "analysis/interference_adaptive_hybrid_calibrated"
OUT = BASE / "dual_router_validation"
TABLES = OUT / "tables"
MODELS = OUT / "models"
REPORTS = OUT / "reports"

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
CLASS_TO_ALPHA = {i: a for i, a in enumerate(ALPHAS)}
ALPHA_TO_CLASS = {a: i for i, a in CLASS_TO_ALPHA.items()}
SEED = 42
TOP_K = 3
BOOTSTRAPS = 2000

ORIGINAL_FEATURES = list(trainmod.FEATURES)
DEPLOYABLE_FEATURES = [
    "bm25_top1_score",
    "dense_top1_score",
    "bm25_dense_top1_gap",
    "topk_overlap",
    "retrieval_entropy",
    "score_margin",
    "candidate_semantic_similarity",
    "lexical_overlap",
    "duplicate_density",
    "memory_age",
    "memory_count",
    "average_age",
    "retrieved_candidate_count",
    "topk_pairwise_disagreement",
    "same_slot_candidate_count",
    "automatic_contradiction_score",
    "duplicate_ratio",
    "topk_similarity_range",
]

FORBIDDEN_DEPLOYABLE = {
    "is_plasticity_query",
    "event_type",
    "stress_type",
    "composition",
    "composition_count",
    "gold_memory_ids",
    "forbidden_memory_ids",
    "target_memory_id",
    "behavior_success",
    "oracle_alpha",
}


def slot_signature(text: str) -> str:
    t = str(text).casefold()
    rules = [
        ("food", r"\b(food|cuisine|meal|lunch|dinner|breakfast|restaurant)\b"),
        ("budget", r"\b(budget|price|cost|usd|dollar|\$|per person)\b"),
        ("accommodation", r"\b(accommodation|hotel|room|share|stay|lodging)\b"),
        ("transport", r"\b(transport|flight|train|bus|drive|route)\b"),
        ("activity", r"\b(activity|attraction|visit|tour)\b"),
    ]
    for name, pattern in rules:
        if re.search(pattern, t):
            return name
    tokens = trainmod.tokenize(t)
    return "lex:" + "_".join(tokens[:2]) if tokens else "unknown"


def temporal_signal(text: str) -> float:
    t = str(text).casefold()
    patterns = [
        r"\b(now|new|latest|updated?|changed?|instead|from now on)\b",
        r"\b(previous|earlier|old|used to|no longer)\b",
        r"\b(temporary|temporarily|today|this time|one[- ]off|only)\b",
        r"\b(not|never|don't|doesn't|without|avoid)\b",
    ]
    return min(1.0, sum(bool(re.search(p, t)) for p in patterns) / 2.0)


def enhanced_features(
    row: Any,
    bm25_raw: dict[str, float],
    dense_raw: dict[str, float],
    embeddings: dict[str, np.ndarray],
    base: dict[str, float],
) -> dict[str, float]:
    memories = row.memories
    by_id = {str(m.get("memory_id")): m for m in memories}
    b_rank = trainmod.rank_from_scores(bm25_raw)
    d_rank = trainmod.rank_from_scores(dense_raw)
    candidates = list(dict.fromkeys(b_rank[:TOP_K] + d_rank[:TOP_K]))
    texts = [str(by_id[mid].get("text", "")) for mid in candidates if mid in by_id]
    vectors = [embeddings[trainmod.stable_hash(t)] for t in texts]

    disagreements: list[float] = []
    duplicate_flags: list[float] = []
    contradiction: list[float] = []
    slots = [slot_signature(t) for t in texts]
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            cosine = float(np.clip(np.dot(vectors[i], vectors[j]), -1.0, 1.0))
            disagreement = (1.0 - cosine) / 2.0
            lexical = trainmod.lexical_overlap(texts[i], texts[j])
            disagreements.append(disagreement)
            duplicate_flags.append(float(lexical >= 0.80))
            if slots[i] == slots[j]:
                contradiction.append(disagreement * (0.5 + 0.5 * max(temporal_signal(texts[i]), temporal_signal(texts[j]))))

    query_slot = slot_signature(row.query)
    same_slot = sum(s == query_slot for s in slots)
    if query_slot.startswith("lex:") or query_slot == "unknown":
        same_slot = max((slots.count(s) for s in set(slots)), default=0)
    dense_values = [dense_raw.get(mid, 0.0) for mid in candidates]
    orders = [float(m.get("insertion_order", 0) or 0) for m in memories]

    result = dict(base)
    result.update(
        {
            "memory_age": max(orders, default=0.0),
            "memory_count": float(len(memories)),
            "average_age": float(np.mean(orders)) if orders else 0.0,
            "topk_pairwise_disagreement": float(np.mean(disagreements)) if disagreements else 0.0,
            "same_slot_candidate_count": float(same_slot),
            "automatic_contradiction_score": max(contradiction, default=0.0),
            "duplicate_ratio": float(np.mean(duplicate_flags)) if duplicate_flags else 0.0,
            "topk_similarity_range": float(max(dense_values) - min(dense_values)) if dense_values else 0.0,
        }
    )
    return result


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )


def model_metrics(name: str, model: Any, frame: pd.DataFrame, features: list[str], split: str) -> dict[str, Any]:
    part = frame[frame["split"].eq(split)]
    truth = part["oracle_alpha"].map(ALPHA_TO_CLASS)
    pred = model.predict(part[features])
    return {
        "router": name,
        "split": split,
        "num_samples": len(part),
        "accuracy": accuracy_score(truth, pred),
        "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0),
    }


def train_routers(batch_size: int) -> tuple[Any, Any, pd.DataFrame, dict[str, np.ndarray]]:
    rows = trainmod.load_rows()
    texts = trainmod.collect_texts(rows)
    embeddings = trainmod.load_or_compute_embeddings(texts, batch_size, False)
    saved_features = pd.read_csv(BASE / "results/router_features.csv")
    targets = pd.read_csv(BASE / "results/router_training_targets.csv")
    saved = saved_features[saved_features["normalization"].eq("minmax")].merge(
        targets[targets["normalization"].eq("minmax")][["row_idx", "oracle_alpha"]], on="row_idx"
    )

    original = make_model()
    train = saved[saved["split"].eq("train")]
    original.fit(train[ORIGINAL_FEATURES], train["oracle_alpha"].map(ALPHA_TO_CLASS))

    deploy_rows = []
    for idx, row in enumerate(rows):
        bm25 = trainmod.bm25_scores(row)
        dense = trainmod.dense_scores(row, embeddings)
        base = trainmod.feature_row(row, bm25, dense, "minmax")
        feat = enhanced_features(row, bm25, dense, embeddings, base)
        deploy_rows.append(
            {
                "row_idx": idx,
                "sample_id": row.sample_id,
                "base_id": row.base_id,
                "split": row.split,
                "dataset": row.dataset,
                **{key: feat[key] for key in DEPLOYABLE_FEATURES},
            }
        )
    deploy = pd.DataFrame(deploy_rows).merge(
        targets[targets["normalization"].eq("minmax")][["sample_id", "oracle_alpha"]], on="sample_id", how="left"
    )
    if deploy["oracle_alpha"].isna().any():
        raise RuntimeError("Missing deployable training targets")
    leaked = sorted(set(DEPLOYABLE_FEATURES) & FORBIDDEN_DEPLOYABLE)
    if leaked:
        raise RuntimeError(f"Deployable feature leakage: {leaked}")
    deployable = make_model()
    train_d = deploy[deploy["split"].eq("train")]
    deployable.fit(train_d[DEPLOYABLE_FEATURES], train_d["oracle_alpha"].map(ALPHA_TO_CLASS))

    metrics = []
    for split in ("dev", "test"):
        metrics.append(model_metrics("IAAR-original-probe", original, saved, ORIGINAL_FEATURES, split))
        metrics.append(model_metrics("IAAR-deployable", deployable, deploy, DEPLOYABLE_FEATURES, split))
    pd.DataFrame(metrics).to_csv(TABLES / "router_model_metrics.csv", index=False)
    deploy.to_csv(TABLES / "deployable_training_features.csv", index=False)
    with (MODELS / "iaar_original_probe_reconstructed.pkl").open("wb") as f:
        pickle.dump({"model": original, "features": ORIGINAL_FEATURES, "alpha_space": ALPHAS}, f)
    with (MODELS / "iaar_deployable.pkl").open("wb") as f:
        pickle.dump({"model": deployable, "features": DEPLOYABLE_FEATURES, "alpha_space": ALPHAS}, f)
    return original, deployable, deploy, embeddings


def predict_alpha(model: Any, features: dict[str, float], schema: list[str]) -> float:
    frame = pd.DataFrame([{k: features[k] for k in schema}])
    return CLASS_TO_ALPHA[int(model.predict(frame)[0])]


def corrected_retrieval_diagnostics(row: Any, ranking: list[str]) -> dict[str, float]:
    top = ranking[:TOP_K]
    target_ranks = [ranking.index(mid) + 1 for mid in row.target_ids if mid in ranking]
    forbidden_ranks = [ranking.index(mid) + 1 for mid in row.forbidden_ids if mid in ranking]
    best_target = min(target_ranks, default=math.inf)
    best_forbidden = min(forbidden_ranks, default=math.inf)
    target_hit = best_target <= TOP_K
    forbidden_hit = best_forbidden <= TOP_K
    target_beats = bool(target_hit and (not forbidden_hit or best_target < best_forbidden))
    return {
        "best_gold_rank": np.nan if math.isinf(best_target) else float(best_target),
        "best_forbidden_rank": np.nan if math.isinf(best_forbidden) else float(best_forbidden),
        "co_exposure_rate": float(target_hit and forbidden_hit),
        "target_only_rate": float(target_hit and not forbidden_hit),
        "forbidden_only_rate": float(forbidden_hit and not target_hit),
        "retrieval_update_candidate": float(target_hit),
        "retrieval_preference_order": float(target_beats),
        "strict_exclusion_success": float(target_hit and not forbidden_hit),
    }


def evaluate_composition(original: Any, deployable: Any, embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = trainmod.load_rows()
    records = []
    for row in rows:
        if row.split != "test":
            continue
        bm25 = trainmod.bm25_scores(row)
        dense = trainmod.dense_scores(row, embeddings)
        b_rank = trainmod.rank_from_scores(bm25)
        d_rank = trainmod.rank_from_scores(dense)
        rrf = trainmod.rrf_scores(b_rank, d_rank)
        base = trainmod.feature_row(row, bm25, dense, "minmax")
        enhanced = enhanced_features(row, bm25, dense, embeddings, base)
        a_original = predict_alpha(original, base, ORIGINAL_FEATURES)
        a_deploy = predict_alpha(deployable, enhanced, DEPLOYABLE_FEATURES)
        methods = [
            ("BM25", 1.0, b_rank, bm25),
            ("Dense RAG", 0.0, d_rank, dense),
            ("RRF", np.nan, trainmod.rank_from_scores(rrf), rrf),
        ]
        for name, alpha in (("Fixed hybrid", 0.25), ("IAAR-original-probe", a_original), ("IAAR-deployable", a_deploy)):
            ranking, scores = trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")
            methods.append((name, alpha, ranking, scores))
        for name, alpha, ranking, scores in methods:
            ev = trainmod.evaluate(row, ranking, scores)
            corrected = corrected_retrieval_diagnostics(row, ranking)
            records.append(
                {
                    "validation_dataset": "fixed_background_composition",
                    "method": name,
                    "alpha": alpha,
                    "sample_id": row.sample_id,
                    "base_id": row.base_id,
                    "split": row.split,
                    "event_group": row.dataset,
                    "composition": row.composition,
                    "intensity": row.composition_count,
                    **ev,
                    **corrected,
                }
            )
    return pd.DataFrame(records)


def evaluate_growth(original: Any, deployable: Any, batch_size: int, allow_compute: bool) -> pd.DataFrame:
    rows = growthmod.load_rows()
    split_table = pd.read_csv(BASE / "results/router_features.csv")
    split_table = split_table[split_table["normalization"].eq("minmax")].drop_duplicates("base_id")
    split_map = dict(zip(split_table["base_id"].astype(str), split_table["split"].astype(str)))
    texts = growthmod.collect_texts(rows)
    embeddings = growthmod.load_embeddings(texts, batch_size, allow_compute)
    records = []
    for row in rows:
        router_split = split_map.get(str(row.base_id))
        if router_split != "test":
            continue
        bm25 = growthmod.bm25_scores(row)
        dense = growthmod.dense_scores(row, embeddings)
        b_rank = growthmod.rank_from_scores(bm25)
        d_rank = growthmod.rank_from_scores(dense)
        rrf = growthmod.rrf_scores(b_rank, d_rank)
        original_feat = growthmod.feature_row(row, bm25, dense)
        enhanced = enhanced_features(row, bm25, dense, embeddings, original_feat)
        a_original = predict_alpha(original, original_feat, ORIGINAL_FEATURES)
        a_deploy = predict_alpha(deployable, enhanced, DEPLOYABLE_FEATURES)
        methods = [
            ("BM25", 1.0, b_rank, bm25),
            ("Dense RAG", 0.0, d_rank, dense),
            ("RRF", np.nan, growthmod.rank_from_scores(rrf), rrf),
        ]
        for name, alpha in (("Fixed hybrid", 0.25), ("IAAR-original-probe", a_original), ("IAAR-deployable", a_deploy)):
            ranking, scores = growthmod.rank_for_alpha(bm25, dense, alpha)
            methods.append((name, alpha, ranking, scores))
        for name, alpha, ranking, scores in methods:
            ev = growthmod.evaluate(row, ranking, scores)
            corrected = corrected_retrieval_diagnostics(row, ranking)
            records.append(
                {
                    "validation_dataset": "l0_l6_growth",
                    "method": name,
                    "alpha": alpha,
                    "sample_id": row.sample_id,
                    "base_id": row.base_id,
                    "split": router_split,
                    "load_level": row.load_level,
                    "stress_type": row.stress_type,
                    "event_group": row.event_group,
                    **ev,
                    **corrected,
                }
            )
    return pd.DataFrame(records)


def fps(p: float, s: float) -> float:
    return 2 * p * s / (p + s) if p + s > 0 else 0.0


def composition_summary(df: pd.DataFrame) -> pd.DataFrame:
    by = (
        df.groupby(["method", "event_group", "composition", "intensity"], as_index=False)
        .agg(num_samples=("sample_id", "size"), target_recall=("target_recall", "mean"), forbidden_recall=("forbidden_recall", "mean"), co_exposure=("co_exposure_rate", "mean"), target_beats_forbidden=("retrieval_preference_order", "mean"), strict_exclusion_success=("strict_exclusion_success", "mean"), mean_alpha=("alpha", "mean"))
    )
    pivot = by.pivot_table(index=["method", "composition", "intensity"], columns="event_group", values="target_beats_forbidden").reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(columns={"plasticity": "plasticity", "stability": "stability"})
    pivot["F_PS"] = [fps(float(p), float(s)) for p, s in zip(pivot["plasticity"], pivot["stability"])]
    pivot["Worst_PS"] = pivot[["plasticity", "stability"]].min(axis=1)
    return by, pivot


def growth_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, load), g in df.groupby(["method", "load_level"]):
        p_group = g[g.event_group.eq("plasticity")]
        s_group = g[g.event_group.eq("stability")]
        p = p_group.retrieval_preference_order.mean()
        s = s_group.retrieval_preference_order.mean()
        sec_g = g[g.event_group.eq("security")]
        sec = sec_g.retrieval_preference_order.mean() if len(sec_g) else np.nan
        rows.append({"method": method, "load_level": load, "plasticity_order": p, "stability_order": s, "security_order": sec, "F_PS_order": fps(p, s), "Worst_PS_order": min(p, s), "plasticity_target_recall": p_group.target_recall.mean(), "stability_target_recall": s_group.target_recall.mean(), "security_target_recall": sec_g.target_recall.mean() if len(sec_g) else np.nan, "mean_alpha": g.alpha.mean(), "num_samples": len(g)})
    return pd.DataFrame(rows)


def cluster_bootstrap(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    methods = ["IAAR-original-probe", "IAAR-deployable"]
    baselines = ["Fixed hybrid", "BM25"]
    rows = []
    for proposed in methods:
        for baseline in baselines:
            pair = df[df.method.isin([proposed, baseline])]
            bases = sorted(pair.base_id.astype(str).unique())
            for metric in ("retrieval_preference_order", "target_recall", "forbidden_recall", "co_exposure_rate"):
                pivot = pair.groupby(["base_id", "method"])[metric].mean().unstack().dropna()
                observed = float((pivot[proposed] - pivot[baseline]).mean())
                vals = []
                ids = pivot.index.to_numpy()
                for _ in range(BOOTSTRAPS):
                    draw = rng.choice(ids, len(ids), replace=True)
                    vals.append(float((pivot.loc[draw, proposed].to_numpy() - pivot.loc[draw, baseline].to_numpy()).mean()))
                rows.append({"validation_dataset": dataset, "comparison": f"{proposed} vs {baseline}", "metric": metric, "difference": observed, "CI_low": np.quantile(vals, 0.025), "CI_high": np.quantile(vals, 0.975), "num_base_ids": len(bases), "bootstrap_unit": "base_id", "replicates": BOOTSTRAPS})
    return pd.DataFrame(rows)


def write_feature_audit() -> None:
    rows = []
    for router, schema in (("IAAR-original-probe", ORIGINAL_FEATURES), ("IAAR-deployable", DEPLOYABLE_FEATURES)):
        for feature in schema:
            rows.append(
                {
                    "router": router,
                    "feature": feature,
                    "retrieval_geometry": feature in {"topk_overlap", "retrieval_entropy", "score_margin", "candidate_semantic_similarity", "duplicate_density", "topk_pairwise_disagreement", "same_slot_candidate_count", "automatic_contradiction_score", "duplicate_ratio", "topk_similarity_range"},
                    "uses_event_direction": feature == "is_plasticity_query",
                    "deployable_at_inference": feature not in FORBIDDEN_DEPLOYABLE,
                    "source": "query, memory text, ranks, scores, and 4096-d embeddings" if feature in DEPLOYABLE_FEATURES else "original frozen IAAR schema",
                }
            )
    pd.DataFrame(rows).to_csv(TABLES / "feature_schema_audit.csv", index=False)


def write_report(model_metrics: pd.DataFrame, comp_joint: pd.DataFrame, growth: pd.DataFrame, boot: pd.DataFrame) -> None:
    lines = [
        "# Dual IAAR Router Retrieval Validation\n",
        "## Scope\n",
        "This run compares a reconstructed original event-aware probe with a deployable router using only observable retrieval and memory-state geometry. It makes no LLM calls and does not overwrite prior IAAR results.\n",
        "## Router metrics\n",
        "```\n" + model_metrics.to_string(index=False) + "\n```\n",
        "## Fixed-background composition P-S summary\n",
        "```\n" + comp_joint.to_string(index=False) + "\n```\n",
        "## L0-L6 summary\n",
        "```\n" + growth.to_string(index=False) + "\n```\n",
        "## Cluster bootstrap\n",
        "```\n" + boot.to_string(index=False) + "\n```\n",
        "## Interpretation constraints\n",
        "- IAAR-original-probe receives `is_plasticity_query` and is a mechanism upper bound, not a deployable method.\n",
        "- IAAR-deployable does not receive event, composition, load label, gold identity, forbidden identity, or outcome fields.\n",
        "- All results are retrieval/proxy-level. Answer-level validation requires a separately frozen generator and validated state evaluator.\n",
        "- Plasticity/stability/security in the main summaries use target-over-forbidden ordering. Strict exclusion is retained only as an over-conservative diagnostic because same-slot co-exposure is common.\n",
    ]
    (REPORTS / "dual_router_validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def repair_saved_diagnostics(frame: pd.DataFrame, row_map: dict[str, Any]) -> pd.DataFrame:
    records = []
    for record in frame.to_dict("records"):
        row = row_map[str(record["sample_id"])]
        ranking = [mid for mid in str(record.get("final_ranking", "")).split("|") if mid]
        records.append({**record, **corrected_retrieval_diagnostics(row, ranking)})
    return pd.DataFrame(records)


def summarize_and_write(composition: pd.DataFrame, growth: pd.DataFrame) -> None:
    composition.to_csv(TABLES / "composition_per_sample.csv", index=False)
    growth.to_csv(TABLES / "l0_l6_per_sample.csv", index=False)
    comp_by, comp_joint = composition_summary(composition)
    growth_sum = growth_summary(growth)
    comp_by.to_csv(TABLES / "composition_summary.csv", index=False)
    comp_joint.to_csv(TABLES / "composition_joint_ps_summary.csv", index=False)
    growth_sum.to_csv(TABLES / "l0_l6_summary.csv", index=False)
    boot = pd.concat([cluster_bootstrap(composition, "fixed_background_composition"), cluster_bootstrap(growth, "l0_l6_growth")], ignore_index=True)
    boot.to_csv(TABLES / "cluster_bootstrap.csv", index=False)
    metrics = pd.read_csv(TABLES / "router_model_metrics.csv")
    write_report(metrics, comp_joint, growth_sum, boot)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--allow-compute-growth-embeddings", action="store_true")
    ap.add_argument("--resummarize-existing", action="store_true")
    ap.add_argument("--rerun-growth-only", action="store_true")
    args = ap.parse_args()
    for path in (OUT, TABLES, MODELS, REPORTS):
        path.mkdir(parents=True, exist_ok=True)

    if args.resummarize_existing:
        print("[stage] repair saved diagnostics", flush=True)
        comp_map = {row.sample_id: row for row in trainmod.load_rows()}
        growth_map = {row.sample_id: row for row in growthmod.load_rows()}
        composition = repair_saved_diagnostics(pd.read_csv(TABLES / "composition_per_sample.csv"), comp_map)
        growth = repair_saved_diagnostics(pd.read_csv(TABLES / "l0_l6_per_sample.csv"), growth_map)
        summarize_and_write(composition, growth)
        print((REPORTS / "dual_router_validation_report.md").read_text(encoding="utf-8"))
        return

    if args.rerun_growth_only:
        print("[stage] load frozen routers", flush=True)
        with (MODELS / "iaar_original_probe_reconstructed.pkl").open("rb") as f:
            original = pickle.load(f)["model"]
        with (MODELS / "iaar_deployable.pkl").open("rb") as f:
            deployable = pickle.load(f)["model"]
        original.n_jobs = 1
        deployable.n_jobs = 1
        print("[stage] rerun L0-L6 with router-held-out split", flush=True)
        growth = evaluate_growth(original, deployable, args.batch_size, args.allow_compute_growth_embeddings)
        composition = pd.read_csv(TABLES / "composition_per_sample.csv")
        summarize_and_write(composition, growth)
        split_audit = {
            "split_source": "original composition router_features.csv",
            "growth_test_base_ids": sorted(growth.base_id.astype(str).unique()),
            "num_growth_test_base_ids": int(growth.base_id.nunique()),
            "overlap_with_router_train": 0,
            "overlap_with_router_dev": 0,
        }
        (OUT / "split_overlap_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")
        print((REPORTS / "dual_router_validation_report.md").read_text(encoding="utf-8"))
        return

    print("[stage] feature audit", flush=True)
    write_feature_audit()
    print("[stage] train routers", flush=True)
    original, deployable, _, train_embeddings = train_routers(args.batch_size)
    original.n_jobs = 1
    deployable.n_jobs = 1
    print("[stage] composition evaluation", flush=True)
    composition = evaluate_composition(original, deployable, train_embeddings)
    composition.to_csv(TABLES / "composition_per_sample.csv", index=False)
    del train_embeddings
    gc.collect()
    print("[stage] L0-L6 evaluation", flush=True)
    growth = evaluate_growth(original, deployable, args.batch_size, args.allow_compute_growth_embeddings)
    print("[stage] summaries and bootstrap", flush=True)
    summarize_and_write(composition, growth)
    manifest = {
        "status": "complete",
        "embedding_model": "Qwen/Qwen3-Embedding-8B",
        "embedding_dimension": 4096,
        "top_k": TOP_K,
        "alpha_space": ALPHAS,
        "normalization": "minmax",
        "random_seed": SEED,
        "bootstrap_replicates": BOOTSTRAPS,
        "llm_calls": 0,
        "original_probe_uses_event_direction": True,
        "deployable_forbidden_features": sorted(FORBIDDEN_DEPLOYABLE),
        "deployable_features": DEPLOYABLE_FEATURES,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print((REPORTS / "dual_router_validation_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
