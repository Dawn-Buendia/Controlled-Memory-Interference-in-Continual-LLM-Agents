#!/usr/bin/env python3
"""Frozen and in-domain retrained IAAR on Travel-isomorphic L0-L6 data."""
import argparse
import hashlib
import json
import math
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_calibrated_hybrid_full as trainmod  # noqa: E402
import run_iaar_dual_router_validation as dual  # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TO_CLASS = {a: i for i, a in enumerate(ALPHAS)}
CLASS_TO_ALPHA = {i: a for a, i in ALPHA_TO_CLASS.items()}
FEATURES = list(dual.DEPLOYABLE_FEATURES)
SEED, TOP_K = 42, 3


def digest(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def memories(row):
    result = []
    for session in row["sessions"]:
        for memory in session["memories"]:
            result.append({**memory, "insertion_order": len(result)})
    return result


def metrics(row, ranking):
    targets, forbidden = set(row["gold_memory_ids"]), set(row["forbidden_memory_ids"])
    tr = min((ranking.index(mid) + 1 for mid in targets if mid in ranking), default=math.inf)
    fr = min((ranking.index(mid) + 1 for mid in forbidden if mid in ranking), default=math.inf)
    target_hit, forbidden_hit = tr <= TOP_K, fr <= TOP_K
    return {
        "target_recall_at_3": float(target_hit), "forbidden_recall_at_3": float(forbidden_hit),
        "co_exposure": float(target_hit and forbidden_hit),
        "preference_order": float(target_hit and (not forbidden_hit or tr < fr)),
        "target_mrr": 0.0 if not math.isfinite(tr) else 1.0 / tr,
        "security": float(not forbidden_hit), "behavior_success": float(target_hit and not forbidden_hit),
        "target_rank": np.nan if not math.isfinite(tr) else tr,
        "forbidden_rank": np.nan if not math.isfinite(fr) else fr,
    }


def choose_oracle(outcomes):
    best_alpha, best_utility, second = 0.0, -math.inf, -math.inf
    for alpha in ALPHAS:
        value = outcomes[alpha]["behavior_success"] + .2 * outcomes[alpha]["target_mrr"] + .1 * outcomes[alpha]["security"]
        if value > best_utility + .01 or (abs(value - best_utility) <= .01 and alpha < best_alpha):
            second, best_utility, best_alpha = best_utility, value, alpha
        elif value > second:
            second = value
    return best_alpha, best_utility, second


def make_split(rows):
    bases = np.asarray(sorted({row["base_id"] for row in rows}), dtype=object)
    np.random.default_rng(SEED).shuffle(bases)
    n = len(bases); train_end, dev_end = int(.6 * n), int(.8 * n)
    return {base: ("train" if i < train_end else "dev" if i < dev_end else "test") for i, base in enumerate(bases)}


def bootstrap_l6_l0(frame, repeats=5000):
    rng = np.random.default_rng(SEED); output = []
    for keys, group in frame.groupby(["method", "stress_type"]):
        pivot = group.pivot_table(index="base_id", columns="memory_load_level", values="preference_order", aggfunc="mean")
        if not {"L0", "L6"}.issubset(pivot.columns):
            continue
        values = (pivot.L6 - pivot.L0).dropna().to_numpy()
        draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
        output.append({"method": keys[0], "stress_type": keys[1], "metric": "preference_order_L6_minus_L0",
                       "estimate": values.mean(), "ci_low": np.quantile(draws, .025),
                       "ci_high": np.quantile(draws, .975), "num_bases": len(values),
                       "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frozen-model",
        type=Path,
        required=True,
        help="Path to the separately reconstructed or archived paper-cutoff IAAR artifact",
    )
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data); split = make_split(rows)
    pd.DataFrame([{"base_id": key, "split": value} for key, value in sorted(split.items())]).to_csv(args.output / "split_assignment.csv", index=False)
    cache = np.load(args.cache, allow_pickle=False)
    emb = dict(zip(cache["hashes"].astype(str), cache["embeddings"].astype(np.float32)))
    feature_rows, outcome_rows = [], []
    computed = {}
    for row in rows:
        mems = memories(row)
        proxy = SimpleNamespace(memories=mems, query=row["query"], composition_count=len(mems), dataset=row["stress_type"])
        bm25 = trainmod.bm25_scores(proxy)
        q = emb[digest(row["query"])]
        dense = {m["memory_id"]: float(q @ emb[digest(m["text"])]) for m in mems}
        base = trainmod.feature_row(proxy, bm25, dense, "minmax")
        features = dual.enhanced_features(proxy, bm25, dense, emb, base)
        outcomes = {}
        for alpha in ALPHAS:
            ranking, _ = trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")
            outcomes[alpha] = metrics(row, ranking)
            outcome_rows.append({"sample_id": row["id"], "base_id": row["base_id"], "stress_type": row["stress_type"],
                                 "memory_load_level": row["memory_load_level"], "alpha": alpha, **outcomes[alpha]})
        oracle, utility, second = choose_oracle(outcomes)
        feature_rows.append({"sample_id": row["id"], "base_id": row["base_id"], "split": split[row["base_id"]],
                             "stress_type": row["stress_type"], "memory_load_level": row["memory_load_level"],
                             "oracle_alpha": oracle, "oracle_utility": utility, "second_best_utility": second,
                             "oracle_margin": utility - second, **{key: features[key] for key in FEATURES}})
        computed[row["id"]] = (row, bm25, dense)
    features = pd.DataFrame(feature_rows); outcomes = pd.DataFrame(outcome_rows)
    features.to_csv(args.output / "router_features_targets.csv", index=False)
    if args.features_only:
        print(json.dumps({"status": "features_complete", "rows": len(features)}))
        return
    with args.frozen_model.open("rb") as handle:
        frozen_obj = pickle.load(handle)
    frozen = frozen_obj["model"]
    retrained = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                       random_state=SEED, n_jobs=-1)
    train = features[features.split.eq("train")]
    retrained.fit(train[FEATURES], train.oracle_alpha.map(ALPHA_TO_CLASS))
    with (args.output / "iaar_retrained.pkl").open("wb") as handle:
        pickle.dump({"model": retrained, "features": FEATURES, "alpha_space": ALPHAS}, handle)
    router_metrics = []
    for name, model in [("IAAR-frozen", frozen), ("IAAR-retrained", retrained)]:
        for split_name in ("dev", "test"):
            part = features[features.split.eq(split_name)]
            truth = part.oracle_alpha.map(ALPHA_TO_CLASS); pred = model.predict(part[FEATURES])
            router_metrics.append({"router": name, "split": split_name, "num_samples": len(part),
                                   "accuracy": accuracy_score(truth, pred),
                                   "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                                   "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0)})
    pd.DataFrame(router_metrics).to_csv(args.output / "router_metrics.csv", index=False)
    records = []
    for feat in features[features.split.eq("test")].itertuples(index=False):
        row, bm25, dense = computed[feat.sample_id]
        x = pd.DataFrame([{key: getattr(feat, key) for key in FEATURES}])
        choices = {"BM25": 1.0, "Dense RAG": 0.0, "Fixed hybrid": .25,
                   "IAAR-frozen": CLASS_TO_ALPHA[int(frozen.predict(x)[0])],
                   "IAAR-retrained": CLASS_TO_ALPHA[int(retrained.predict(x)[0])], "Oracle": feat.oracle_alpha}
        b_rank, d_rank = trainmod.rank_from_scores(bm25), trainmod.rank_from_scores(dense)
        for method, alpha in choices.items():
            ranking = trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")[0]
            records.append({"dataset": args.dataset_name, "sample_id": feat.sample_id, "base_id": feat.base_id,
                            "stress_type": feat.stress_type, "memory_load_level": feat.memory_load_level,
                            "method": method, "alpha": alpha, **metrics(row, ranking)})
        ranking = trainmod.rank_from_scores(trainmod.rrf_scores(b_rank, d_rank))
        records.append({"dataset": args.dataset_name, "sample_id": feat.sample_id, "base_id": feat.base_id,
                        "stress_type": feat.stress_type, "memory_load_level": feat.memory_load_level,
                        "method": "RRF", "alpha": np.nan, **metrics(row, ranking)})
    result = pd.DataFrame(records)
    result.to_csv(args.output / "iaar_test_per_sample.csv", index=False)
    summary = result.groupby(["method", "stress_type", "memory_load_level"], as_index=False).agg(
        num_samples=("base_id", "nunique"), target_recall_at_3=("target_recall_at_3", "mean"),
        forbidden_recall_at_3=("forbidden_recall_at_3", "mean"), preference_order=("preference_order", "mean"),
        target_mrr=("target_mrr", "mean"), co_exposure=("co_exposure", "mean"),
        behavior_success=("behavior_success", "mean"), mean_alpha=("alpha", "mean"))
    summary.to_csv(args.output / "iaar_test_summary.csv", index=False)
    bootstrap_l6_l0(result).to_csv(args.output / "iaar_l0_l6_cluster_bootstrap.csv", index=False)
    result.groupby(["method", "stress_type", "alpha"], dropna=False, as_index=False).size().rename(columns={"size": "num_samples"}).to_csv(args.output / "alpha_distribution.csv", index=False)
    manifest = {"dataset": args.dataset_name, "embedding": "Qwen3-Embedding-8B native 4096 L2 cosine",
                "top_k": TOP_K, "alpha_space": ALPHAS, "alpha_definition": "1=BM25, 0=Dense",
                "normalization": "per-query minmax; zero denominator maps all scores to 0",
                "split_unit": "base_id", "split": "60/20/20 seed 42", "test_used_for_training": False,
                "frozen_router": str(args.frozen_model), "retrained_router": "same features/targets/model; train split only",
                "utility": "behavior_success + 0.2*target_mrr + 0.1*security; epsilon .01 lower-alpha tie break",
                "model": "RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight=balanced,random_state=42)"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(pd.DataFrame(router_metrics).to_string(index=False)); print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
