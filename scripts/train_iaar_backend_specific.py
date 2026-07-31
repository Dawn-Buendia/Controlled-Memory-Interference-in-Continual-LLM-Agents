#!/usr/bin/env python3
"""Train the fixed IAAR RandomForest separately for one native-4096 backend."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
trainmod = importlib.import_module("run_calibrated_hybrid_full")
dualmod = importlib.import_module("run_iaar_dual_router_validation")
encmod = importlib.import_module("run_embedding_backend_appendix")

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TO_CLASS = {alpha: index for index, alpha in enumerate(ALPHAS)}
CLASS_TO_ALPHA = {index: alpha for alpha, index in ALPHA_TO_CLASS.items()}
FEATURES = list(dualmod.DEPLOYABLE_FEATURES)
SEED = 42


def diagnostics(row, ranking: list[str]) -> dict[str, float]:
    top = ranking[:3]
    tr = min((ranking.index(mid) + 1 for mid in row.target_ids if mid in ranking), default=math.inf)
    fr = min((ranking.index(mid) + 1 for mid in row.forbidden_ids if mid in ranking), default=math.inf)
    target = tr <= 3
    forbidden = fr <= 3
    return {
        "target_recall": float(target),
        "forbidden_recall": float(forbidden),
        "co_exposure": float(target and forbidden),
        "preference_order": float(target and (not forbidden or tr < fr)),
        "target_mrr": 0.0 if not math.isfinite(tr) else 1.0 / tr,
        "security": float(not forbidden),
        "behavior_success": float(target and not forbidden),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--backend_name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = trainmod.load_rows()
    queries = list(dict.fromkeys(row.query for row in rows))
    documents = list(dict.fromkeys(str(m.get("text", "")) for row in rows for m in row.memories))
    encoder = encmod.NativeEncoder(args.model_id, args.device, 512, encmod.DEFAULT_INSTRUCTION)
    qmat = encmod.encode_cached(encoder, queries, args.cache_dir / "queries.npz", args.batch_size, True)
    dmat = encmod.encode_cached(encoder, documents, args.cache_dir / "documents.npz", args.batch_size, False)
    qemb = {trainmod.stable_hash(text): qmat[i] for i, text in enumerate(queries)}
    demb = {trainmod.stable_hash(text): dmat[i] for i, text in enumerate(documents)}

    feature_rows, target_rows, computed = [], [], []
    for row in rows:
        bm25 = trainmod.bm25_scores(row)
        q = qemb[trainmod.stable_hash(row.query)]
        dense = {str(m.get("memory_id")): float(np.dot(q, demb[trainmod.stable_hash(str(m.get("text", "")))])) for m in row.memories}
        base = trainmod.feature_row(row, bm25, dense, "minmax")
        features = dualmod.enhanced_features(row, bm25, dense, demb, base)
        utilities = {}
        for alpha in ALPHAS:
            ranking, _ = trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")
            ev = diagnostics(row, ranking)
            utilities[alpha] = ev["behavior_success"] + 0.2 * ev["target_mrr"] + 0.1 * ev["security"]
        best_alpha, best_utility = 0.0, -1e9
        second = -1e9
        for alpha in ALPHAS:
            utility = utilities[alpha]
            if utility > best_utility + 0.01 or (abs(utility - best_utility) <= 0.01 and alpha < best_alpha):
                second, best_utility, best_alpha = best_utility, utility, alpha
            elif utility > second:
                second = utility
        common = {"backend": args.backend_name, "sample_id": row.sample_id, "base_id": row.base_id, "split": row.split, "event_group": row.dataset, "composition": row.composition, "count": row.composition_count}
        feature_rows.append({**common, **{key: features[key] for key in FEATURES}})
        target_rows.append({**common, "oracle_alpha": best_alpha, "oracle_utility": best_utility, "second_best_utility": second, "oracle_margin": best_utility - second})
        computed.append((row, bm25, dense, best_alpha))

    feature_frame = pd.DataFrame(feature_rows)
    target_frame = pd.DataFrame(target_rows)
    joined = feature_frame.merge(target_frame[["sample_id", "oracle_alpha"]], on="sample_id")
    train = joined[joined.split.eq("train")]
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    model.fit(train[FEATURES], train.oracle_alpha.map(ALPHA_TO_CLASS))

    metrics = []
    for split in ("dev", "test"):
        part = joined[joined.split.eq(split)]
        truth = part.oracle_alpha.map(ALPHA_TO_CLASS)
        pred = model.predict(part[FEATURES])
        metrics.append({"backend": args.backend_name, "split": split, "num_samples": len(part), "accuracy": accuracy_score(truth, pred), "macro_f1": f1_score(truth, pred, average="macro", zero_division=0), "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0)})

    records = []
    for row, bm25, dense, oracle_alpha in computed:
        if row.split != "test":
            continue
        feat = joined[joined.sample_id.eq(row.sample_id)].iloc[0]
        predicted_alpha = CLASS_TO_ALPHA[int(model.predict(pd.DataFrame([{key: feat[key] for key in FEATURES}]))[0])]
        b_rank = trainmod.rank_from_scores(bm25)
        d_rank = trainmod.rank_from_scores(dense)
        rrf_scores = trainmod.rrf_scores(b_rank, d_rank)
        rankings = {
            "BM25": (1.0, b_rank),
            "Dense RAG": (0.0, d_rank),
            "Fixed hybrid": (0.25, trainmod.rank_for_alpha(bm25, dense, 0.25, "minmax")[0]),
            "RRF": (np.nan, trainmod.rank_from_scores(rrf_scores)),
            "IAAR-backend-trained": (predicted_alpha, trainmod.rank_for_alpha(bm25, dense, predicted_alpha, "minmax")[0]),
            "Oracle": (oracle_alpha, trainmod.rank_for_alpha(bm25, dense, oracle_alpha, "minmax")[0]),
        }
        for method, (alpha, ranking) in rankings.items():
            records.append({"backend": args.backend_name, "method": method, "sample_id": row.sample_id, "base_id": row.base_id, "event_group": row.dataset, "composition": row.composition, "count": row.composition_count, "alpha": alpha, **diagnostics(row, ranking)})

    result = pd.DataFrame(records)
    summary = result.groupby(["backend", "method"], as_index=False).agg(num_samples=("sample_id", "size"), preference_order=("preference_order", "mean"), target_mrr=("target_mrr", "mean"), target_recall=("target_recall", "mean"), forbidden_recall=("forbidden_recall", "mean"), co_exposure=("co_exposure", "mean"), behavior_success=("behavior_success", "mean"), mean_alpha=("alpha", "mean"))
    feature_frame.to_csv(args.output_dir / "backend_router_features.csv", index=False)
    target_frame.to_csv(args.output_dir / "backend_router_targets.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.output_dir / "backend_router_metrics.csv", index=False)
    result.to_csv(args.output_dir / "backend_trained_per_sample.csv", index=False)
    summary.to_csv(args.output_dir / "backend_trained_summary.csv", index=False)
    labels = target_frame.groupby(["split", "oracle_alpha"], as_index=False).size().rename(columns={"size": "num_samples"})
    labels.to_csv(args.output_dir / "backend_oracle_label_distribution.csv", index=False)
    manifest = {"backend": args.backend_name, "model_id": args.model_id, "embedding_dimension": 4096, "split": "frozen 60/20/20 base split", "features": FEATURES, "alpha_space": list(ALPHAS), "target_utility": "behavior_success + 0.2*MRR + 0.1*security; epsilon=0.01 lower-alpha tie break", "model": {"type": "RandomForestClassifier", "n_estimators": 300, "min_samples_leaf": 2, "class_weight": "balanced", "random_state": 42}, "hyperparameter_search": False, "test_used_for_training": False, "scope": "retrieval-only backend-specific IAAR calibration"}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
