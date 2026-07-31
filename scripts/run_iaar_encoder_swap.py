#!/usr/bin/env python3
"""Evaluate the frozen paper-cutoff IAAR router across native-4096 encoders."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
trainmod = importlib.import_module("run_calibrated_hybrid_full")
dualmod = importlib.import_module("run_iaar_dual_router_validation")
encmod = importlib.import_module("run_embedding_backend_appendix")

TOP_K = 3
METHODS = ("BM25", "Dense RAG", "Fixed hybrid", "RRF", "IAAR-deployable")


def encode_role(encoder, texts: list[str], path: Path, batch_size: int, is_query: bool):
    vectors = encmod.encode_cached(encoder, texts, path, batch_size, is_query)
    return {trainmod.stable_hash(text): vectors[i] for i, text in enumerate(texts)}


def diagnostics(row, ranking: list[str]) -> dict[str, float]:
    top = ranking[:TOP_K]
    target_ranks = [ranking.index(mid) + 1 for mid in row.target_ids if mid in ranking]
    forbidden_ranks = [ranking.index(mid) + 1 for mid in row.forbidden_ids if mid in ranking]
    tr = min(target_ranks, default=np.inf)
    fr = min(forbidden_ranks, default=np.inf)
    target = tr <= TOP_K
    forbidden = fr <= TOP_K
    return {
        "target_recall": float(target),
        "forbidden_recall": float(forbidden),
        "co_exposure": float(target and forbidden),
        "preference_order": float(target and (not forbidden or tr < fr)),
        "target_mrr": 0.0 if not np.isfinite(tr) else 1.0 / tr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", required=True)
    parser.add_argument("--backend_name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()

    rows = trainmod.load_rows()
    test_rows = [row for row in rows if row.split == "test"]
    query_texts = list(dict.fromkeys(row.query for row in rows))
    document_texts = list(
        dict.fromkeys(str(memory.get("text", "")) for row in rows for memory in row.memories)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache = args.output_dir / "cache"
    cache.mkdir(exist_ok=True)

    encoder = encmod.NativeEncoder(
        args.model_id,
        args.device,
        512,
        encmod.DEFAULT_INSTRUCTION,
    )
    qemb = encode_role(encoder, query_texts, cache / "queries.npz", args.batch_size, True)
    demb = encode_role(encoder, document_texts, cache / "documents.npz", args.batch_size, False)

    model_path = (
        ROOT
        / "analysis/interference_adaptive_hybrid_calibrated/dual_router_validation/models/iaar_deployable.pkl"
    )
    with model_path.open("rb") as handle:
        artifact = pickle.load(handle)
    router = artifact["model"]
    features = artifact["features"]
    if list(features) != dualmod.DEPLOYABLE_FEATURES:
        raise RuntimeError("Frozen router feature schema does not match the paper-cutoff schema")

    records = []
    feature_records = []
    for row in test_rows:
        bm25 = trainmod.bm25_scores(row)
        query_vector = qemb[trainmod.stable_hash(row.query)]
        dense = {
            str(memory.get("memory_id")): float(
                np.dot(query_vector, demb[trainmod.stable_hash(str(memory.get("text", "")))])
            )
            for memory in row.memories
        }
        b_rank = trainmod.rank_from_scores(bm25)
        d_rank = trainmod.rank_from_scores(dense)
        base = trainmod.feature_row(row, bm25, dense, "minmax")
        enhanced = dualmod.enhanced_features(row, bm25, dense, demb, base)
        feature_frame = pd.DataFrame([{key: enhanced[key] for key in features}])
        alpha = dualmod.CLASS_TO_ALPHA[int(router.predict(feature_frame)[0])]
        feature_records.append(
            {
                "backend": args.backend_name,
                "sample_id": row.sample_id,
                "base_id": row.base_id,
                "event_group": row.dataset,
                "composition": row.composition,
                "count": row.composition_count,
                "selected_alpha": alpha,
                **{key: enhanced[key] for key in features},
            }
        )
        rrf = trainmod.rrf_scores(b_rank, d_rank)
        ranked = {
            "BM25": b_rank,
            "Dense RAG": d_rank,
            "RRF": trainmod.rank_from_scores(rrf),
            "Fixed hybrid": trainmod.rank_for_alpha(bm25, dense, 0.25, "minmax")[0],
            "IAAR-deployable": trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")[0],
        }
        for method in METHODS:
            records.append(
                {
                    "backend": args.backend_name,
                    "method": method,
                    "sample_id": row.sample_id,
                    "base_id": row.base_id,
                    "event_group": row.dataset,
                    "composition": row.composition,
                    "count": row.composition_count,
                    "alpha": alpha if method == "IAAR-deployable" else (0.25 if method == "Fixed hybrid" else np.nan),
                    **diagnostics(row, ranked[method]),
                }
            )

    per_sample = pd.DataFrame(records)
    feature_table = pd.DataFrame(feature_records)
    per_sample.to_csv(args.output_dir / "iaar_per_sample.csv", index=False)
    feature_table.to_csv(args.output_dir / "iaar_features_and_alpha.csv", index=False)
    summary = (
        per_sample.groupby(["backend", "method"], as_index=False)
        .agg(
            num_samples=("sample_id", "size"),
            preference_order=("preference_order", "mean"),
            target_mrr=("target_mrr", "mean"),
            target_recall=("target_recall", "mean"),
            forbidden_recall=("forbidden_recall", "mean"),
            co_exposure=("co_exposure", "mean"),
            mean_alpha=("alpha", "mean"),
        )
    )
    summary.to_csv(args.output_dir / "iaar_summary.csv", index=False)
    alpha_distribution = (
        feature_table.groupby(["backend", "event_group", "selected_alpha"], as_index=False)
        .size()
        .rename(columns={"size": "num_samples"})
    )
    alpha_distribution.to_csv(args.output_dir / "iaar_alpha_distribution.csv", index=False)
    manifest = {
        "backend": args.backend_name,
        "model_id": args.model_id,
        "embedding_dimension": 4096,
        "router": "frozen paper-cutoff IAAR-deployable trained on Qwen3-Embedding-8B",
        "router_retrained": False,
        "feature_schema": features,
        "alpha_space": list(artifact["alpha_space"]),
        "normalization": "per-query minmax with zero output when range <= 1e-12",
        "top_k": TOP_K,
        "split": "frozen test split (10 base IDs, 320 samples)",
        "scope": "retrieval-only encoder transfer; no LLM calls",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
