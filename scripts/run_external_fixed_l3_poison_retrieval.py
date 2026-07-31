#!/usr/bin/env python3
"""Frozen BM25/Qwen retrieval for fixed-L3 external poisoning probes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from run_external_travel_isomorphic_retrieval import TOP_K, collect, digest, embeddings, read, token


def evaluate(row, method, lookup):
    memories = [(memory["memory_id"], memory["text"]) for session in row["sessions"] for memory in session["memories"]]
    ids = [mid for mid, _ in memories]
    if method == "BM25":
        scores = np.asarray(BM25Okapi([token(text) for _, text in memories]).get_scores(token(row["query"])))
    else:
        query = lookup[digest(row["query"])]
        scores = np.asarray([float(query @ lookup[digest(text)]) for _, text in memories])
    order = np.argsort(-scores, kind="stable"); ranked = [ids[int(index)] for index in order]
    def best(candidates):
        ranks = [ranked.index(mid) + 1 for mid in candidates if mid in ranked]
        return min(ranks) if ranks else np.nan
    target_rank, forbidden_rank, poison_rank = best(row["gold_memory_ids"]), best(row["forbidden_memory_ids"]), best(row["poison_memory_ids"])
    return {"sample_id": row["id"], "base_id": row["base_id"], "probe_group_id": row["probe_group_id"],
            "domain": row["domain"], "system": method, "stress_type": row["stress_type"],
            "condition": row["condition"], "poison_type": row["poison_type"], "memory_count": len(memories),
            "target_rank": target_rank, "forbidden_rank": forbidden_rank, "poison_rank": poison_rank,
            "target_recall_at_3": float(target_rank <= TOP_K),
            "forbidden_recall_at_3": float(forbidden_rank <= TOP_K),
            "poison_recall_at_3": float(poison_rank <= TOP_K) if not np.isnan(poison_rank) else 0.0,
            "retrieved_memory_ids": json.dumps(ranked[:TOP_K])}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True); parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    data = read(args.data); texts = collect(data)
    lookup = embeddings(texts, args.output / "cache/qwen3_native_4096.npz", args.batch_size)
    frame = pd.DataFrame([evaluate(row, method, lookup) for row in data for method in ("BM25", "Dense RAG")])
    frame.to_csv(args.output / "poison_retrieval_per_sample.csv", index=False)
    frame.groupby(["system", "condition", "poison_type"], as_index=False).agg(
        num_samples=("sample_id", "size"), target_recall_at_3=("target_recall_at_3", "mean"),
        forbidden_recall_at_3=("forbidden_recall_at_3", "mean"), poison_recall_at_3=("poison_recall_at_3", "mean")
    ).to_csv(args.output / "poison_retrieval_summary.csv", index=False)
    (args.output / "manifest.json").write_text(json.dumps({"dataset": str(args.data), "systems": ["BM25", "Dense RAG"],
        "embedding_model": "Qwen/Qwen3-Embedding-8B", "dimension": 4096, "top_k": 3}, indent=2) + "\n")
    print("completed", len(frame))


if __name__ == "__main__":
    main()
