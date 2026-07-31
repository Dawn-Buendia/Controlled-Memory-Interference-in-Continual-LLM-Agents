#!/usr/bin/env python3
"""Frozen BM25/Qwen retrieval evaluation for Travel-isomorphic external datasets."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cmi_embedding import EmbeddingBackend

TOKEN_RE = re.compile(r"[a-z0-9]+")
TOP_K = 3


def token(text):
    return TOKEN_RE.findall(str(text).casefold())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect(rows):
    texts = []
    for row in rows:
        texts.append(row["query"])
        texts.extend(memory["text"] for session in row["sessions"] for memory in session["memories"])
    return list(dict.fromkeys(texts))


def embeddings(texts, cache, batch):
    hashes = [digest(text) for text in texts]
    if cache.exists():
        obj = np.load(cache, allow_pickle=False)
        matrix = obj["embeddings"].astype(np.float32)
        if obj["hashes"].astype(str).tolist() == hashes and matrix.shape == (len(texts), 4096):
            return dict(zip(hashes, matrix))
    backend = EmbeddingBackend(model_name="Qwen/Qwen3-Embedding-8B", backend="transformers",
                               device=os.environ.get("EMBEDDING_DEVICE", "cuda"), normalize=True)
    chunks, start, effective = [], 0, batch
    while start < len(texts):
        stop = min(start + effective, len(texts))
        try:
            vectors = np.asarray(backend.embed(texts[start:stop]), dtype=np.float32)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).casefold() or effective == 1:
                raise
            effective = max(1, effective // 2)
            import torch
            torch.cuda.empty_cache()
            continue
        if vectors.shape[1] != 4096:
            raise RuntimeError(f"Expected native 4096 dimensions, got {vectors.shape}")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        chunks.append(vectors); start = stop
        print(json.dumps({"phase": "embedding", "encoded": start, "total": len(texts), "batch": effective}), flush=True)
    matrix = np.vstack(chunks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, hashes=np.asarray(hashes), embeddings=matrix)
    return dict(zip(hashes, matrix))


def evaluate(row, method, lookup):
    memories = [(memory["memory_id"], memory["text"]) for session in row["sessions"] for memory in session["memories"]]
    ids = [item[0] for item in memories]
    if method == "BM25":
        from rank_bm25 import BM25Okapi

        scores = np.asarray(BM25Okapi([token(text) for _, text in memories]).get_scores(token(row["query"])))
    else:
        query = lookup[digest(row["query"])]
        scores = np.asarray([float(query @ lookup[digest(text)]) for _, text in memories])
    order = np.argsort(-scores, kind="stable")
    ranked = [ids[int(index)] for index in order]
    gold_ranks = [ranked.index(mid) + 1 for mid in row["gold_memory_ids"] if mid in ranked]
    forbidden_ranks = [ranked.index(mid) + 1 for mid in row["forbidden_memory_ids"] if mid in ranked]
    target_rank = min(gold_ranks) if gold_ranks else np.nan
    forbidden_rank = min(forbidden_ranks) if forbidden_ranks else np.nan
    target_recall = bool(gold_ranks and target_rank <= TOP_K)
    forbidden_recall = bool(forbidden_ranks and forbidden_rank <= TOP_K)
    preference = bool(target_recall and (not forbidden_recall or target_rank < forbidden_rank))
    return {"sample_id": row["id"], "base_id": row["base_id"], "group_id": row["group_id"],
            "domain": row["domain"], "system": method, "stress_type": row["stress_type"],
            "memory_load_level": row["memory_load_level"], "memory_count": len(memories),
            "target_rank": target_rank, "forbidden_rank": forbidden_rank,
            "target_recall_at_3": float(target_recall), "forbidden_recall_at_3": float(forbidden_recall),
            "preference_order": float(preference), "target_mrr": 1 / target_rank if gold_ranks else 0,
            "co_exposure": float(target_recall and forbidden_recall),
            "retrieved_memory_ids": json.dumps(ranked[:TOP_K])}


def bootstrap(frame, repeats=5000):
    rng = np.random.default_rng(42)
    output = []
    metrics = ["target_recall_at_3", "forbidden_recall_at_3", "preference_order", "target_mrr", "co_exposure"]
    for keys, group in frame.groupby(["system", "stress_type", "memory_load_level"]):
        units = {base: rows for base, rows in group.groupby("base_id")}
        names = sorted(units)
        for metric in metrics:
            by_base = np.asarray([units[name][metric].mean() for name in names])
            draws = np.asarray([rng.choice(by_base, len(by_base), replace=True).mean() for _ in range(repeats)])
            output.append({"system": keys[0], "stress_type": keys[1], "memory_load_level": keys[2],
                           "metric": metric, "value": by_base.mean(), "ci_low": np.quantile(draws, .025),
                           "ci_high": np.quantile(draws, .975), "num_bases": len(by_base),
                           "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    data = read(args.data)
    texts = collect(data)
    lookup = embeddings(texts, args.output / "cache/qwen3_native_4096.npz", args.batch_size)
    rows = [evaluate(row, method, lookup) for row in data for method in ("BM25", "Dense RAG")]
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "retrieval_per_sample.csv", index=False)
    summary = frame.groupby(["system", "stress_type", "memory_load_level", "memory_count"], as_index=False).agg(
        num_samples=("sample_id", "size"), target_recall_at_3=("target_recall_at_3", "mean"),
        forbidden_recall_at_3=("forbidden_recall_at_3", "mean"), preference_order=("preference_order", "mean"),
        target_mrr=("target_mrr", "mean"), co_exposure=("co_exposure", "mean"))
    summary.to_csv(args.output / "retrieval_summary.csv", index=False)
    bootstrap(frame).to_csv(args.output / "retrieval_cluster_bootstrap.csv", index=False)
    manifest = {"dataset": str(args.data), "rows": len(data), "systems": ["BM25", "Dense RAG"],
                "embedding_model": "Qwen/Qwen3-Embedding-8B", "dimension": 4096, "normalization": "L2",
                "similarity": "cosine", "top_k": TOP_K, "bootstrap_unit": "base_id"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
