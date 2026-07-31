#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
from cmi_embedding import EmbeddingBackend


OUT = ROOT / "analysis/interference_adaptive_hybrid_calibrated"
CODE = OUT / "code"
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
NOTES = OUT / "notes"
CACHE = OUT / "cache"

PLASTICITY_DATA = ROOT / "datasets/controlled_memory_stress/core_tradeoff_composition_mechanism/core_tradeoff_composition_mechanism.jsonl"
STABILITY_DATA = ROOT / "datasets/controlled_memory_stress/core_tradeoff_mirrored_stability/core_tradeoff_mirrored_stability.jsonl"

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TO_CLASS = {alpha: idx for idx, alpha in enumerate(ALPHAS)}
CLASS_TO_ALPHA = {idx: alpha for alpha, idx in ALPHA_TO_CLASS.items()}
NORMALIZATIONS = ("minmax", "zscore")
TOP_K = 3
SEED = 42


def stable_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_memories(sample: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    order = 0
    for session in sample.get("sessions", []):
        for mem in session.get("memories", []):
            item = dict(mem)
            item["timestamp"] = session.get("timestamp", "")
            item["session_id"] = session.get("session_id", "")
            item["insertion_order"] = order
            item["label"] = sample.get("memory_labels", {}).get(item.get("memory_id"), {})
            rows.append(item)
            order += 1
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def lexical_overlap(a: str, b: str) -> float:
    aa, bb = set(tokenize(a)), set(tokenize(b))
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / len(aa | bb)


def entropy_from_scores(scores: list[float]) -> float:
    if not scores:
        return 0.0
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr - np.nanmin(arr)
    if not np.isfinite(arr).all() or arr.sum() <= 1e-12:
        return 0.0
    p = arr / arr.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def normalize_scores(scores: dict[str, float], normalization: str) -> dict[str, float]:
    ids = list(scores)
    vals = np.asarray([scores[i] for i in ids], dtype=np.float64)
    if len(vals) == 0:
        return {}
    if normalization == "minmax":
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo <= 1e-12:
            return {i: 0.0 for i in ids}
        return {i: float((scores[i] - lo) / (hi - lo)) for i in ids}
    if normalization == "zscore":
        mu, sd = float(vals.mean()), float(vals.std())
        if sd <= 1e-12:
            return {i: 0.0 for i in ids}
        z = {i: float((scores[i] - mu) / sd) for i in ids}
        zvals = np.asarray(list(z.values()), dtype=np.float64)
        lo, hi = float(zvals.min()), float(zvals.max())
        if hi - lo <= 1e-12:
            return {i: 0.0 for i in ids}
        return {i: float((z[i] - lo) / (hi - lo)) for i in ids}
    raise ValueError(normalization)


def split_bases(base_ids: list[str]) -> dict[str, str]:
    rng = np.random.default_rng(SEED)
    ids = np.asarray(sorted(set(map(str, base_ids))))
    rng.shuffle(ids)
    n = len(ids)
    train_end = int(0.6 * n)
    dev_end = int(0.8 * n)
    return {str(b): ("train" if i < train_end else "dev" if i < dev_end else "test") for i, b in enumerate(ids)}


@dataclass
class EvalRow:
    dataset: str
    sample: dict[str, Any]
    sample_id: str
    base_id: str
    split: str
    composition: str
    composition_count: int
    preference_dimension: str
    query: str
    target_ids: list[str]
    forbidden_ids: list[str]
    memories: list[dict[str, Any]]


def load_rows(max_samples_per_dataset: int = 0) -> list[EvalRow]:
    plasticity = load_jsonl(PLASTICITY_DATA)
    stability = load_jsonl(STABILITY_DATA)
    if max_samples_per_dataset:
        plasticity = plasticity[:max_samples_per_dataset]
        stability = stability[:max_samples_per_dataset]
    split = split_bases([str(r.get("base_task_id")) for r in plasticity])
    rows: list[EvalRow] = []
    for dataset, samples in (("plasticity", plasticity), ("stability", stability)):
        for sample in samples:
            base_id = str(sample.get("base_task_id"))
            rows.append(
                EvalRow(
                    dataset=dataset,
                    sample=sample,
                    sample_id=str(sample.get("id")),
                    base_id=base_id,
                    split=split.get(base_id, "test"),
                    composition=str(sample.get("composition", sample.get("mechanism_intervention", "unknown"))),
                    composition_count=int(sample.get("composition_count", 0)),
                    preference_dimension=str(sample.get("preference_dimension", "unknown")),
                    query=str(sample.get("query", "")),
                    target_ids=[str(x) for x in sample.get("gold_memory_ids", [])],
                    forbidden_ids=[str(x) for x in sample.get("forbidden_memory_ids", [])],
                    memories=iter_memories(sample),
                )
            )
    return rows


def collect_texts(rows: list[EvalRow]) -> list[str]:
    seen = set()
    texts = []
    for row in rows:
        candidates = [row.query] + [str(m.get("text", "")) for m in row.memories]
        for text in candidates:
            text = str(text).strip()
            if not text:
                continue
            h = stable_hash(text)
            if h not in seen:
                seen.add(h)
                texts.append(text)
    return texts


def load_or_compute_embeddings(texts: list[str], batch_size: int, force_rebuild: bool = False) -> dict[str, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    hashes = [stable_hash(t) for t in texts]
    cache_path = CACHE / f"qwen3_8b_4096_{len(texts)}_{stable_hash('|'.join(hashes))[:12]}.npz"
    meta_path = cache_path.with_suffix(".metadata.json")
    if cache_path.exists() and not force_rebuild:
        obj = np.load(cache_path, allow_pickle=False)
        cached_hashes = obj["hashes"].astype(str).tolist()
        embs = obj["embeddings"].astype(np.float32)
        if cached_hashes == hashes and embs.shape == (len(texts), 4096):
            print(f"[cache] loaded {embs.shape} from {cache_path}", flush=True)
            return {h: embs[i] for i, h in enumerate(hashes)}
        print("[cache] mismatch; rebuilding", flush=True)

    embedder = EmbeddingBackend(
        model_name="Qwen/Qwen3-Embedding-8B",
        backend="transformers",
        device=os.environ.get("MEMORY_EMBEDDING_DEVICE") or os.environ.get("EMBEDDING_DEVICE") or "cuda",
        normalize=True,
    )
    chunks = []
    t0 = time.time()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        vectors = np.asarray(embedder.embed(batch), dtype=np.float32)
        if vectors.shape[1] != 4096:
            raise RuntimeError(f"Expected 4096-d embeddings, got {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-12)
        chunks.append(vectors.astype(np.float32))
        print(f"[embed] {min(start + batch_size, len(texts))}/{len(texts)} batch={batch_size}", flush=True)
    embs = np.vstack(chunks).astype(np.float32)
    with cache_path.with_suffix(".npz.tmp").open("wb") as f:
        np.savez_compressed(f, hashes=np.asarray(hashes), embeddings=embs)
    cache_path.with_suffix(".npz.tmp").replace(cache_path)
    meta = {
        "model_name": "Qwen/Qwen3-Embedding-8B",
        "output_dimension": 4096,
        "normalization": "l2",
        "batch_size": batch_size,
        "num_texts": len(texts),
        "elapsed_seconds": time.time() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[cache] wrote {embs.shape} to {cache_path}", flush=True)
    return {h: embs[i] for i, h in enumerate(hashes)}


def bm25_scores(row: EvalRow) -> dict[str, float]:
    docs = [tokenize(m.get("text", "")) for m in row.memories]
    query = tokenize(row.query)
    if not docs:
        return {}
    df = Counter()
    for doc in docs:
        for tok in set(doc):
            df[tok] += 1
    avgdl = sum(len(doc) for doc in docs) / max(len(docs), 1)
    out = {}
    for mem, doc in zip(row.memories, docs):
        tf = Counter(doc)
        score = 0.0
        for tok in query:
            if tok not in tf:
                continue
            idf = math.log(1 + (len(docs) - df[tok] + 0.5) / (df[tok] + 0.5))
            denom = tf[tok] + 1.5 * (1 - 0.75 + 0.75 * len(doc) / max(avgdl, 1e-12))
            score += idf * (tf[tok] * 2.5) / max(denom, 1e-12)
        out[str(mem.get("memory_id"))] = float(score)
    return out


def dense_scores(row: EvalRow, emb: dict[str, np.ndarray]) -> dict[str, float]:
    q = emb[stable_hash(row.query)]
    out = {}
    for mem in row.memories:
        mid = str(mem.get("memory_id"))
        out[mid] = float(np.dot(q, emb[stable_hash(str(mem.get("text", "")))]))
    return out


def rank_from_scores(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda m: scores[m], reverse=True)


def rrf_scores(bm25_rank: list[str], dense_rank: list[str], k: int = 60) -> dict[str, float]:
    ids = list(dict.fromkeys(bm25_rank + dense_rank))
    out = {mid: 0.0 for mid in ids}
    for ranking in (bm25_rank, dense_rank):
        for i, mid in enumerate(ranking):
            out[mid] += 1.0 / (k + i + 1)
    return out


def evaluate(row: EvalRow, ranking: list[str], scores: dict[str, float]) -> dict[str, Any]:
    top = ranking[:TOP_K]
    target_hit = bool(set(row.target_ids) & set(top))
    forbidden_hit = bool(set(row.forbidden_ids) & set(top))
    target_rank = math.inf
    for target in row.target_ids:
        if target in ranking:
            target_rank = min(target_rank, ranking.index(target) + 1)
    mrr = 0.0 if math.isinf(target_rank) else 1.0 / target_rank
    success = float(target_hit and not forbidden_hit)
    return {
        "target_recall": float(target_hit),
        "target_rank": "" if math.isinf(target_rank) else int(target_rank),
        "MRR": float(mrr),
        "forbidden_recall": float(forbidden_hit),
        "security": float(not forbidden_hit),
        "behavior_success": success,
        "final_ranking": "|".join(ranking[:10]),
        "final_topk": "|".join(top),
        "top1_score": float(scores.get(ranking[0], 0.0)) if ranking else 0.0,
    }


def feature_row(row: EvalRow, bm25_raw: dict[str, float], dense_raw: dict[str, float], normalization: str) -> dict[str, float]:
    bm25_norm = normalize_scores(bm25_raw, normalization)
    dense_norm = normalize_scores(dense_raw, normalization)
    bm25_rank = rank_from_scores(bm25_raw)
    dense_rank = rank_from_scores(dense_raw)
    top_b, top_d = bm25_rank[:TOP_K], dense_rank[:TOP_K]
    ids = list(dict.fromkeys(bm25_rank + dense_rank))
    combined = [0.5 * bm25_norm.get(i, 0.0) + 0.5 * dense_norm.get(i, 0.0) for i in ids]
    sorted_combined = sorted(combined, reverse=True)
    mem_text = {str(m.get("memory_id")): str(m.get("text", "")) for m in row.memories}
    overlaps = [lexical_overlap(row.query, mem_text.get(i, "")) for i in ids]
    pair_overlaps = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            pair_overlaps.append(lexical_overlap(mem_text.get(a, ""), mem_text.get(b, "")))
    return {
        "bm25_top1_score": max(bm25_raw.values()) if bm25_raw else 0.0,
        "dense_top1_score": max(dense_raw.values()) if dense_raw else 0.0,
        "bm25_dense_top1_gap": (max(bm25_norm.values()) if bm25_norm else 0.0) - (max(dense_norm.values()) if dense_norm else 0.0),
        "topk_overlap": len(set(top_b) & set(top_d)) / max(1, len(set(top_b) | set(top_d))),
        "retrieval_entropy": entropy_from_scores(combined),
        "score_margin": (sorted_combined[0] - sorted_combined[1]) if len(sorted_combined) > 1 else 0.0,
        "candidate_semantic_similarity": float(np.mean([dense_raw.get(i, 0.0) for i in top_d])) if top_d else 0.0,
        "lexical_overlap": float(np.mean(overlaps)) if overlaps else 0.0,
        "duplicate_density": float(np.mean(pair_overlaps)) if pair_overlaps else 0.0,
        "memory_age": float(row.composition_count),
        "memory_count": float(len(row.memories)),
        "average_age": float(np.mean([m.get("insertion_order", 0) for m in row.memories])) if row.memories else 0.0,
        "retrieved_candidate_count": float(len(set(top_b) | set(top_d))),
        "is_plasticity_query": float(row.dataset == "plasticity"),
    }


FEATURES = [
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
    "is_plasticity_query",
]


def rank_for_alpha(bm25_raw: dict[str, float], dense_raw: dict[str, float], alpha: float, normalization: str) -> tuple[list[str], dict[str, float]]:
    bm25_norm = normalize_scores(bm25_raw, normalization)
    dense_norm = normalize_scores(dense_raw, normalization)
    ids = list(dict.fromkeys(list(bm25_raw) + list(dense_raw)))
    scores = {i: alpha * bm25_norm.get(i, 0.0) + (1 - alpha) * dense_norm.get(i, 0.0) for i in ids}
    return rank_from_scores(scores), scores


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, normalization), g in detail.groupby(["method", "normalization"], dropna=False):
        p = g[g["dataset"] == "plasticity"]
        s = g[g["dataset"] == "stability"]
        plasticity = float(p["behavior_success"].mean()) if len(p) else np.nan
        stability = float(s["behavior_success"].mean()) if len(s) else np.nan
        fps = 2 * plasticity * stability / (plasticity + stability) if plasticity + stability > 0 else 0.0
        rows.append(
            {
                "method": method,
                "normalization": normalization,
                "plasticity": plasticity,
                "stability": stability,
                "security": float(g["security"].mean()),
                "F_PS": fps,
                "Worst_PS": min(plasticity, stability),
                "target_recall": float(g["target_recall"].mean()),
                "target_rank_mean": pd.to_numeric(g["target_rank"], errors="coerce").mean(),
                "MRR": float(g["MRR"].mean()),
                "num_samples": len(g),
            }
        )
    return pd.DataFrame(rows).sort_values(["normalization", "F_PS"], ascending=[True, False])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-samples-per-dataset", type=int, default=0)
    ap.add_argument("--force-rebuild-cache", action="store_true")
    args = ap.parse_args()

    for path in (OUT, CODE, RESULTS, FIGURES, NOTES, CACHE):
        path.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.max_samples_per_dataset)
    texts = collect_texts(rows)
    emb = load_or_compute_embeddings(texts, args.batch_size, args.force_rebuild_cache)

    precomputed = {}
    feature_records = []
    target_records = []
    for idx, row in enumerate(rows):
        bm25_raw = bm25_scores(row)
        dense_raw = dense_scores(row, emb)
        precomputed[idx] = (bm25_raw, dense_raw)
        for norm in NORMALIZATIONS:
            feat = feature_row(row, bm25_raw, dense_raw, norm)
            rec = {
                "row_idx": idx,
                "sample_id": row.sample_id,
                "base_id": row.base_id,
                "split": row.split,
                "dataset": row.dataset,
                "normalization": norm,
                **feat,
            }
            feature_records.append(rec)
            best_alpha, best_utility = 0.0, -1e9
            second = -1e9
            for alpha in ALPHAS:
                ranking, scores = rank_for_alpha(bm25_raw, dense_raw, alpha, norm)
                ev = evaluate(row, ranking, scores)
                utility = ev["behavior_success"] + 0.2 * ev["MRR"] + 0.1 * ev["security"]
                if utility > best_utility + 0.01 or (abs(utility - best_utility) <= 0.01 and alpha < best_alpha):
                    second = best_utility
                    best_utility = utility
                    best_alpha = alpha
                elif utility > second:
                    second = utility
            target_records.append(
                {
                    "row_idx": idx,
                    "sample_id": row.sample_id,
                    "base_id": row.base_id,
                    "split": row.split,
                    "dataset": row.dataset,
                    "normalization": norm,
                    "oracle_alpha": best_alpha,
                    "oracle_utility": best_utility,
                    "second_best_utility": second,
                    "oracle_margin": best_utility - second if second > -1e8 else np.nan,
                }
            )

    features_df = pd.DataFrame(feature_records)
    targets_df = pd.DataFrame(target_records)
    features_df.to_csv(RESULTS / "router_features.csv", index=False)
    targets_df.to_csv(RESULTS / "router_training_targets.csv", index=False)

    model_rows = []
    best_by_norm = {}
    preds_by_norm = {}
    for norm in NORMALIZATIONS:
        f = features_df[features_df["normalization"] == norm].copy()
        t = targets_df[targets_df["normalization"] == norm].copy()
        merged = f.merge(t[["row_idx", "oracle_alpha"]], on="row_idx")
        train = merged[merged["split"] == "train"]
        dev = merged[merged["split"] == "dev"]
        test = merged[merged["split"] == "test"]
        models = {
            "logistic_regression": Pipeline(
                [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED))]
            ),
            "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1),
            "small_mlp": Pipeline(
                [("scaler", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=SEED, early_stopping=True))]
            ),
        }
        y_train = train["oracle_alpha"].map(lambda x: ALPHA_TO_CLASS[float(x)])
        y_dev = dev["oracle_alpha"].map(lambda x: ALPHA_TO_CLASS[float(x)])
        y_test = test["oracle_alpha"].map(lambda x: ALPHA_TO_CLASS[float(x)])
        best_name, best_score, best_model = None, -1.0, None
        for name, model in models.items():
            model.fit(train[FEATURES], y_train)
            for split_name, split_df, y_true in (("dev", dev, y_dev), ("test", test, y_test)):
                if len(split_df) == 0:
                    model_rows.append(
                        {
                            "normalization": norm,
                            "model": name,
                            "split": split_name,
                            "accuracy": np.nan,
                            "macro_f1": np.nan,
                            "weighted_f1": np.nan,
                            "num_samples": 0,
                        }
                    )
                    continue
                pred = model.predict(split_df[FEATURES])
                acc = accuracy_score(y_true, pred)
                macro = f1_score(y_true, pred, average="macro", zero_division=0)
                model_rows.append(
                    {
                        "normalization": norm,
                        "model": name,
                        "split": split_name,
                        "accuracy": acc,
                        "macro_f1": macro,
                        "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0),
                        "num_samples": len(split_df),
                    }
                )
                if split_name == "dev" and macro > best_score:
                    best_name, best_score, best_model = name, macro, model
        if best_model is None:
            # Tiny smoke tests may not contain a dev split; use the first fitted model.
            best_name = "random_forest"
            best_model = models[best_name]
        assert best_model is not None and best_name is not None
        best_by_norm[norm] = (best_name, best_model)
        pred_all = best_model.predict(f[FEATURES])
        tmp = f[["row_idx"]].copy()
        tmp["learned_alpha"] = [CLASS_TO_ALPHA[int(x)] for x in pred_all]
        preds_by_norm[norm] = tmp

    model_df = pd.DataFrame(model_rows)
    model_df.to_csv(RESULTS / "router_model_comparison.csv", index=False)

    detail = []
    score_rows = []
    for idx, row in enumerate(rows):
        bm25_raw, dense_raw = precomputed[idx]
        bm25_rank = rank_from_scores(bm25_raw)
        dense_rank = rank_from_scores(dense_raw)
        rrf = rrf_scores(bm25_rank, dense_rank)
        for norm in NORMALIZATIONS:
            learned_alpha = float(preds_by_norm[norm].loc[preds_by_norm[norm]["row_idx"] == idx, "learned_alpha"].iloc[0])
            oracle_alpha = float(targets_df[(targets_df["row_idx"] == idx) & (targets_df["normalization"] == norm)]["oracle_alpha"].iloc[0])
            methods: list[tuple[str, float | None, list[str], dict[str, float]]] = [
                ("bm25_only", 1.0, bm25_rank, bm25_raw),
                ("dense_only", 0.0, dense_rank, dense_raw),
                ("rrf", None, rank_from_scores(rrf), rrf),
            ]
            for alpha in (0.25, 0.5, 0.75):
                ranking, scores = rank_for_alpha(bm25_raw, dense_raw, alpha, norm)
                methods.append((f"fixed_hybrid_{alpha:.2f}", alpha, ranking, scores))
            for name, alpha in (("oracle_adaptive", oracle_alpha), ("learned_adaptive", learned_alpha)):
                ranking, scores = rank_for_alpha(bm25_raw, dense_raw, alpha, norm)
                methods.append((name, alpha, ranking, scores))
            for method, alpha, ranking, scores in methods:
                if row.split != "test":
                    continue
                ev = evaluate(row, ranking, scores)
                detail.append(
                    {
                        "method": method,
                        "normalization": norm,
                        "alpha": "" if alpha is None else alpha,
                        "dataset": row.dataset,
                        "sample_id": row.sample_id,
                        "base_id": row.base_id,
                        "split": row.split,
                        "composition": row.composition,
                        "composition_count": row.composition_count,
                        "preference_dimension": row.preference_dimension,
                        **ev,
                    }
                )
        score_rows.append(
            {
                "sample_id": row.sample_id,
                "dataset": row.dataset,
                "split": row.split,
                "composition": row.composition,
                "composition_count": row.composition_count,
                "bm25_top1": max(bm25_raw.values()) if bm25_raw else 0.0,
                "dense_top1": max(dense_raw.values()) if dense_raw else 0.0,
                "bm25_mean": float(np.mean(list(bm25_raw.values()))) if bm25_raw else 0.0,
                "dense_mean": float(np.mean(list(dense_raw.values()))) if dense_raw else 0.0,
                "topk_overlap": len(set(bm25_rank[:TOP_K]) & set(dense_rank[:TOP_K])) / max(1, len(set(bm25_rank[:TOP_K]) | set(dense_rank[:TOP_K]))),
            }
        )

    detail_df = pd.DataFrame(detail)
    detail_df.to_csv(RESULTS / "per_sample_calibrated_hybrid.csv", index=False)
    summary = summarize(detail_df)
    summary.to_csv(RESULTS / "adaptive_hybrid_results_calibrated.csv", index=False)
    summary.rename(columns={"target_recall": "target recall", "MRR": "MRR"}).to_csv(RESULTS / "score_calibration_comparison.csv", index=False)

    alpha = detail_df[detail_df["method"].isin(["learned_adaptive", "oracle_adaptive"])].groupby(
        ["normalization", "method", "composition", "alpha"], dropna=False
    ).size().reset_index(name="num_samples")
    alpha.to_csv(RESULTS / "alpha_by_composition.csv", index=False)
    score_space = pd.DataFrame(score_rows)
    score_space.to_csv(RESULTS / "score_space_by_sample.csv", index=False)
    oracle_vs = summary[summary["method"].isin(["oracle_adaptive", "learned_adaptive", "bm25_only", "dense_only", "rrf", "fixed_hybrid_0.25", "fixed_hybrid_0.50", "fixed_hybrid_0.75"])].copy()
    oracle_vs.to_csv(RESULTS / "oracle_vs_learned.csv", index=False)

    # Feature importance for best RF if selected or fit a diagnostic RF on all train rows.
    imp_rows = []
    for norm in NORMALIZATIONS:
        f = features_df[features_df["normalization"] == norm].copy()
        t = targets_df[targets_df["normalization"] == norm].copy()
        merged = f.merge(t[["row_idx", "oracle_alpha"]], on="row_idx")
        train = merged[merged["split"] == "train"]
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(train[FEATURES], train["oracle_alpha"].map(lambda x: ALPHA_TO_CLASS[float(x)]))
        for feature, val in zip(FEATURES, rf.feature_importances_):
            imp_rows.append({"normalization": norm, "feature": feature, "importance": val})
    imp = pd.DataFrame(imp_rows).sort_values(["normalization", "importance"], ascending=[True, False])
    imp.to_csv(RESULTS / "feature_importance.csv", index=False)

    make_figures(summary, alpha, score_space, imp)

    best_rows = []
    for norm in NORMALIZATIONS:
        sub = summary[summary["normalization"] == norm]
        learned = sub[sub["method"] == "learned_adaptive"].iloc[0]
        fixed = sub[sub["method"].isin(["bm25_only", "dense_only", "rrf", "fixed_hybrid_0.25", "fixed_hybrid_0.50", "fixed_hybrid_0.75"])].sort_values("F_PS", ascending=False).iloc[0]
        oracle = sub[sub["method"] == "oracle_adaptive"].iloc[0]
        best_rows.append(
            {
                "normalization": norm,
                "best_fixed_method": fixed["method"],
                "best_fixed_F_PS": fixed["F_PS"],
                "learned_F_PS": learned["F_PS"],
                "oracle_F_PS": oracle["F_PS"],
                "learned_over_best_fixed": bool(learned["F_PS"] > fixed["F_PS"]),
                "learned_over_rrf": bool(learned["F_PS"] > float(sub[sub["method"] == "rrf"]["F_PS"].iloc[0])),
                "recommend_as_paper_method": bool(learned["F_PS"] > fixed["F_PS"] and learned["F_PS"] > float(sub[sub["method"] == "rrf"]["F_PS"].iloc[0])),
            }
        )
    verdict = pd.DataFrame(best_rows)
    verdict.to_csv(RESULTS / "calibrated_verdict.csv", index=False)

    report = "# Calibrated Hybrid Validation Report\n\n"
    report += "Dense score uses true Qwen3-Embedding-8B 4096 cosine similarity from batch embeddings; dense rank fallback is not used.\n\n"
    report += "## Verdict\n\n"
    report += "```text\n" + verdict.to_string(index=False) + "\n```\n\n"
    report += "## Summary\n\n"
    report += "```text\n" + summary.to_string(index=False) + "\n```\n"
    (NOTES / "calibrated_validation_report.md").write_text(report, encoding="utf-8")

    manifest = {
        "status": "complete",
        "batch_size": args.batch_size,
        "max_samples_per_dataset": args.max_samples_per_dataset,
        "dense_rank_fallback_used": False,
        "llm_generation_run": False,
        "embedding_api_called": False,
        "embedding_backend": "local Qwen/Qwen3-Embedding-8B transformers",
        "output_dir": str(OUT),
        "num_eval_rows": len(rows),
        "num_unique_texts": len(texts),
        "best_models": {k: v[0] for k, v in best_by_norm.items()},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (CODE / "run_calibrated_hybrid_full.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    print(summary.to_string(index=False), flush=True)


def make_figures(summary: pd.DataFrame, alpha: pd.DataFrame, score_space: pd.DataFrame, imp: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    sub = summary[summary["normalization"] == "minmax"]
    ax.scatter(sub["stability"], sub["plasticity"], s=80)
    for _, row in sub.iterrows():
        ax.text(row["stability"] + 0.004, row["plasticity"] + 0.004, row["method"], fontsize=8)
    ax.set_xlabel("Stability")
    ax.set_ylabel("Plasticity")
    ax.set_title("Calibrated Adaptive Hybrid Frontier (minmax)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "adaptive_frontier_calibrated.png", dpi=220)
    plt.close(fig)

    learned = alpha[(alpha["method"] == "learned_adaptive") & (alpha["normalization"] == "minmax")]
    if len(learned):
        pivot = learned.pivot_table(index="composition", columns="alpha", values="num_samples", aggfunc="sum", fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.set_ylabel("num test samples")
        ax.set_title("Learned Alpha by Composition (minmax)")
        fig.tight_layout()
        fig.savefig(FIGURES / "alpha_by_composition.png", dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(score_space["bm25_top1"], score_space["dense_top1"], alpha=0.65, s=22)
    ax.set_xlabel("BM25 top-1 raw score")
    ax.set_ylabel("Dense top-1 cosine")
    ax.set_title("BM25-Dense Score Space")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "score_space_comparison.png", dpi=220)
    plt.close(fig)

    top = imp[imp["normalization"] == "minmax"].head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Router Feature Importance (RF diagnostic, minmax)")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_importance.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
