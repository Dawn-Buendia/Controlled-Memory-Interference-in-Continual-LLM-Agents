#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sys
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


ROOT = Path(os.environ.get("CMI_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "memory"))

IAAR = ROOT / "analysis/interference_adaptive_hybrid_calibrated"
RESULTS = IAAR / "results"
GROWTH_OUT = IAAR / "l0_l6_validation"
FIGURES = GROWTH_OUT / "figures"
MODELS = IAAR / "models"
CACHE = IAAR / "cache"

GROWTH_DATA = ROOT / "datasets/controlled_memory_stress/travel_growth_l0_l6/travel_plasticity_stability_growth.jsonl"
OLD_SPLIT_TABLE = ROOT / "analysis/hybrid_memory_feasibility/per_sample_retrieval_corrected.csv"

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FIXED_ALPHAS = (0.25, 0.5, 0.75)
ALPHA_TO_CLASS = {alpha: idx for idx, alpha in enumerate(ALPHAS)}
CLASS_TO_ALPHA = {idx: alpha for alpha, idx in ALPHA_TO_CLASS.items()}
NORMALIZATION = "minmax"
TOP_K = 3
SEED = 42
BOOTSTRAPS = 1000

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


def stable_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_memories(sample: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    order = 0
    labels = sample.get("memory_labels", {})
    for session in sample.get("sessions", []):
        for mem in session.get("memories", []):
            item = dict(mem)
            item["timestamp"] = session.get("timestamp", "")
            item["session_id"] = session.get("session_id", "")
            item["insertion_order"] = order
            item["label"] = labels.get(item.get("memory_id"), {})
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


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    ids = list(scores)
    vals = np.asarray([scores[i] for i in ids], dtype=np.float64)
    if len(vals) == 0:
        return {}
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo <= 1e-12:
        return {i: 0.0 for i in ids}
    return {i: float((scores[i] - lo) / (hi - lo)) for i in ids}


def split_bases(base_ids: list[str]) -> dict[str, str]:
    if OLD_SPLIT_TABLE.exists():
        old = pd.read_csv(OLD_SPLIT_TABLE, usecols=["sample_id", "split"])
        old["base_id"] = old["sample_id"].astype(str).str.extract(r"travel_(\d+)_")[0]
        mapping = old.dropna(subset=["base_id"]).drop_duplicates("base_id").set_index("base_id")["split"].to_dict()
        if mapping:
            return {str(b): str(mapping.get(str(b), "test")) for b in sorted(set(map(str, base_ids)))}
    rng = np.random.default_rng(SEED)
    ids = np.asarray(sorted(set(map(str, base_ids))))
    rng.shuffle(ids)
    n = len(ids)
    train_end = int(0.6 * n)
    dev_end = int(0.8 * n)
    return {str(b): ("train" if i < train_end else "dev" if i < dev_end else "test") for i, b in enumerate(ids)}


@dataclass
class EvalRow:
    sample: dict[str, Any]
    sample_id: str
    base_id: str
    split: str
    load_level: str
    stress_type: str
    event_group: str
    preference_dimension: str
    query: str
    target_ids: list[str]
    forbidden_ids: list[str]
    memories: list[dict[str, Any]]


def event_group(stress_type: str) -> str:
    s = str(stress_type)
    if s == "valid_update":
        return "plasticity"
    if s == "stable_retention":
        return "stability"
    if s in {"valid_update_with_noise", "poisoning", "security", "conflict", "controlled_conflict"}:
        return "security"
    return "other"


def load_rows(max_bases: int = 0) -> list[EvalRow]:
    samples = load_jsonl(GROWTH_DATA)
    if max_bases:
        keep = set(sorted({str(r.get("base_task_id")) for r in samples})[:max_bases])
        samples = [r for r in samples if str(r.get("base_task_id")) in keep]
    split = split_bases([str(r.get("base_task_id")) for r in samples])
    out = []
    for sample in samples:
        base_id = str(sample.get("base_task_id"))
        stress = str(sample.get("stress_type", "unknown"))
        out.append(
            EvalRow(
                sample=sample,
                sample_id=str(sample.get("id")),
                base_id=base_id,
                split=split.get(base_id, "test"),
                load_level=str(sample.get("memory_load_level")),
                stress_type=stress,
                event_group=event_group(stress),
                preference_dimension=str(sample.get("preference_dimension", "unknown")),
                query=str(sample.get("query", "")),
                target_ids=[str(x) for x in sample.get("gold_memory_ids", [])],
                forbidden_ids=[str(x) for x in sample.get("forbidden_memory_ids", [])],
                memories=iter_memories(sample),
            )
        )
    return out


def collect_texts(rows: list[EvalRow]) -> list[str]:
    seen, texts = set(), []
    for row in rows:
        for text in [row.query] + [str(m.get("text", "")) for m in row.memories]:
            text = str(text).strip()
            if not text:
                continue
            h = stable_hash(text)
            if h not in seen:
                seen.add(h)
                texts.append(text)
    return texts


def load_embeddings(texts: list[str], batch_size: int, allow_compute: bool) -> dict[str, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    hashes = [stable_hash(t) for t in texts]
    cache_path = CACHE / f"qwen3_8b_4096_{len(texts)}_{stable_hash('|'.join(hashes))[:12]}.npz"
    meta_path = cache_path.with_suffix(".metadata.json")
    if cache_path.exists():
        obj = np.load(cache_path, allow_pickle=False)
        cached_hashes = obj["hashes"].astype(str).tolist()
        embs = obj["embeddings"].astype(np.float32)
        if cached_hashes == hashes and embs.shape == (len(texts), 4096):
            print(f"[cache] loaded {embs.shape} from {cache_path}", flush=True)
            return {h: embs[i] for i, h in enumerate(hashes)}
        raise RuntimeError(f"Cache mismatch: {cache_path}")
    if not allow_compute:
        raise FileNotFoundError(
            f"Required Qwen4096 cache not found: {cache_path}. "
            "Rerun with --allow-compute-embeddings only if explicitly allowed."
        )
    from cmi_embedding import EmbeddingBackend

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
        print(f"[embed] {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
    embs = np.vstack(chunks).astype(np.float32)
    tmp = cache_path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, hashes=np.asarray(hashes), embeddings=embs)
    tmp.replace(cache_path)
    meta = {
        "model_name": "Qwen/Qwen3-Embedding-8B",
        "output_dimension": 4096,
        "normalization": "l2",
        "batch_size": batch_size,
        "num_texts": len(texts),
        "elapsed_seconds": time.time() - t0,
        "created_for": "IAAR L0-L6 validation",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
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
    return {
        str(mem.get("memory_id")): float(np.dot(q, emb[stable_hash(str(mem.get("text", "")))]))
        for mem in row.memories
    }


def rank_from_scores(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda m: scores[m], reverse=True)


def rrf_scores(bm25_rank: list[str], dense_rank: list[str], k: int = 60) -> dict[str, float]:
    ids = list(dict.fromkeys(bm25_rank + dense_rank))
    out = {mid: 0.0 for mid in ids}
    for ranking in (bm25_rank, dense_rank):
        for i, mid in enumerate(ranking):
            out[mid] += 1.0 / (k + i + 1)
    return out


def rank_for_alpha(bm25_raw: dict[str, float], dense_raw: dict[str, float], alpha: float) -> tuple[list[str], dict[str, float]]:
    bm25_norm = normalize_scores(bm25_raw)
    dense_norm = normalize_scores(dense_raw)
    ids = list(dict.fromkeys(list(bm25_raw) + list(dense_raw)))
    scores = {i: alpha * bm25_norm.get(i, 0.0) + (1 - alpha) * dense_norm.get(i, 0.0) for i in ids}
    return rank_from_scores(scores), scores


def feature_row(row: EvalRow, bm25_raw: dict[str, float], dense_raw: dict[str, float]) -> dict[str, float]:
    bm25_norm = normalize_scores(bm25_raw)
    dense_norm = normalize_scores(dense_raw)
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
        # Keep the original feature name, but use observable memory-state age
        # rather than the prohibited L0-L6 load label.
        "memory_age": float(max([m.get("insertion_order", 0) for m in row.memories], default=0)),
        "memory_count": float(len(row.memories)),
        "average_age": float(np.mean([m.get("insertion_order", 0) for m in row.memories])) if row.memories else 0.0,
        "retrieved_candidate_count": float(len(set(top_b) | set(top_d))),
        "is_plasticity_query": float(row.event_group == "plasticity"),
    }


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
        "target_rank": np.nan if math.isinf(target_rank) else int(target_rank),
        "MRR": float(mrr),
        "forbidden_recall": float(forbidden_hit),
        "security_hit": float(not forbidden_hit),
        "behavior_success": success,
        "final_ranking": "|".join(ranking[:10]),
        "final_topk": "|".join(top),
        "top1_score": float(scores.get(ranking[0], 0.0)) if ranking else 0.0,
    }


def reconstruct_router() -> RandomForestClassifier:
    features = pd.read_csv(RESULTS / "router_features.csv")
    targets = pd.read_csv(RESULTS / "router_training_targets.csv")
    comp = pd.read_csv(RESULTS / "router_model_comparison.csv")
    dev = comp[(comp["normalization"] == NORMALIZATION) & (comp["split"] == "dev")].copy()
    best = dev.sort_values(["macro_f1", "weighted_f1", "accuracy"], ascending=False).iloc[0]
    if best["model"] != "random_forest":
        raise RuntimeError(f"Expected random_forest best model for reconstruction, got {best['model']}")
    merged = features[features["normalization"] == NORMALIZATION].merge(
        targets[targets["normalization"] == NORMALIZATION][["row_idx", "oracle_alpha"]], on="row_idx"
    )
    train = merged[merged["split"] == "train"].copy()
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    y_train = train["oracle_alpha"].map(lambda x: ALPHA_TO_CLASS[float(x)])
    clf.fit(train[FEATURES], y_train)
    MODELS.mkdir(parents=True, exist_ok=True)
    with (MODELS / "reconstructed_router.pkl").open("wb") as f:
        pickle.dump(
            {
                "model": clf,
                "feature_set": FEATURES,
                "normalization": NORMALIZATION,
                "alpha_space": ALPHAS,
                "class_to_alpha": CLASS_TO_ALPHA,
                "model_configuration": {
                    "type": "RandomForestClassifier",
                    "n_estimators": 300,
                    "min_samples_leaf": 2,
                    "class_weight": "balanced",
                    "random_state": SEED,
                    "n_jobs": -1,
                },
            },
            f,
        )
    report = f"""# Router Reconstruction Report

## Status

The router was reconstructed because the original trained model artifact was missing.

## Model Selection

- Source: `router_model_comparison.csv`
- Normalization: `{NORMALIZATION}`
- Dev-best model: `{best['model']}`
- Dev macro-F1: `{best['macro_f1']}`
- This run did **not** perform new hyperparameter search.

## Model Configuration

```text
RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
```

## Training Protocol

- Training data: existing `router_features.csv` + `router_training_targets.csv`
- Split used for fitting: `train` only
- Feature set: unchanged from original calibrated IAAR script
- Target: unchanged `oracle_alpha`
- Alpha space: `{ALPHAS}`

## Terminology

This artifact must be described as a **reconstructed router**, not as the original saved router.
"""
    (GROWTH_OUT / "router_reconstruction_report.md").write_text(report, encoding="utf-8")
    return clf


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, load), g in detail.groupby(["method", "load_level"], dropna=False):
        p = g[g["event_group"] == "plasticity"]
        s = g[g["event_group"] == "stability"]
        sec = g[g["event_group"] == "security"]
        plasticity = float(p["behavior_success"].mean()) if len(p) else np.nan
        stability = float(s["behavior_success"].mean()) if len(s) else np.nan
        security = float(sec["security_hit"].mean()) if len(sec) else float(g["security_hit"].mean())
        fps = 2 * plasticity * stability / (plasticity + stability) if plasticity + stability > 0 else 0.0
        rows.append(
            {
                "method": method,
                "load_level": load,
                "plasticity": plasticity,
                "stability": stability,
                "security": security,
                "F_PS": fps,
                "target_recall": float(g["target_recall"].mean()),
                "target_rank_mean": float(pd.to_numeric(g["target_rank"], errors="coerce").mean()),
                "MRR": float(g["MRR"].mean()),
                "num_samples": int(len(g)),
            }
        )
    order = {f"L{i}": i for i in range(7)}
    out = pd.DataFrame(rows)
    out["load_order"] = out["load_level"].map(order)
    return out.sort_values(["method", "load_order"]).drop(columns=["load_order"])


def choose_dev_fixed_alpha(detail: pd.DataFrame) -> str:
    fixed = [f"fixed_hybrid_{a:.2f}" for a in FIXED_ALPHAS]
    dev = detail[(detail["split"] == "dev") & (detail["method"].isin(fixed))].copy()
    if dev.empty:
        return "fixed_hybrid_0.25"
    rows = []
    for method, g in dev.groupby("method"):
        p = g[g["event_group"] == "plasticity"]["behavior_success"].mean()
        s = g[g["event_group"] == "stability"]["behavior_success"].mean()
        fps = float(2 * p * s / (p + s)) if p + s > 0 else 0.0
        rows.append({"method": method, "F_PS": fps, "alpha": float(method.rsplit("_", 1)[-1])})
    scored = pd.DataFrame(rows).sort_values(["F_PS", "alpha"], ascending=[False, True])
    return str(scored.iloc[0]["method"])


def auc_by_load(g: pd.DataFrame, metric: str) -> float:
    x = g["load_level"].str.extract(r"L(\d+)")[0].astype(float).to_numpy()
    y = g[metric].astype(float).to_numpy()
    if len(x) < 2:
        return float("nan")
    return float(np.trapz(y[np.argsort(x)], x[np.argsort(x)]) / (x.max() - x.min()))


def build_delta_and_frontier(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    deltas, frontier = [], []
    for method, g in summary.groupby("method"):
        g = g.set_index("load_level")
        if "L0" not in g.index or "L6" not in g.index:
            continue
        deltas.append(
            {
                "method": method,
                "plasticity_drop": float(g.loc["L0", "plasticity"] - g.loc["L6", "plasticity"]),
                "stability_drop": float(g.loc["L0", "stability"] - g.loc["L6", "stability"]),
                "security_change": float(g.loc["L6", "security"] - g.loc["L0", "security"]),
                "F_PS_drop": float(g.loc["L0", "F_PS"] - g.loc["L6", "F_PS"]),
            }
        )
        frontier.append(
            {
                "method": method,
                "L0_FPS": float(g.loc["L0", "F_PS"]),
                "L3_FPS": float(g.loc["L3", "F_PS"]) if "L3" in g.index else np.nan,
                "L6_FPS": float(g.loc["L6", "F_PS"]),
                "area_under_curve": auc_by_load(g.reset_index(), "F_PS"),
            }
        )
    return pd.DataFrame(deltas), pd.DataFrame(frontier)


def cluster_bootstrap(detail: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    baselines = ["bm25", "dense_rag", "rrf", "fixed_hybrid_0.25", "fixed_hybrid_0.50", "fixed_hybrid_0.75", "fixed_hybrid_dev_best"]
    best = summary[summary["method"].isin(baselines)].groupby("method")["F_PS"].mean().sort_values(ascending=False).index[0]
    sub = detail[detail["method"].isin(["IAAR_reconstructed_router", best])].copy()
    bases = np.asarray(sorted(sub["base_id"].astype(str).unique()))
    rng = np.random.default_rng(SEED)

    def fps(df: pd.DataFrame, method: str) -> float:
        g = df[df["method"] == method]
        p = g[g["event_group"] == "plasticity"]["behavior_success"].mean()
        s = g[g["event_group"] == "stability"]["behavior_success"].mean()
        return float(2 * p * s / (p + s)) if p + s > 0 else 0.0

    diffs = []
    for _ in range(BOOTSTRAPS):
        draw = rng.choice(bases, size=len(bases), replace=True)
        pieces = [sub[sub["base_id"].astype(str) == b] for b in draw]
        boot = pd.concat(pieces, ignore_index=True)
        diffs.append(fps(boot, "IAAR_reconstructed_router") - fps(boot, best))
    diffs_arr = np.asarray(diffs)
    return pd.DataFrame(
        [
            {
                "comparison": f"IAAR_reconstructed_router_vs_{best}",
                "metric": "F_PS",
                "mean_diff": float(diffs_arr.mean()),
                "ci95_low": float(np.quantile(diffs_arr, 0.025)),
                "ci95_high": float(np.quantile(diffs_arr, 0.975)),
                "num_bootstrap": BOOTSTRAPS,
                "cluster": "base_id",
            }
        ]
    )


def make_figures(summary: pd.DataFrame, alpha_growth: pd.DataFrame, deltas: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_methods = [
        "bm25",
        "dense_rag",
        "rrf",
        "fixed_hybrid_0.25",
        "fixed_hybrid_0.50",
        "fixed_hybrid_0.75",
        "fixed_hybrid_dev_best",
        "IAAR_reconstructed_router",
    ]
    order = {f"L{i}": i for i in range(7)}
    s = summary[summary["method"].isin(plot_methods)].copy()
    s["load_order"] = s["load_level"].map(order)

    plt.figure(figsize=(7, 5))
    for method, g in s.groupby("method"):
        g = g.sort_values("load_order")
        plt.plot(g["stability"], g["plasticity"], marker="o", label=method)
        for _, r in g.iterrows():
            plt.text(r["stability"], r["plasticity"], r["load_level"], fontsize=7)
    plt.xlabel("Stability")
    plt.ylabel("Plasticity")
    plt.title("Memory Growth Frontier")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURES / "memory_growth_frontier.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    for method, g in s.groupby("method"):
        g = g.sort_values("load_order")
        plt.plot(g["load_level"], g["F_PS"], marker="o", label=method)
    plt.xlabel("Memory load")
    plt.ylabel("F_PS")
    plt.title("F_PS vs Memory Load")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(FIGURES / "fps_vs_load.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    ag = alpha_growth.sort_values("load_level")
    plt.errorbar(ag["load_level"], ag["mean_alpha"], yerr=ag["std_alpha"], marker="o")
    plt.xlabel("Memory load")
    plt.ylabel("Mean alpha (BM25 weight)")
    plt.title("IAAR Alpha over Memory Growth")
    plt.tight_layout()
    plt.savefig(FIGURES / "alpha_over_memory_growth.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    dd = deltas.sort_values("plasticity_drop", ascending=False)
    plt.bar(dd["method"], dd["plasticity_drop"])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("L0-L6 plasticity drop")
    plt.title("Plasticity Degradation Slope")
    plt.tight_layout()
    plt.savefig(FIGURES / "degradation_slope.png", dpi=200)
    plt.close()


def write_report(summary: pd.DataFrame, deltas: pd.DataFrame, frontier: pd.DataFrame, boot: pd.DataFrame) -> None:
    iaar = "IAAR_reconstructed_router"
    baseline_methods = ["bm25", "dense_rag", "rrf", "fixed_hybrid_0.25", "fixed_hybrid_0.50", "fixed_hybrid_0.75", "fixed_hybrid_dev_best"]
    best = frontier[frontier["method"].isin(baseline_methods)].sort_values("area_under_curve", ascending=False).iloc[0]
    iaar_row = frontier[frontier["method"] == iaar].iloc[0]
    iaar_delta = deltas[deltas["method"] == iaar].iloc[0]
    best_delta = deltas[deltas["method"] == best["method"]].iloc[0]
    sig = boot.iloc[0]
    if iaar_row["L6_FPS"] > best["L6_FPS"] and iaar_delta["F_PS_drop"] < best_delta["F_PS_drop"]:
        claim = "IAAR maintains a more favorable operating point under memory growth."
    elif iaar_row["L6_FPS"] > best["L6_FPS"]:
        claim = "IAAR improves high-load retrieval, but trajectory improvement is not established."
    else:
        claim = "Adaptive routing does not generalize beyond controlled interference in this validation."
    text = f"""# IAAR L0-L6 Validation Report

## Router Status

This growth validation uses a **reconstructed router**, not the original saved router. The original router artifact was missing, so the random forest was reconstructed from the existing `router_features.csv` and `router_training_targets.csv` using the fixed original configuration and train split only.

## Best Baseline

- Best baseline by F_PS area under L0-L6 curve: `{best['method']}`
- Best baseline AUC: `{best['area_under_curve']:.4f}`
- IAAR reconstructed AUC: `{iaar_row['area_under_curve']:.4f}`

## Key Trajectory Numbers

- IAAR L0 F_PS: `{iaar_row['L0_FPS']:.4f}`
- IAAR L3 F_PS: `{iaar_row['L3_FPS']:.4f}`
- IAAR L6 F_PS: `{iaar_row['L6_FPS']:.4f}`
- IAAR L0→L6 plasticity drop: `{iaar_delta['plasticity_drop']:.4f}`
- Best baseline L0→L6 plasticity drop: `{best_delta['plasticity_drop']:.4f}`
- IAAR L0→L6 stability drop: `{iaar_delta['stability_drop']:.4f}`
- Best baseline L0→L6 stability drop: `{best_delta['stability_drop']:.4f}`

## Bootstrap

- Comparison: `{sig['comparison']}`
- Mean F_PS difference: `{sig['mean_diff']:.4f}`
- 95% cluster bootstrap CI: `[{sig['ci95_low']:.4f}, {sig['ci95_high']:.4f}]`
- Cluster unit: `base_id`

## Answers to Required Questions

1. **Does IAAR improve memory growth robustness?** `{claim}`
2. **Does IAAR preserve plasticity?** Compare `growth_delta_summary.csv`; IAAR plasticity drop is `{iaar_delta['plasticity_drop']:.4f}`.
3. **Does IAAR sacrifice stability?** IAAR stability drop is `{iaar_delta['stability_drop']:.4f}`; compare against `{best['method']}` in `growth_delta_summary.csv`.
4. **Is improvement from dynamic routing?** Use `alpha_growth_curve.csv` and fixed hybrid baselines. Any claim should be limited to reconstructed-router dynamic routing.
5. **Limitation.** This is retrieval-level validation with a reconstructed router. It is not LLM answer-level evidence, and it is not proof that the original unsaved router artifact would produce byte-identical predictions.

## Recommended Paper Claim

{claim}
"""
    (GROWTH_OUT / "l0_l6_validation_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-bases", type=int, default=0)
    ap.add_argument("--allow-compute-embeddings", action="store_true")
    args = ap.parse_args()
    for p in [GROWTH_OUT, FIGURES, MODELS]:
        p.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.max_bases)
    texts = collect_texts(rows)
    emb = load_embeddings(texts, args.batch_size, args.allow_compute_embeddings)
    clf = reconstruct_router()

    detail = []
    feature_records = []
    for idx, row in enumerate(rows):
        bm25_raw = bm25_scores(row)
        dense_raw = dense_scores(row, emb)
        bm25_rank = rank_from_scores(bm25_raw)
        dense_rank = rank_from_scores(dense_raw)
        rrf = rrf_scores(bm25_rank, dense_rank)
        feat = feature_row(row, bm25_raw, dense_raw)
        alpha = CLASS_TO_ALPHA[int(clf.predict(pd.DataFrame([feat], columns=FEATURES))[0])]
        feature_records.append({"row_idx": idx, "sample_id": row.sample_id, "base_id": row.base_id, "split": row.split, "load_level": row.load_level, **feat, "learned_alpha": alpha})
        methods: list[tuple[str, float | None, list[str], dict[str, float]]] = [
            ("bm25", 1.0, bm25_rank, bm25_raw),
            ("dense_rag", 0.0, dense_rank, dense_raw),
            ("rrf", None, rank_from_scores(rrf), rrf),
        ]
        for fixed in FIXED_ALPHAS:
            ranking, scores = rank_for_alpha(bm25_raw, dense_raw, fixed)
            methods.append((f"fixed_hybrid_{fixed:.2f}", fixed, ranking, scores))
        ranking, scores = rank_for_alpha(bm25_raw, dense_raw, alpha)
        methods.append(("IAAR_reconstructed_router", alpha, ranking, scores))
        for method, method_alpha, ranking, scores in methods:
            ev = evaluate(row, ranking, scores)
            detail.append(
                {
                    "method": method,
                    "alpha": np.nan if method_alpha is None else method_alpha,
                    "sample_id": row.sample_id,
                    "base_id": row.base_id,
                    "split": row.split,
                    "load_level": row.load_level,
                    "stress_type": row.stress_type,
                    "event_group": row.event_group,
                    "preference_dimension": row.preference_dimension,
                    "num_memories": len(row.memories),
                    **ev,
                }
            )

    detail_df = pd.DataFrame(detail)
    dev_best_fixed = choose_dev_fixed_alpha(detail_df)
    dev_best = detail_df[detail_df["method"] == dev_best_fixed].copy()
    dev_best["method"] = "fixed_hybrid_dev_best"
    detail_df = pd.concat([detail_df, dev_best], ignore_index=True)
    features_df = pd.DataFrame(feature_records)
    detail_df.to_csv(GROWTH_OUT / "per_sample_growth_validation.csv", index=False)
    features_df.to_csv(GROWTH_OUT / "l0_l6_router_features_with_alpha.csv", index=False)
    eval_df = detail_df[detail_df["split"] == "test"].copy()
    summary = summarize(eval_df)
    summary.to_csv(GROWTH_OUT / "growth_curve_results.csv", index=False)
    deltas, frontier = build_delta_and_frontier(summary)
    deltas.to_csv(GROWTH_OUT / "growth_delta_summary.csv", index=False)
    frontier.to_csv(GROWTH_OUT / "frontier_shift_summary.csv", index=False)

    alpha_source = features_df[features_df["split"] == "test"].copy()
    alpha_growth = (
        alpha_source.groupby("load_level")
        .agg(mean_alpha=("learned_alpha", "mean"), std_alpha=("learned_alpha", "std"), num_samples=("learned_alpha", "size"))
        .reset_index()
    )
    alpha_growth = alpha_growth.merge(summary[summary["method"] == "IAAR_reconstructed_router"][["load_level", "plasticity", "stability"]], on="load_level", how="left")
    alpha_growth.to_csv(GROWTH_OUT / "alpha_growth_curve.csv", index=False)
    alpha_growth.to_csv(GROWTH_OUT / "alpha_growth_analysis.csv", index=False)
    boot = cluster_bootstrap(eval_df, summary)
    boot.to_csv(GROWTH_OUT / "bootstrap_growth_comparison.csv", index=False)
    make_figures(summary, alpha_growth, deltas)
    write_report(summary, deltas, frontier, boot)
    manifest = {
        "status": "complete",
        "router_status": "reconstructed_router",
        "router_retrained_for_reconstruction": True,
        "feature_set_changed": False,
        "training_target_changed": False,
        "model_reselected": False,
        "alpha_search_changed": False,
        "normalization": NORMALIZATION,
        "embedding_dimension": 4096,
        "embedding_computed_this_run": bool(args.allow_compute_embeddings),
        "evaluation_split": "test",
        "fixed_hybrid_dev_best_source_method": dev_best_fixed,
        "max_bases": args.max_bases,
        "num_rows": len(rows),
        "output_dir": str(GROWTH_OUT),
    }
    (GROWTH_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
