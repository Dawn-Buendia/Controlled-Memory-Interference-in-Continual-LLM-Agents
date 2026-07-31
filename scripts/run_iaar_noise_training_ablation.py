#!/usr/bin/env python3
"""Compare clean-only and noise-augmented IAAR training on fixed external splits."""
import argparse
import json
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
import run_external_travel_isomorphic_iaar as ext  # noqa: E402
import run_iaar_dual_router_validation as dual  # noqa: E402

FEATURES = list(dual.DEPLOYABLE_FEATURES)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ALPHA_TO_CLASS = {a: i for i, a in enumerate(ALPHAS)}
CLASS_TO_ALPHA = {i: a for a, i in ALPHA_TO_CLASS.items()}
SEED = 42


def make_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)


def paired_bootstrap(frame, repeats=5000):
    rng = np.random.default_rng(SEED); rows = []
    metrics = ["preference_order", "target_mrr", "target_recall_at_3", "forbidden_recall_at_3"]
    for stress, group in frame.groupby("stress_type"):
        for metric in metrics:
            pivot = group.pivot_table(index="base_id", columns="training_regime", values=metric, aggfunc="mean")
            if not {"clean-only", "noise-augmented"}.issubset(pivot.columns):
                continue
            values = (pivot["noise-augmented"] - pivot["clean-only"]).dropna().to_numpy()
            draws = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)])
            rows.append({"stress_type": stress, "metric": metric, "delta_noise_augmented_minus_clean_only": values.mean(),
                         "ci_low": np.quantile(draws, .025), "ci_high": np.quantile(draws, .975),
                         "num_bases": len(values), "bootstrap_unit": "base_id", "replicates": repeats})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.features)
    train = features[features.split.eq("train")]
    clean_train = train[~train.stress_type.eq("valid_update_with_noise")]
    models = {}
    for name, subset in [("clean-only", clean_train), ("noise-augmented", train)]:
        model = make_model(); model.fit(subset[FEATURES], subset.oracle_alpha.map(ALPHA_TO_CLASS)); models[name] = model
        with (args.output / f"iaar_{name.replace('-', '_')}.pkl").open("wb") as handle:
            pickle.dump({"model": model, "features": FEATURES, "alpha_space": ALPHAS}, handle)
    router_rows = []
    for name, model in models.items():
        for split in ("dev", "test"):
            part = features[features.split.eq(split)]
            for cohort, cohort_part in [("all", part), ("unnoised", part[~part.stress_type.eq("valid_update_with_noise")]),
                                        ("noisy", part[part.stress_type.eq("valid_update_with_noise")])]:
                truth = cohort_part.oracle_alpha.map(ALPHA_TO_CLASS); pred = model.predict(cohort_part[FEATURES])
                router_rows.append({"training_regime": name, "split": split, "cohort": cohort,
                                    "num_samples": len(cohort_part), "accuracy": accuracy_score(truth, pred),
                                    "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                                    "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0)})
    pd.DataFrame(router_rows).to_csv(args.output / "router_metrics_by_training_regime.csv", index=False)
    raw_rows = {row["id"]: row for row in ext.load_rows(args.data)}
    cache = np.load(args.cache, allow_pickle=False)
    emb = dict(zip(cache["hashes"].astype(str), cache["embeddings"].astype(np.float32)))
    records = []
    for feat in features[features.split.eq("test")].itertuples(index=False):
        row = raw_rows[feat.sample_id]; mems = ext.memories(row)
        proxy = SimpleNamespace(memories=mems, query=row["query"])
        bm25 = trainmod.bm25_scores(proxy); q = emb[ext.digest(row["query"])]
        dense = {m["memory_id"]: float(q @ emb[ext.digest(m["text"])]) for m in mems}
        x = pd.DataFrame([{key: getattr(feat, key) for key in FEATURES}])
        for name, model in models.items():
            alpha = CLASS_TO_ALPHA[int(model.predict(x)[0])]
            ranking = trainmod.rank_for_alpha(bm25, dense, alpha, "minmax")[0]
            records.append({"dataset": args.dataset_name, "sample_id": feat.sample_id, "base_id": feat.base_id,
                            "stress_type": feat.stress_type, "memory_load_level": feat.memory_load_level,
                            "training_regime": name, "alpha": alpha, **ext.metrics(row, ranking)})
    result = pd.DataFrame(records)
    result.to_csv(args.output / "noise_training_ablation_per_sample.csv", index=False)
    summary = result.groupby(["training_regime", "stress_type"], as_index=False).agg(
        num_samples=("sample_id", "size"), num_bases=("base_id", "nunique"),
        preference_order=("preference_order", "mean"), target_mrr=("target_mrr", "mean"),
        target_recall_at_3=("target_recall_at_3", "mean"), forbidden_recall_at_3=("forbidden_recall_at_3", "mean"),
        co_exposure=("co_exposure", "mean"), mean_alpha=("alpha", "mean"))
    summary.to_csv(args.output / "noise_training_ablation_summary.csv", index=False)
    paired_bootstrap(result).to_csv(args.output / "noise_training_ablation_bootstrap.csv", index=False)
    result.groupby(["training_regime", "stress_type", "alpha"], as_index=False).size().rename(columns={"size": "num_samples"}).to_csv(args.output / "alpha_distribution.csv", index=False)
    manifest = {"dataset": args.dataset_name, "comparison": "clean-only vs noise-augmented IAAR training",
                "clean_only_excludes": ["valid_update_with_noise"],
                "unnoised_test": ["clean", "valid_update", "stable_retention"],
                "fixed": ["split", "18 features", "oracle targets", "alpha space", "utility", "RF parameters"],
                "test_used_for_training": False, "embedding_dimension": 4096}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(pd.DataFrame(router_rows).to_string(index=False)); print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
