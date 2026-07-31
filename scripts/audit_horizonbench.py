from datasets import get_dataset_config_names, load_dataset
import json


def short(value, limit=400):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


repo = "stellalisy/HorizonBench"
configs = get_dataset_config_names(repo)
out = {"configs": configs, "datasets": {}}
for config in configs:
    dataset = load_dataset(repo, config)
    config_info = {"splits": {}}
    for split, rows in dataset.items():
        first = rows[0] if len(rows) else {}
        config_info["splits"][split] = {
            "num_rows": len(rows),
            "features": str(rows.features),
            "keys": list(first),
            "types": {key: type(value).__name__ for key, value in first.items()},
            "first_row_short": {key: short(value) for key, value in first.items()},
        }
    out["datasets"][config] = config_info
print(json.dumps(out, ensure_ascii=False, indent=2))
