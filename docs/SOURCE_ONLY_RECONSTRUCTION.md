# Source-only CMI reconstruction

## Scope

The release does not contain original datasets, transformed CMI datasets,
candidate-base records, or per-sample model outputs. It provides official
upstream links and author-written scripts that reconstruct the external CMI
protocol into a user-selected directory.

Official sources:

- PERMA: `https://huggingface.co/datasets/ustclsc/PERMA`
- LongMemEval: `https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned`
- HorizonBench: `https://huggingface.co/datasets/stellalisy/HorizonBench`
- MEME: `https://huggingface.co/datasets/meme-benchmark/MEME`
- TravelPlanner: `https://github.com/OSU-NLP-Group/TravelPlanner`
- MemoryArena integration: `https://github.com/ZexueHe/MemoryArena`

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `HF_TOKEN` only if the upstream service requires authentication. Set
`DEEPSEEK_API_KEY` before reconstructing LongMemEval because its previous state
is extracted blindly from the older session and then filtered by confidence,
value difference, and verbatim evidence support.

Use `--sources longmemeval --longmemeval-prepare-only` to download, filter, and
write the blind-extraction input without making a provider call.

## Unified build

The following command writes all downloaded and generated records outside the
repository:

```bash
python scripts/reconstruct_external_cmi.py \
  --allow-download \
  --work /tmp/cmi-reconstruction-work \
  --output /tmp/cmi-reconstructed-data
```

To avoid a model call, reconstruct only deterministic sources:

```bash
python scripts/reconstruct_external_cmi.py \
  --allow-download \
  --sources perma horizonbench meme \
  --work /tmp/cmi-reconstruction-work \
  --output /tmp/cmi-reconstructed-data
```

Locally downloaded PERMA, LongMemEval, or MEME files can be supplied with
`--perma-root`, `--longmemeval-file`, and `--meme-file`. Use the source-specific
revision arguments to pin immutable Hugging Face commit hashes rather than
`main`.

## Generated structure

Each source build contains:

- normalized candidate bases generated from the upstream source;
- L0--L6 clean, valid-update, stable-retention, and noisy-update records;
- fixed-L3 poisoning records;
- protocol and semantic audit reports.

The output root also contains `reconstruction_manifest.json`, which records
the requested and resolved upstream revisions and every executed command.

## Reproducibility boundary

PERMA, HorizonBench, and MEME are deterministic conditional on the same
upstream revision and Python dependencies. LongMemEval uses a constrained
provider-backed extraction step. A current provider model may accept a
different subset than the 46 paper-cutoff cases, although every accepted case
must pass the same confidence and evidence rules. Consequently, this package
supports protocol-equivalent replication, not guaranteed byte-identical
reconstruction of the private paper-cutoff datasets.

Aggregate tables under `results/paper_tables/` remain the archival record of
the paper results. They must not be presented as outputs of a fresh build unless
the rerun independently reproduces them.

## Release smoke test

On 2026-08-01, live one-base builds from the official PERMA, HorizonBench, and
MEME sources each produced 28 L0--L6 rows (four event types by seven loads) and
20 fixed-L3 rows (four L3 event records by five interventions), with zero
structural and pairing failures. The resolved source revisions were recorded by
the generated manifests. LongMemEval's complete 50-candidate/46-accepted path
was previously audited; repeating it requires the full upstream download and a
new provider-backed extraction, so its fresh accepted count is intentionally
not asserted by this source-only package.
