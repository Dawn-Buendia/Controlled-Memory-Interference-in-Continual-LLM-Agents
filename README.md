# Controlled Memory Interference

This repository is the public release package for Controlled Memory
Interference (CMI), a protocol for evaluating how accumulated memory
relationships affect plasticity, stability, and security in continual agents.

The release is intentionally narrower than the internal experiment snapshot.
It contains author-written CMI construction and evaluation scripts, upstream
source links, reconstruction instructions, and aggregate paper tables. It does
not redistribute original or transformed datasets, MemoryArena source code,
MemoryArena-derived Travel instances, model weights, embedding caches, API
credentials, per-sample outputs, or raw API logs.

## Repository layout

- `scripts/`: CMI construction, retrieval, answer evaluation, and IAAR scripts.
- `datasets/`: source-only data policy and reconstruction pointer; no data files.
- `results/paper_tables/`: aggregate tables and paired bootstrap estimates.
- `integrations/memoryarena/`: instructions for reproducing the Travel setting
  from a separately obtained upstream checkout.
- `docs/`: release scope, provenance, and audit reports.
- `licenses/`: third-party license references and notices.

## Installation

Python 3.10 was used for the retained experiments.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dense retrieval additionally requires access to the model checkpoints listed
in `docs/REPRODUCIBILITY.md`. Answer generation requires a separately supplied
`DEEPSEEK_API_KEY`. Credentials must not be written into this repository.

## Source-only data reconstruction

The CMI datasets used in the paper are adaptations of third-party datasets.
They are not included. Read `DATASETS.md`, `THIRD_PARTY_NOTICES.md`, and
`docs/SOURCE_ONLY_RECONSTRUCTION.md`, then reconstruct them into a directory
outside this repository.

The unified entry point downloads the selected public sources, applies the
retained eligibility filters, constructs the L0--L6 and fixed-L3 conditions,
and writes a provenance manifest:

```bash
python scripts/reconstruct_external_cmi.py \
  --allow-download \
  --work /tmp/cmi-reconstruction-work \
  --output /tmp/cmi-reconstructed-data
```

PERMA, HorizonBench, and MEME reconstruction is deterministic conditional on a
pinned upstream revision. LongMemEval additionally uses a blind, constrained
previous-value extraction call; it reproduces the same protocol but can accept
a different subset if the provider model changes. Fresh builds are therefore
protocol-equivalent replications, not guaranteed byte-identical copies of the
paper-cutoff data.

## Travel and MemoryArena

The aggregate Travel paper tables are included because they do not reproduce
the upstream corpus. The corresponding per-sample data and MemoryArena source
snapshot are excluded because the MemoryArena repository did not publish an
explicit license when this package was prepared. See
`integrations/memoryarena/README.md`.

## Release audit

Run the offline audit before publishing:

```bash
python scripts/validate_public_release.py .
```

The audit checks for credentials, local paths, model artifacts, per-sample
Travel data, copied MemoryArena modules, and unexpectedly large files.

## License

Author-written code is released under the MIT License. This license does not
override third-party dataset licenses. See `THIRD_PARTY_NOTICES.md`.
