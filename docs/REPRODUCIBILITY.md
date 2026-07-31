# Reproducibility scope

## Retained protocol

The public package covers:

1. external CMI transformations for PERMA, LongMemEval, HorizonBench, and MEME;
2. L0-L6 plasticity and stability evaluation;
3. fixed-L3 poisoning construction and retrieval evaluation;
4. BM25, dense retrieval, fixed score fusion, RRF, and IAAR experiments;
5. base-ID clustered bootstrap summaries;
6. answer-level generation scripts that require a user-supplied API key.

The Travel results are supplied only as aggregate tables pending clarification
of the MemoryArena license.

The four external transformed datasets are not supplied. They are reconstructed
from their official upstream sources with `scripts/reconstruct_external_cmi.py`.

## Retained environment

- Python 3.10.19
- Ubuntu 22.04
- 8 NVIDIA RTX 4090 GPUs in the original server
- primary dense encoder: `Qwen/Qwen3-Embedding-8B`, native 4096 dimensions
- robustness encoders: `intfloat/e5-mistral-7b-instruct`,
  `nvidia/NV-Embed-v2`, and `Linq-AI-Research/Linq-Embed-Mistral`
- generator: `deepseek-v4-pro`

BM25 used `k1=1.5`, `b=0.75`, a lowercase alphanumeric tokenizer, and no
stopword removal. Retrieval used top-k 3. Statistical comparisons use paired
bootstrap resampling clustered by base ID.

## Reproduction boundary

Provider-side API revisions, upstream dataset revisions, and model checkpoint
revisions are not controlled by this repository. The aggregate tables therefore
remain the archival record of the paper-cutoff runs. Fresh data construction
and generation should be treated as a protocol-equivalent replication, not as
a byte-identical replay. Pin all four Hugging Face revisions and retain the
generated `reconstruction_manifest.json` when preparing a reproducibility
report.

The original IAAR pickle is not committed because pickle loading executes
Python object deserialization. The external IAAR runner therefore requires an
explicit `--frozen-model` path. Public releases may publish the audited model as
a separate checksummed asset, or reconstruct it with the retained split,
feature schema, labels, and fixed Random Forest configuration.
