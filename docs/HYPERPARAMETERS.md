# Hyperparameters and Development Selection

## Retrieval

| Component | Final setting |
|---|---|
| BM25 | `k1=1.5`, `b=0.75`; lowercase/casefold alphanumeric tokenizer `[a-z0-9]+`; no stopword removal |
| Dense primary encoder | Qwen3-Embedding-8B, native 4096 dimensions |
| Qwen pooling | attention-mask mean pooling over last hidden states |
| Dense normalization | L2 after pooling |
| Similarity | normalized dot product, equivalent to cosine |
| Qwen maximum sequence length | 2048 tokens in the external runner |
| Retrieval budget | Top-3 |
| Reranker | none |
| Fixed fusion | `alpha=0.25`, where 1 is BM25 and 0 is Dense |
| Fusion normalization | independent per-query min-max over each complete candidate collection |
| Zero min-max denominator | all normalized scores for that retriever become 0 when `max-min <= 1e-12` |
| RRF | one-based ranks with `kappa=60` |
| Long Context | all memories in insertion order |

The IAAR lexical scorer retains `k1=1.5` and `b=0.75` but uses positive IDF
`log(1 + (N-df+0.5)/(df+0.5))`. This is documented separately from the
`rank_bm25.BM25Okapi` baseline because their negative-IDF behavior is not
byte-identical.

## IAAR

| Component | Final setting |
|---|---|
| Candidate alpha values | `{0, 0.25, 0.5, 0.75, 1}` |
| Final normalization | min-max |
| Model | `RandomForestClassifier` |
| Trees | 300 |
| Minimum leaf size | 2 |
| Class weights | balanced |
| Random state | 42 |
| Parallel fitting | `n_jobs=-1` |
| Observable inputs | frozen 18-feature deployable schema |
| Utility | behavior success + `0.2 * target MRR + 0.1 * security` |
| Utility tie tolerance | 0.01 |
| Tie break | prefer lower alpha |
| Split | 60/20/20 grouped by base ID |

The initial development comparison evaluated two score normalizations
(`min-max`, `z-score`) and three classifier families:

- class-balanced logistic regression, `max_iter=3000`;
- class-balanced random forest, 300 trees and minimum leaf size 2;
- one-hidden-layer MLP, 32 hidden units, `max_iter=500`, early stopping.

Classifier selection used development macro-F1. Fixed fusion weights and
normalization candidates were evaluated on development data; test data were not
used for tuning. Backend-specific Qwen/E5/NV/Linq reruns reused the frozen
random-forest configuration and performed no additional hyperparameter search.

## Encoder Robustness

E5-Mistral and Linq-Embed-Mistral use last-token pooling and their official
query instruction. NV-Embed-v2 uses its native encoder protocol. Each produces
native 4096-dimensional vectors, followed by L2 normalization and cosine
Top-3 retrieval. Alternative encoders use maximum length 512 and batch size 16.
The primary external Qwen runner uses batch size 64 with out-of-memory backoff.

## Generation

| Protocol | Model | Temperature | Reasoning | Max output tokens |
|---|---|---:|---|---:|
| Travel composition and mirrored stability | `deepseek-v4-pro` | 0 | disabled | 512 |
| Five-source CMI answer augmentation | `deepseek-v4-pro` | 0 | disabled | 128 |
| Frozen Travel P0--P3 | `deepseek-v4-flash` | 0 | API default; no explicit thinking override | 512 |

All compared methods within one protocol use the same prompt, output schema,
context budget, and evaluator. Generator method names, retrieval scores, event
labels, memory-role labels, target IDs, and forbidden IDs are not exposed.

## Statistical Parameters

- Travel composition bootstrap: 1,000 base-ID cluster resamples.
- Travel clean-rerun and joint P--S analysis: 2,000 base-ID cluster resamples.
- External L0--L6 and answer augmentation: 5,000 base-ID cluster resamples.
- Encoder robustness: 1,000 base-ID cluster resamples.
- Confidence intervals: paired percentile 95% intervals.

