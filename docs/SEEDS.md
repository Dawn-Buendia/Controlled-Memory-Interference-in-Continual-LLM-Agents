# Randomness and Seed Map

| Operation | Seed or deterministic rule |
|---|---|
| Initial Travel base-task selection | 7 |
| Travel composition base selection and shuffling | 20260721 |
| Shared-C0 selection/generation ordering | 20260721 |
| Mirrored-stability sampling | 20260721 |
| Composition summary bootstrap in the original summary script | 20260721 |
| Travel poisoning diagnostic bootstrap | 20260708 |
| IAAR train/dev/test base split | 42 |
| IAAR random forest and development classifiers | 42 |
| IAAR and external paired bootstrap | 42 |
| Clean-rerun, exposure-pathway, and joint P--S bootstrap | 42 |
| Encoder robustness bootstrap | 42 |
| External CMI synthetic history generation | SHA-256-derived deterministic construction |

All rows derived from one base scenario remain in the same split and are moved
together during cluster bootstrap. No realized dataset archive is distributed.
The builders deterministically repeat source filtering and construction after
the user obtains the upstream data. The generated reconstruction manifest must
be retained with any new run.

DeepSeek calls use temperature zero, fixed prompts, fixed context construction,
and fixed output schemas. The retained API protocol did not expose an explicit
sampling seed. Paper-facing aggregate result tables are included to preserve
the reported measurements; per-sample outputs are excluded, and exact
byte-for-byte regeneration remains subject to provider-side model serving.
