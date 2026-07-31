# Public release audit

Audit date: 2026-08-01

## Status

The source-only package passes the offline public-release audit. It is ready
for repository review, but author metadata and the final repository URL still
need to be supplied before publication.

## Included

- author-maintained Python scripts for source acquisition, CMI construction, retrieval,
  evaluation, bootstrap analysis, IAAR, and encoder robustness;
- 21 aggregate paper tables copied without modification from the audited
  paper-cutoff result package;
- one unified reconstruction entry point for PERMA-CMI, LongMemEval-CMI,
  HorizonBench-CMI, and MEME-Tracking-CMI;
- full upstream license texts and source/modification notices;
- reproducibility hyperparameters and seed records.

## Paper-cutoff dataset audit

| Dataset | Base cases | L0-L6 rows | Fixed-L3 poisoning rows | Protocol audit |
|---|---:|---:|---:|---|
| PERMA-CMI | 50 | 1,400 | 1,000 | Pass |
| LongMemEval-CMI | 46 | 1,288 | 920 | Pass |
| HorizonBench-CMI | 50 | 1,400 | 1,000 | Pass |
| MEME-Tracking-CMI | 50 | 1,400 | 1,000 | Pass |

These counts describe the private audited paper-cutoff artifacts and are not
files in the source-only release. Fresh reconstruction writes equivalent audit
reports and may produce a different LongMemEval accepted count if the provider
model changes.

## Executability checks

- the external retrieval and IAAR command-line entry points load and expose
  their arguments;
- all reconstruction and evaluation Python files pass AST syntax parsing;
- the unified reconstruction entry point exposes source revision, output,
  workspace, and source-selection arguments;
- live one-base source smoke tests passed for PERMA (`440e64e4...`),
  HorizonBench (`50941f00...`), and MEME (`03932fd3...`): each produced 28
  L0--L6 rows and 20 fixed-L3 rows with zero structural or pairing failures;
- the LongMemEval candidate, blind extraction, evidence audit, and rebuild path
  is retained from the audited 50-candidate/46-accepted paper-cutoff run; a
  fresh full download and provider call is not bundled with the release audit;
- aggregate CSV files match the audited source package byte-for-byte;
- `SHA256SUMS` verifies every release file.

## Excluded

- MemoryArena `agent/`, `memory/`, and configuration source trees;
- MemoryArena-derived Travel per-sample JSONL files;
- original and transformed external dataset records;
- normalized candidate-base files and per-sample evaluation outputs;
- raw generator and judge API logs;
- credentials and local machine paths;
- embedding caches, model weights, and unsafe pickle artifacts;
- post-paper resolver, versioned-memory, and representation-resolution work.

## Remaining manual gates

1. Replace `AgentMemory Authors` in the root license if a formal copyright
   holder is required.
2. Add paper title, author list, and preferred citation metadata.
3. Pin the upstream dataset revisions used for the first tagged reconstruction
   report.
4. Keep Travel-CMI excluded unless MemoryArena publishes a compatible license
   or provides written redistribution permission.
5. Run one clean-environment reproduction on the target server before tagging
   the first public release.
