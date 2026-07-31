# Dataset provenance and source-only release policy

No original or transformed dataset records are distributed in this repository.
The retained scripts read the public sources below and create adaptations that
preserve source identifiers where available while adding controlled memory
load, role, and interference annotations.

| Release name | Upstream source | Upstream data license | Release status |
|---|---|---|---|
| PERMA-CMI | `ustclsc/PERMA` | Apache-2.0 | Upstream link + builder only |
| LongMemEval-CMI | `xiaowu0162/longmemeval-cleaned` | MIT | Upstream link + builder only |
| HorizonBench-CMI | `stellalisy/HorizonBench` | CC BY 4.0 | Upstream link + builder only |
| MEME-Tracking-CMI | `meme-benchmark/MEME`, no-filler Tracking task | CC BY 4.0 | Upstream link + builder only |
| Travel-CMI | TravelPlanner through the MemoryArena adaptation | MemoryArena license not specified | Integration instructions + aggregate statistics only |

## Modifications

CMI transformations may add:

- paired persistent old and updated values;
- L0-L6 same-slot historical growth;
- clean, valid-update, stable-retention, and noisy-update conditions;
- fixed-L3 poisoning conditions;
- gold and competing memory-role annotations;
- deterministic sample IDs and protocol audit metadata.

These modifications must not be interpreted as annotations supplied or
endorsed by the upstream dataset authors.

## Reconstruction guarantee

- PERMA, HorizonBench, and MEME use deterministic filters and construction once
  the exact upstream revision is fixed.
- LongMemEval uses the same deterministic candidate filter followed by a blind
  model-assisted previous-value extraction with a confidence and evidence
  audit. Provider revisions can change the accepted subset.
- The generated files are protocol-equivalent datasets suitable for repeating
  the reported evaluation. They are not guaranteed to match the private
  paper-cutoff artifacts byte for byte.
- `reconstruction_manifest.json` records requested and resolved source
  revisions, commands, and output location for every fresh build.

See `docs/SOURCE_ONLY_RECONSTRUCTION.md` for executable commands.

## Attribution requirements

- PERMA-CMI must retain the Apache-2.0 attribution and modification notice.
- LongMemEval-CMI must retain the upstream MIT notice.
- HorizonBench-CMI and MEME-Tracking-CMI must credit the original creators,
  link CC BY 4.0, link the source dataset, and indicate that changes were made.
- This repository's MIT license applies only to author-written software.

See `THIRD_PARTY_NOTICES.md` for canonical source links.
