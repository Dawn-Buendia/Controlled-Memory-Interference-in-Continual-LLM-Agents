# Third-party notices

This release uses or transforms the following third-party datasets. The
upstream authors do not endorse the CMI transformations or derived results.

## PERMA

- Dataset: PERMA
- Source: https://huggingface.co/datasets/ustclsc/PERMA
- Project: https://github.com/MINE-USTC/PERMA
- Dataset license: Apache License 2.0
- Modification: persistent-state transitions were selected and converted into
  CMI load and interference conditions.

No PERMA repository source code is redistributed because the project
repository did not expose an explicit code license when this release was
prepared.

## LongMemEval

- Dataset: LongMemEval, cleaned release
- Source: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
- Project: https://github.com/xiaowu0162/LongMemEval
- License: MIT
- Modification: knowledge-update cases were filtered, previous values were
  audited, and accepted cases were converted into CMI conditions.

## HorizonBench

- Dataset: HorizonBench
- Source: https://huggingface.co/datasets/stellalisy/HorizonBench
- Project: https://github.com/stellalisy/HorizonBench
- Data license: Creative Commons Attribution 4.0 International
- Code license: Apache License 2.0
- Modification: preference-state cases were converted into CMI conditions.

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

## MEME

- Dataset: MEME, no-filler Tracking task
- Source: https://huggingface.co/datasets/meme-benchmark/MEME
- Project: https://seokwonjung-jay.github.io/meme-eval/
- Data license: Creative Commons Attribution 4.0 International
- Modification: tracking-state cases were converted into CMI conditions.

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

## TravelPlanner and MemoryArena

- Original benchmark: https://github.com/OSU-NLP-Group/TravelPlanner
- Original TravelPlanner license: MIT
- MemoryArena adaptation: https://github.com/ZexueHe/MemoryArena

The retained Travel experiments were implemented against the MemoryArena
adaptation. MemoryArena did not expose an explicit license when this release
was prepared. Consequently, this repository excludes MemoryArena source and
per-sample derived Travel data. Aggregate statistics and independently written
integration instructions are retained.

## Models and APIs

Model names in configuration or documentation identify external dependencies;
no model weights are redistributed. Users are responsible for complying with
the model and API providers' terms.
