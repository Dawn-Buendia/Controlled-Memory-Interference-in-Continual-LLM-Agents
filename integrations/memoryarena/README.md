# MemoryArena integration boundary

MemoryArena source code and MemoryArena-derived Travel instances are not
redistributed in this public package because the upstream repository did not
publish an explicit license when the package was prepared.

To inspect or reproduce the integration privately:

1. obtain MemoryArena directly from its authors or official repository;
2. verify the current upstream license before use or redistribution;
3. set `MEMORY_ARENA_ROOT` to that checkout;
4. run only the author-written CMI integration scripts against the local copy;
5. do not commit generated Travel JSONL files unless redistribution permission
   has been confirmed.

The paper-cutoff checkout used commit
`6cd9de14b71915e39ac742a20dc33785e14b6aab` plus uncommitted experiment
changes. This identifier is provided for provenance only and does not grant a
license.
