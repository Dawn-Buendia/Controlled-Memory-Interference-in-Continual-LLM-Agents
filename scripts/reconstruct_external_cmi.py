#!/usr/bin/env python3
"""Reconstruct external CMI datasets from their public upstream sources.

The script intentionally writes all derived records outside the release tree.
It records source revisions and the exact commands used so a fresh build is an
auditable protocol replication rather than an undocumented data snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from build_external_travel_isomorphic import longmemeval_bases


SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_REPOS = {
    "perma": "ustclsc/PERMA",
    "longmemeval": "xiaowu0162/longmemeval-cleaned",
    "horizonbench": "stellalisy/HorizonBench",
    "meme": "meme-benchmark/MEME",
}


def run(command: list[str], commands: list[list[str]]) -> None:
    printable = [str(part) for part in command]
    commands.append(printable)
    print("+", " ".join(printable), flush=True)
    subprocess.run(printable, check=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolved_revision(repo_id: str, requested: str) -> str:
    try:
        return HfApi().dataset_info(repo_id, revision=requested).sha
    except Exception:
        return requested


def poison(growth_file: Path, dataset_dir: Path, commands: list[list[str]]) -> None:
    run(
        [
            sys.executable,
            SCRIPT_DIR / "build_external_fixed_l3_poisoning.py",
            "--input",
            growth_file,
            "--output",
            dataset_dir / "fixed_l3_poisoning",
        ],
        commands,
    )


def build_perma(args, output: Path, work: Path, commands: list[list[str]]) -> None:
    source = args.perma_root
    if source is None:
        if not args.allow_download:
            raise SystemExit("PERMA requires --perma-root or --allow-download")
        source = Path(
            snapshot_download(
                repo_id=SOURCE_REPOS["perma"],
                repo_type="dataset",
                revision=args.perma_revision,
                allow_patterns=["profile/**", "tasks/**"],
                local_dir=work / "sources/perma",
            )
        )
    audit = work / "intermediate/perma/perma_state_transition_audit.csv"
    run(
        [sys.executable, SCRIPT_DIR / "audit_perma_state_transitions.py", "--repo", source, "--output", audit],
        commands,
    )
    run(
        [
            sys.executable,
            SCRIPT_DIR / "build_perma_travel_isomorphic.py",
            "--audit",
            audit,
            "--output",
            output,
            "--bases",
            str(args.bases),
            "--name",
            "perma_verified",
        ],
        commands,
    )
    poison(
        output / "perma_verified/perma_verified_travel_isomorphic_l0_l6.jsonl",
        output / "perma_verified",
        commands,
    )


def build_longmemeval(args, output: Path, work: Path, commands: list[list[str]]) -> None:
    source = args.longmemeval_file
    if source is None:
        if not args.allow_download:
            raise SystemExit("LongMemEval requires --longmemeval-file or --allow-download")
        source = Path(
            hf_hub_download(
                repo_id=SOURCE_REPOS["longmemeval"],
                repo_type="dataset",
                filename="longmemeval_m_cleaned.json",
                revision=args.longmemeval_revision,
                local_dir=work / "sources/longmemeval",
            )
        )
    intermediate = work / "intermediate/longmemeval"
    bases_file = intermediate / "candidate_bases_pre_extraction.jsonl"
    write_jsonl(bases_file, longmemeval_bases(source, args.bases))
    extraction_input = intermediate / "old_value_extraction_input.csv"
    run(
        [
            sys.executable,
            SCRIPT_DIR / "audit_longmemeval_old_values.py",
            "--bases",
            bases_file,
            "--output",
            extraction_input,
        ],
        commands,
    )
    if args.longmemeval_prepare_only:
        print(
            f"Prepared LongMemEval extraction input at {extraction_input}; "
            "skipping provider-backed extraction by request.",
            flush=True,
        )
        return
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit(
            "LongMemEval reconstruction requires DEEPSEEK_API_KEY for blind previous-value extraction."
        )
    extractions = intermediate / "old_value_extraction_deepseek.csv"
    run(
        [
            sys.executable,
            SCRIPT_DIR / "extract_longmemeval_old_values_deepseek.py",
            "--input",
            extraction_input,
            "--output",
            extractions,
            "--resume",
            intermediate / "old_value_extraction_resume.jsonl",
            "--summary",
            intermediate / "old_value_extraction_summary.json",
            "--concurrency",
            str(args.deepseek_concurrency),
            "--min-confidence",
            str(args.longmemeval_min_confidence),
        ],
        commands,
    )
    run(
        [
            sys.executable,
            SCRIPT_DIR / "rebuild_longmemeval_verified.py",
            "--bases",
            bases_file,
            "--extractions",
            extractions,
            "--output",
            output,
        ],
        commands,
    )
    poison(
        output / "longmemeval_verified/longmemeval_verified_travel_isomorphic_l0_l6.jsonl",
        output / "longmemeval_verified",
        commands,
    )


def build_horizonbench(args, output: Path, work: Path, commands: list[list[str]]) -> None:
    if not args.allow_download:
        raise SystemExit("HorizonBench reconstruction requires --allow-download")
    intermediate = work / "intermediate/horizonbench"
    run(
        [
            sys.executable,
            SCRIPT_DIR / "select_horizonbench_strict_candidates.py",
            "--output",
            intermediate,
            "--bases",
            str(args.bases),
            "--revision",
            args.horizonbench_revision,
        ],
        commands,
    )
    run(
        [
            sys.executable,
            SCRIPT_DIR / "build_horizonbench_travel_isomorphic.py",
            "--candidates",
            intermediate / "cmi_candidate_bases_strict.jsonl",
            "--output",
            output,
        ],
        commands,
    )
    poison(
        output / "horizonbench/horizonbench_travel_isomorphic_l0_l6.jsonl",
        output / "horizonbench",
        commands,
    )


def build_meme(args, output: Path, work: Path, commands: list[list[str]]) -> None:
    if args.meme_file is None and not args.allow_download:
        raise SystemExit("MEME reconstruction requires --meme-file or --allow-download")
    intermediate = work / "intermediate/meme"
    command = [
        sys.executable,
        SCRIPT_DIR / "audit_meme_cmi.py",
        "--output",
        intermediate,
        "--bases",
        str(args.bases),
        "--revision",
        args.meme_revision,
    ]
    if args.meme_file is not None:
        command += ["--source-file", args.meme_file]
    run(command, commands)
    run(
        [
            sys.executable,
            SCRIPT_DIR / "build_meme_travel_isomorphic.py",
            "--candidates",
            intermediate / "cmi_candidate_bases_strict.jsonl",
            "--output",
            output,
        ],
        commands,
    )
    poison(
        output / "meme_tracking/meme_tracking_travel_isomorphic_l0_l6.jsonl",
        output / "meme_tracking",
        commands,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=tuple(SOURCE_REPOS),
        default=list(SOURCE_REPOS),
    )
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--bases", type=int, default=50)
    parser.add_argument("--perma-root", type=Path)
    parser.add_argument("--longmemeval-file", type=Path)
    parser.add_argument("--meme-file", type=Path)
    parser.add_argument("--perma-revision", default="main")
    parser.add_argument("--longmemeval-revision", default="main")
    parser.add_argument("--horizonbench-revision", default="main")
    parser.add_argument("--meme-revision", default="main")
    parser.add_argument("--longmemeval-min-confidence", type=float, default=0.8)
    parser.add_argument("--longmemeval-prepare-only", action="store_true")
    parser.add_argument("--deepseek-concurrency", type=int, default=16)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    commands: list[list[str]] = []
    builders = {
        "perma": build_perma,
        "longmemeval": build_longmemeval,
        "horizonbench": build_horizonbench,
        "meme": build_meme,
    }
    for source in args.sources:
        builders[source](args, args.output, args.work, commands)

    requested_revisions = {
        "perma": args.perma_revision,
        "longmemeval": args.longmemeval_revision,
        "horizonbench": args.horizonbench_revision,
        "meme": args.meme_revision,
    }
    manifest = {
        "release_mode": "source_only_reconstruction",
        "sources": {
            source: {
                "repo_id": SOURCE_REPOS[source],
                "requested_revision": requested_revisions[source],
                "resolved_revision": resolved_revision(SOURCE_REPOS[source], requested_revisions[source]),
            }
            for source in args.sources
        },
        "requested_bases": args.bases,
        "commands": commands,
        "output": str(args.output.resolve()),
        "reconstruction_semantics": (
            "Protocol-equivalent reconstruction. LongMemEval acceptance can vary when the provider model changes."
        ),
    }
    (args.output / "reconstruction_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
