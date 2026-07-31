#!/usr/bin/env python3
"""Fail closed when a public release contains restricted or sensitive files."""

from __future__ import annotations

import argparse
import re
import tarfile
from pathlib import Path


SECRET_PATTERNS = {
    "Hugging Face token": re.compile(rb"hf_[A-Za-z0-9]{20,}"),
    "OpenAI-style key": re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
    "literal API assignment": re.compile(
        rb"(?i)(api[_-]?key|password|secret)\s*[=:]\s*['\"][^<\n'\"]{12,}['\"]"
    ),
}

FORBIDDEN_SUFFIXES = {
    ".pyc",
    ".pkl",
    ".pt",
    ".bin",
    ".safetensors",
}

FORBIDDEN_PARTS = {
    "__pycache__",
    ".env",
}

FORBIDDEN_TEXT = (
    b"/home/" + b"zi/",
    b"/Users/" + b"dingao/",
)

FORBIDDEN_TRAVEL_DATA = (
    "travel_plasticity_stability_growth.jsonl",
    "core_tradeoff_composition_mechanism.jsonl",
    "core_tradeoff_mirrored_stability.jsonl",
    "travel_l3_poisoning_probe.jsonl",
)


def inspect_payload(relative: Path, payload: bytes, failures: list[str]) -> None:
    for label, pattern in SECRET_PATTERNS.items():
        if pattern.search(payload):
            failures.append(f"{label}: {relative}")
    for marker in FORBIDDEN_TEXT:
        if marker in payload:
            failures.append(f"local path literal: {relative}")


def inspect_archive(path: Path, relative: Path, failures: list[str]) -> None:
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            member_path = Path(member.name)
            if member_path.name.startswith("._"):
                failures.append(f"AppleDouble metadata in archive: {relative}:{member.name}")
            if member_path.is_absolute() or ".." in member_path.parts:
                failures.append(f"unsafe archive path: {relative}:{member.name}")
            if member_path.name in FORBIDDEN_TRAVEL_DATA:
                failures.append(f"MemoryArena-derived data in archive: {relative}:{member.name}")
            if not member.isfile() or member.size > 5 * 1024 * 1024:
                continue
            stream = archive.extractfile(member)
            if stream is not None:
                inspect_payload(Path(f"{relative}:{member.name}"), stream.read(), failures)


def audit(root: Path) -> list[str]:
    failures: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.name.startswith("._"):
            failures.append(f"AppleDouble metadata: {relative}")
        if path.suffix.casefold() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden artifact: {relative}")
        if any(part in FORBIDDEN_PARTS for part in relative.parts):
            failures.append(f"forbidden path: {relative}")
        if path.name in FORBIDDEN_TRAVEL_DATA:
            failures.append(f"MemoryArena-derived per-sample data: {relative}")
        if "per_sample" in path.name.casefold():
            failures.append(f"per-sample output requires manual license audit: {relative}")
        if relative.parts and relative.parts[0] == "datasets" and path.name != "README.md":
            failures.append(f"source-only release contains a dataset artifact: {relative}")
        if path.stat().st_size > 50 * 1024 * 1024:
            failures.append(f"file exceeds 50 MiB: {relative}")
        if path.name.endswith(".tar.gz"):
            failures.append(f"source-only release contains an archive: {relative}")
            inspect_archive(path, relative, failures)
            continue
        if path.stat().st_size > 5 * 1024 * 1024:
            continue
        inspect_payload(relative, path.read_bytes(), failures)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    failures = audit(root)
    if failures:
        print("PUBLIC RELEASE AUDIT: FAIL")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print(f"PUBLIC RELEASE AUDIT: PASS ({root})")


if __name__ == "__main__":
    main()
