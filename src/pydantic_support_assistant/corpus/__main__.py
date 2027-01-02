"""Run with `python -m pydantic_support_assistant.corpus [--offline]`."""

import argparse
import json
import zlib
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from . import sources
from .evaluation import resolve_questions
from .markdown import parse_page
from .passages import MAX_TOKENS, error_index, make_passages, make_sections
from .storage import publish_snapshot, save_jsonl, save_sqlite, snapshot_hashes
from .supplement import supplement


def extract_sections(cache: Path, revision: str, major: str, *, offline: bool):
    try:
        files = sources.get_sources(cache, revision, offline)
    except (BadZipFile, zlib.error) as exc:
        hint = " Retry without --offline to refresh the cache." if offline else ""
        raise ValueError(f"Invalid archive for {major} ({revision}.zip): {exc}.{hint}") from exc
    pages = sources.markdown_paths(files)
    if not pages:
        raise ValueError(f"No Markdown pages found for {major}")
    audit = []
    parts = [s for page in pages for s in parse_page(page, files, audit)]
    if missing := set(pages) - {s.path for s in parts}:
        raise ValueError(f"No sections from {sorted(missing)}")
    supplement(major, files, parts, audit)
    return files, pages, parts, audit


def build(cache: Path, destination: Path, offline: bool):
    """Build a verified snapshot using the evaluation labels in the repository root."""
    tokenizer = sources.get_tokenizer(cache, offline)
    sections, report, licenses, stats = [], [], {}, {}
    for release, revision in sources.REVISIONS.items():
        version = "v" + release[0]
        files, pages, parts, log = extract_sections(cache, revision, version, offline=offline)
        sections.extend(make_sections(version, release, revision, files, parts))
        report.extend({"version": version, **event} for event in log)
        licenses[f"LICENSE-pydantic-{release}.txt"] = files["LICENSE"]
        if version == "v2":
            licenses["LICENSE-pydantic-core.txt"] = files["pydantic-core/LICENSE"]
        stats[version] = {
            "release": release,
            "commit_sha": revision,
            "source_inventory_sha256": sources.SOURCE_HASHES[revision],
            "pages": len(pages),
            "sections": len(parts),
            "included_examples": sum(len(s.examples) for s in parts),
        }
    passages = list(make_passages(sections, tokenizer))
    errors = error_index(sections)
    if len({p["text"] for p in passages}) != len(passages):
        raise ValueError("Duplicate passage within an API version")
    for version, metrics in stats.items():
        sized = [p for p in passages if p["version"] == version]
        counts = sorted(p["tokens"] for p in sized)
        metrics.update(
            passages=len(sized),
            error_codes=sum(e["version"] == version for e in errors),
            median_tokens=median(counts),
            p95_tokens=counts[ceil(len(counts) * 0.95) - 1],
            max_tokens=max(counts),
            partial_code=sum(p["partial_code"] for p in sized),
        )
    manifest = {
        "releases": stats,
        "tokenizer": "BAAI/bge-small-en-v1.5",
        "tokenizer_revision": sources.TOKENIZER_REV,
        "tokenizer_sha256": sources.TOKENIZER_HASH,
        "token_limit": MAX_TOKENS,
        "audit": dict(Counter(r["kind"] for r in report)),
    }
    tables = {"sections": sections, "passages": passages, "errors": errors, "audit": report}
    questions = resolve_questions(Path("eval/questions.jsonl"), sections, passages)
    manifest["evaluation"] = {}
    for split in ("dev", "test"):
        tables[split] = [q for q in questions if q["split"] == split]
        manifest["evaluation"][split] = dict(Counter(q["actions"][0] for q in tables[split]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for name, rows in tables.items():
            save_jsonl(stage / f"{name}.jsonl", rows)
        save_sqlite(stage / "corpus.sqlite", sections, passages)
        for name, text in licenses.items():
            (stage / name).write_text(text, encoding="utf-8", newline="\n")
        manifest["sha256"] = snapshot_hashes(stage)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        publish_snapshot(stage, destination)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Use only the local source cache"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="Parent of raw/ and dataset/"
    )
    args = parser.parse_args(argv)
    if not Path("eval/questions.jsonl").is_file():
        parser.error("Missing eval/questions.jsonl. Run from the repository root.")
    try:
        manifest = build(args.data_dir / "raw", args.data_dir / "dataset", args.offline)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(manifest["releases"], indent=2))


if __name__ == "__main__":
    main()
