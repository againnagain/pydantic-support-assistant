"""Offline integration check for a workstation with the pinned archives cached."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median

import pytest

from pydantic_support_assistant.corpus.__main__ import build
from pydantic_support_assistant.corpus.markdown import visible_example
from pydantic_support_assistant.corpus.sources import REVISIONS, get_sources
from pydantic_support_assistant.tool_args import LookupErrorArgs

CACHE = Path("data/raw")
CACHED_FILES = [
    CACHE / "bge-tokenizer.json",
    *(CACHE / f"{sha}.zip" for sha in REVISIONS.values()),
]


def read_rows(folder, name):
    return [json.loads(line) for line in (folder / name).read_text("utf-8").splitlines()]


@pytest.mark.skipif(
    not all(path.is_file() for path in CACHED_FILES),
    reason="Run the corpus builder to cache the sources",
)
def test_cached_build_is_reproducible_and_citations_resolve(tmp_path):
    # Arrange
    output = tmp_path / "dataset"
    first = build(CACHE, output, offline=True)

    # Act
    second = build(CACHE, output, offline=True)

    # Assert
    assert first == second
    assert json.loads((output / "manifest.json").read_text("utf8")) == second
    assert set(first["sha256"]) == {p.name for p in output.iterdir()} - {"manifest.json"}
    for name, digest in first["sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    sections = {s["section_id"]: s for s in read_rows(output, "sections.jsonl")}
    passages = read_rows(output, "passages.jsonl")
    assert len(sections) == 1044
    assert len(passages) == 1285
    assert {p["section_id"] for p in passages} == set(sections)
    assert len({p["passage_id"] for p in passages}) == len(passages)
    assert all(0 < p["tokens"] <= 512 for p in passages)
    with closing(sqlite3.connect(output / "corpus.sqlite")) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT COUNT(*) FROM sections").fetchone() == (len(sections),)
        assert db.execute("SELECT COUNT(*) FROM passages").fetchone() == (len(passages),)
    for version, release in first["releases"].items():
        lengths = [p["tokens"] for p in passages if p["version"] == version]
        assert len(lengths) == release["passages"]
        assert median(lengths) == release["median_tokens"]
        sha = release["commit_sha"]
        sources = get_sources(CACHE, sha, offline=True)
        license_file = output / f"LICENSE-pydantic-{release['release']}.txt"
        assert license_file.read_bytes() == sources["LICENSE"].encode()
        if version == "v2":
            core = output / "LICENSE-pydantic-core.txt"
            assert core.read_bytes() == sources["pydantic-core/LICENSE"].encode()
        for s in sections.values():
            if s["commit_sha"] != sha:
                continue
            assert f"/{sha}/{s['path']}" in s["source_url"]
            for url in s["example_urls"]:
                example = url.split(f"/{sha}/")[1]
                assert visible_example(sources[example]) in s["text"]
    errors = read_rows(output, "errors.jsonl")
    assert len({(e["version"], e["code"]) for e in errors}) == len(errors) == 296
    for entry in errors:
        args = LookupErrorArgs(code=entry["code"], version=entry["version"])
        for key in entry["section_ids"]:
            assert sections[key]["error_code"] == args.code
            assert sections[key]["version"] == args.version
    dev, test = (read_rows(output, name) for name in ("dev.jsonl", "test.jsonl"))
    assert (len(dev), len(test)) == (8, 32)
    dev_ids = {key for q in dev for key in q["section_ids"]}
    test_ids = {key for q in test for key in q["section_ids"]}
    assert dev_ids.isdisjoint(test_ids)
    assert dev_ids | test_ids <= set(sections)
    parents = {p["passage_id"]: p["section_id"] for p in passages}
    assert all("query" not in p and "criterion" not in p for p in passages)
    assert sum(q["version"] is None for q in dev + test) == 17
    for question in dev + test:
        if "search_docs" in question["actions"]:
            assert question["passage_ids"]
            assert all(
                parents[pid] in question["section_ids"] for pid in question["passage_ids"]
            )
