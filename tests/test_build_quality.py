"""Failure cases for snapshot replacement and verified downloads. No network or cache needed."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pytest

from pydantic_support_assistant.corpus import sources
from pydantic_support_assistant.corpus.storage import publish_snapshot


def make_zip(revision: str, content: str) -> bytes:
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.comment = revision.encode()
        archive.writestr("repository/docs/install.md", content)
    return data.getvalue()


@pytest.fixture
def sample(monkeypatch):
    revision = "a" * 40
    digest = sha256(b"docs/install.md\0" + sha256(b"original").digest()).hexdigest()
    monkeypatch.setitem(sources.SOURCE_HASHES, revision, digest)
    return revision


def test_unverified_download_never_becomes_a_cache_hit(tmp_path, sample, monkeypatch):
    # Arrange
    valid = make_zip(sample, "original")
    responses = iter([BytesIO(valid[:8]), BytesIO(valid)])
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: next(responses))
    cached = tmp_path / f"{sample}.zip"

    # Act
    with pytest.raises(BadZipFile):
        sources.get_sources(tmp_path, sample, offline=False)
    assert not cached.exists()
    files = sources.get_sources(tmp_path, sample, offline=False)

    # Assert
    assert cached.read_bytes() == valid
    assert files == {"docs/install.md": "original"}


def test_wrong_contents_with_correct_revision_require_refresh(tmp_path, sample, monkeypatch):
    # Arrange
    path = tmp_path / f"{sample}.zip"
    path.write_bytes(make_zip(sample, "changed"))
    valid = make_zip(sample, "original")
    responses = iter([BytesIO(valid)])
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: next(responses))

    # Act
    with pytest.raises(ValueError, match="inventory mismatch"):
        sources.get_sources(tmp_path, sample, offline=True)
    refreshed = sources.get_sources(tmp_path, sample, offline=False)

    # Assert
    assert refreshed == {"docs/install.md": "original"}
    assert sources.get_sources(tmp_path, sample, offline=True) == refreshed


def test_invalid_tokenizer_never_overwrites_existing_cache(tmp_path, monkeypatch):
    # Arrange
    path = tmp_path / "bge-tokenizer.json"
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(sources, "urlopen", lambda *a, **kw: BytesIO(b"truncated"))

    # Act
    with pytest.raises(ValueError, match="checksum"):
        sources.get_tokenizer(tmp_path, offline=False)

    # Assert
    assert path.read_bytes() == b"corrupt"


def write_snapshot(folder):
    folder.mkdir()
    contents = folder.name.encode()
    files = ["test.jsonl", "corpus.sqlite"]
    for name in files:
        (folder / name).write_bytes(contents)
    hashes = {name: sha256(contents).hexdigest() for name in files}
    (folder / "manifest.json").write_text(json.dumps({"sha256": hashes}), encoding="utf-8")


# Arrange
@pytest.mark.parametrize("blocked", ["previous", "replacement"])
def test_failed_directory_swap_preserves_all_previous_files(tmp_path, monkeypatch, blocked):
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    for folder in destination, stage:
        write_snapshot(folder)
    previous = {p.name: p.read_bytes() for p in destination.iterdir()}
    method = "rename" if blocked == "previous" else "replace"

    def fail(source, target):
        raise PermissionError("simulated file lock")

    monkeypatch.setattr(Path, method, fail)

    # Act
    with pytest.raises(PermissionError, match="simulated file lock"):
        publish_snapshot(stage, destination)

    # Assert
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == previous
    assert not (tmp_path / ".dataset.previous").exists()


# Arrange
@pytest.mark.parametrize("filename", ["notes.txt", "test.jsonl", "manifest.json"])
def test_rebuild_does_not_remove_unrelated_files(tmp_path, filename):
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    destination.mkdir()
    write_snapshot(stage)
    notes = destination / filename
    notes.write_text("keep", encoding="utf8")

    # Act
    with pytest.raises(FileExistsError, match="Unmanaged"):
        publish_snapshot(stage, destination)

    # Assert
    assert notes.read_text("utf8") == "keep"


def test_rebuild_refuses_to_replace_a_modified_snapshot(tmp_path):
    # Arrange
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    write_snapshot(destination)
    write_snapshot(stage)
    edited = destination / "test.jsonl"
    edited.write_text("local changes", encoding="utf8")

    # Act
    with pytest.raises(FileExistsError, match="modified"):
        publish_snapshot(stage, destination)

    # Assert
    assert edited.read_text("utf8") == "local changes"
    assert not (tmp_path / ".dataset.previous").exists()


def test_cleanup_failure_reports_that_the_new_snapshot_is_active(tmp_path, monkeypatch):
    # Arrange
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    write_snapshot(destination)
    write_snapshot(stage)

    def fail(path):
        raise PermissionError("locked backup")

    # Act
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail)
        with pytest.raises(OSError, match="published"):
            publish_snapshot(stage, destination)

    # Assert
    assert (destination / "test.jsonl").read_text("utf8") == "stage"
    assert (tmp_path / ".dataset.previous" / "test.jsonl").read_text("utf8") == "dataset"


def test_previous_backup_blocks_a_new_build(tmp_path):
    # Arrange
    backup, stage = tmp_path / ".dataset.previous", tmp_path / "stage"
    write_snapshot(backup)
    write_snapshot(stage)

    # Act
    with pytest.raises(FileExistsError, match="previous"):
        publish_snapshot(stage, tmp_path / "dataset")

    # Assert
    assert (backup / "test.jsonl").is_file()
    assert not (tmp_path / "dataset").exists()


def test_incomplete_stage_cannot_displace_a_working_dataset(tmp_path):
    # Arrange
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    write_snapshot(destination)
    write_snapshot(stage)
    (stage / "corpus.sqlite").write_bytes(b"truncated")

    # Act
    with pytest.raises(FileExistsError, match="modified"):
        publish_snapshot(stage, destination)

    # Assert
    assert (destination / "corpus.sqlite").read_bytes() == b"dataset"


def test_successful_rebuild_replaces_the_snapshot_and_removes_the_backup(tmp_path):
    # Arrange
    destination, stage = tmp_path / "dataset", tmp_path / "stage"
    write_snapshot(destination)
    write_snapshot(stage)

    # Act
    publish_snapshot(stage, destination)

    # Assert
    assert (destination / "test.jsonl").read_text("utf8") == "stage"
    assert not (tmp_path / ".dataset.previous").exists()
