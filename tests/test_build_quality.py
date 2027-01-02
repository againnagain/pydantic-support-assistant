"""Failure cases for verified downloads. No network or cache needed."""

from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pytest

from pydantic_support_assistant.corpus import sources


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
