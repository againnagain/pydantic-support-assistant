from zipfile import ZipFile

import pytest

from pydantic_support_assistant.corpus.sources import get_sources


def test_archive_revision_is_verified(tmp_path):
    # Arrange
    with ZipFile(tmp_path / "revision.zip", "w") as archive:
        archive.comment = b"some-other-revision"

    # Act and Assert
    with pytest.raises(ValueError, match="revision mismatch"):
        get_sources(tmp_path, "revision", offline=True)


def test_offline_mode_does_not_try_to_download(tmp_path):
    # Act and Assert
    with pytest.raises(FileNotFoundError, match="Missing cached source"):
        get_sources(tmp_path, "absent", offline=True)
