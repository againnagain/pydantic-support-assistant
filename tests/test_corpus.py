from zipfile import ZipFile

import pytest

from pydantic_support_assistant.corpus.markdown import parse_page
from pydantic_support_assistant.corpus.sources import get_sources


def test_markdown_preserves_code_hierarchy_and_source_lines():
    # Arrange
    path = "docs/errors/usage_errors.md"
    page = """---
description: ignored
---
## Undefined {#undefined-annotation}
Explanation.
```python {test="skip"}
# Not a heading

print("{{ literal }}")
```
### Example
More text."""
    # Act
    parent, child = parse_page(path, {path: page}, [])

    # Assert
    assert (parent.start, parent.end) == (4, 10)
    assert parent.heading == "Usage Errors > Undefined"
    assert "```python\n# Not a heading\n\n" in parent.text
    assert "test=" not in parent.text
    assert child.heading == "Usage Errors > Undefined > Example"
    assert child.error_code == parent.error_code == "undefined-annotation"


def test_examples_are_read_as_text_and_empty_containers_are_audited():
    # Arrange
    path = "docs/usage/models.md"
    example = "docs/examples/demo.py"
    files = {
        path: "## Parent\n### Demo\nRead this.\n{!.tmp_examples/demo.md!}",
        example: 'raise RuntimeError("must not run")',
    }
    audit = []

    # Act
    (section,) = parse_page(path, files, audit)

    # Assert
    assert section.examples == (example,)
    assert files[example] in section.text
    assert "Read this." in section.text
    assert audit[0]["kind"] == "empty_or_container"
    assert audit[0]["line"] == 1


# Arrange
@pytest.mark.parametrize(
    "broken",
    [
        "{!.tmp_examples/missing.md!}",
        "::: unknown.class",
        "{{ unknown }}",
        "```python\nprint(1)",
        "<!-- unclosed",
    ],
)
def test_missing_inputs_stop_the_build(broken):
    # Act and Assert
    with pytest.raises(ValueError):
        parse_page("test.md", {"test.md": broken}, [])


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
