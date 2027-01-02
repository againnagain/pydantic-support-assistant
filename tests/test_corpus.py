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


def test_code_caption_preserves_python_version_and_title_without_build_flags():
    # Arrange
    path = "docs/concepts/forward_annotations.md"
    page = """## Cyclic imports
    ```python {title="a.py" requires="3.15" test="skip" lint="skip"}
    lazy from .b import B

    # Keep {test="skip"} inside the example
    ```
    ```python {title="Second module"}
    from .a import A
    ```"""

    # Act
    (section,) = parse_page(path, {path: page}, [])

    # Assert
    assert (section.start, section.end) == (1, 9)
    assert section.text == (
        "a.py\nRequires Python 3.15.\n\n"
        "```python\nlazy from .b import B\n\n"
        '# Keep {test="skip"} inside the example\n```\n\n'
        "Second module\n\n```python\nfrom .a import A\n```"
    )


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


def test_devtools_output_does_not_repeat_the_python_example():
    # Arrange
    path = "docs/usage/devtools.md"
    source = "docs/examples/devtools_main.py"
    files = {
        path: (
            "{!.tmp_examples/devtools_main.md!}\n\n"
            "Will output in your terminal:\n\n"
            "{!.tmp_examples/devtools_main.html!}"
        ),
        source: "debug(user)",
    }
    audit = []

    # Act
    (section,) = parse_page(path, files, audit)

    # Assert
    assert section.examples == (source,)
    assert section.text.count("debug(user)") == 1
    assert section.text.endswith("[Generated terminal output omitted.]")
    assert [(event["kind"], event["line"]) for event in audit] == [("omitted_output", 5)]


def test_unknown_generated_output_is_rejected_even_when_a_python_file_exists():
    # Arrange
    path = "docs/usage/models.md"
    files = {path: "{!.tmp_examples/demo.html!}", "docs/examples/demo.py": "print(1)"}

    # Act and Assert
    with pytest.raises(ValueError, match="Unresolved directive"):
        parse_page(path, files, [])


def test_v1_examples_only_include_the_lines_visible_in_the_documentation():
    # Arrange
    path = "docs/usage/models.md"
    source = "docs/examples/demo.py"
    files = {
        path: "{!.tmp_examples/demo.md!}",
        source: (
            "setup()\n# ignore-above\n"
            "if ready:\n    print('# ignore-below')\n"
            "# ignore-below\ncleanup()\n"
        ),
    }

    # Act
    (section,) = parse_page(path, files, [])

    # Assert
    assert section.text == "```python\nif ready:\n    print('# ignore-below')\n```"
    assert section.examples == (source,)


def test_empty_visible_example_stops_the_build():
    # Arrange
    path = "docs/usage/models.md"
    files = {
        path: "{!.tmp_examples/demo.md!}",
        "docs/examples/demo.py": "# ignore-below\ncleanup()",
    }

    # Act and Assert
    with pytest.raises(ValueError, match="demo.py"):
        parse_page(path, files, [])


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
