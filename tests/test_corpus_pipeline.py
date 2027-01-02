"""Exercise both source-to-section paths with small offline archives in CI."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from pydantic_support_assistant.corpus.markdown import parse_page
from pydantic_support_assistant.corpus.sources import (
    REVISIONS,
    SOURCE_HASHES,
    get_sources,
    markdown_paths,
)
from pydantic_support_assistant.corpus.supplement import supplement


def test_markdown_paths_selects_relevant_pages_in_stable_order():
    # Arrange
    files = {
        "docs/usage/models.md": "Models",
        "docs/migration.md": "Migration",
        "docs/blog/example.md": "Blog",
        "docs/errors/validation_errors.md": "Errors",
        "docs/concepts/fields.md": "Fields",
        "docs/examples/demo.py": "pass",
        "tests/notes.md": "Notes",
    }

    # Act
    paths = markdown_paths(files)

    # Assert
    assert paths == [
        "docs/concepts/fields.md",
        "docs/errors/validation_errors.md",
        "docs/migration.md",
        "docs/usage/models.md",
    ]


def extract_sections(cache, revision, major):
    files = get_sources(cache, revision, offline=True)
    pages = markdown_paths(files)
    audit = []
    sections = [s for page in pages for s in parse_page(page, files, audit)]
    supplement(major, files, sections, audit)
    return files, pages, sections


def cache_archive(tmp_path, monkeypatch, files):
    revision = "a" * 40
    digest = sha256()
    with ZipFile(tmp_path / f"{revision}.zip", "w") as archive:
        archive.comment = revision.encode()
        for name, text in files.items():
            archive.writestr(f"repo/{name}", text)
    for name, text in sorted(files.items()):
        digest.update(name.encode() + b"\0" + sha256(text.encode()).digest())
    monkeypatch.setitem(SOURCE_HASHES, revision, digest.hexdigest())
    return revision


def test_v1_build_includes_visible_examples_and_exception_definitions(tmp_path, monkeypatch):
    # Arrange
    files = {
        "docs/usage/models.md": "## Fields\n{!.tmp_examples/model.md!}",
        "docs/examples/model.py": "print(user)\n# ignore-below\ncleanup()",
        "docs/build/schema_mapping.py": "table: list = []",
        "pydantic/errors.py": (
            'class IntegerError(PydanticTypeError):\n    msg_template = "Invalid integer."'
        ),
        "pydantic/error_wrappers.py": "def _get_exc_type(cls): pass",
        "pydantic/main.py": "def parse_raw(): pass",
        "pydantic/validators.py": (
            "def text(v): return v.decode()\ndef raw(v): return v.encode()"
        ),
        "pydantic/networks.py": "host = host.encode('idna')",
    }
    revision = cache_archive(tmp_path, monkeypatch, files)

    # Act
    _, _, sections = extract_sections(tmp_path, revision, "v1")

    # Assert
    by_heading = {s.heading: s for s in sections}
    assert by_heading["Models > Fields"].text == "```python\nprint(user)\n```"
    error = by_heading["Validation errors > type_error.integer"]
    assert error.error_code == "type_error.integer"
    assert "Invalid integer." in error.text


def test_v2_build_combines_reference_pages_with_config_and_validators(tmp_path, monkeypatch):
    # Arrange
    files = {
        "docs/errors/validation_errors.md": "## `bytes_type`\nInvalid bytes.",
        "docs/errors/usage_errors.md": "## Unknown {#unknown}\nUnknown annotation.",
        "docs/plugins/conversion_table.py": (
            "table_rows: list = [Row(str, bytes, python_input=True)]"
        ),
        "docs/plugins/schema_mappings.toml": """
[int]
py_type = "int"
json_type = "integer"
additional = ""
defined_in = "JSON Schema"
notes = ""
""",
        "pydantic/config.py": 'class ConfigDict:\n    extra: str\n    "Extra fields."',
        "pydantic/errors.py": 'PydanticErrorCodes = Literal["unknown"]',
        "pydantic/main.py": "def parse_raw(): pass",
        "pydantic/types.py": 'PydanticCustomError("bytes_type", "Expected bytes.")',
        "pydantic-core/python/pydantic_core/__init__.py": 'MISSING = object()\n"Sentinel."',
        "pydantic-core/python/pydantic_core/core_schema.py": (
            'ErrorType = Literal["bytes_type", "timezone_offset"]'
        ),
        "pydantic-core/src/errors/types.rs": 'Self::TimezoneOffset { .. } => "offset"',
    }
    revision = cache_archive(tmp_path, monkeypatch, files)

    # Act
    _, _, sections = extract_sections(tmp_path, revision, "v2")

    # Assert
    by_heading = {s.heading: s.text for s in sections}
    assert by_heading["ConfigDict > extra"] == "Extra fields."
    assert by_heading["Types > MISSING sentinel"] == "Sentinel."
    assert by_heading["Validation Errors > timezone_offset"] == "offset"
    assert "bytes to str" in by_heading["Conversion table > str"]
    assert "type integer" in by_heading["JSON Schema mappings > int"]
    assert any(s.error_code == "value_error.jsondecode" for s in sections)
    assert [s.text for s in sections if s.error_code == "bytes_type"] == [
        "Invalid bytes.",
        "Expected bytes.",
    ]


@pytest.mark.parametrize(
    ("release", "major", "page_count"), [("1.10.27", "v1", 14), ("2.14.4", "v2", 37)]
)
def test_pinned_release_preserves_sources_and_key_sections(release, major, page_count):
    # Arrange
    cache = Path("data/raw")
    revision = REVISIONS[release]
    if not (cache / f"{revision}.zip").is_file():
        pytest.skip(f"Requires the pinned {release} source archive")

    # Act
    files, pages, sections = extract_sections(cache, revision, major)

    # Assert
    assert len(pages) == page_count
    assert set(pages) <= {s.path for s in sections}
    lengths = {path: len(files[path].splitlines()) for path in {s.path for s in sections}}
    assert all(s.text.strip() and 1 <= s.start <= s.end <= lengths[s.path] for s in sections)
    by_heading = {s.heading: s for s in sections}
    if major == "v1":
        assert by_heading["Devtools"].examples == ("docs/examples/devtools_main.py",)
        assert "path.unlink()" not in by_heading["Models > Helper Functions"].text
        assert "ignore-above" not in by_heading["Validation Decorator > Async Functions"].text
        assert (
            by_heading["Validation errors > type_error.integer"].error_code
            == "type_error.integer"
        )
    else:
        assert {"docs/migration.md", "docs/concepts/fields.md"} <= set(pages)
        assert "ConfigDict > extra" in by_heading
        assert "Types > MISSING sentinel" in by_heading
        assert by_heading["Validation Errors > int_parsing"].error_code == "int_parsing"
        assert "3.15" in by_heading["Validation Errors > frozen_dict_type"].text
        assert by_heading["Validation Errors > timezone_offset"].path.endswith("/types.rs")
        for code in ("bytes_type", "value_error"):
            matches = [s for s in sections if s.error_code == code]
            assert matches[0].path == "docs/errors/validation_errors.md"
            assert any(s.heading.startswith("Library validators >") for s in matches[1:])
