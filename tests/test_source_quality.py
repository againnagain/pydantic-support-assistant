from pathlib import Path

import pytest

from pydantic_support_assistant.corpus.markdown import clean_line, parse_page
from pydantic_support_assistant.corpus.sources import REVISIONS, get_sources
from pydantic_support_assistant.corpus.supplement import (
    conversions,
    docstrings,
    legacy_errors,
    library_errors,
    schema_mappings,
    v1_errors,
    v2_errors,
)

CACHE = Path("data/raw")


# Arrange
@pytest.mark.parametrize(
    "snippet",
    [
        "Config.fields['field_name']['env']",
        "[-][DD ][HH:MM]SS[.ffffff]",
        "TheType[T][int]",
        "GenericModel[str](a='not an int')",
        "<br> &mdash; <div>",
    ],
)
def test_inline_code_is_opaque_even_inside_a_markdown_link(snippet):
    # Act
    line = clean_line(f"See [`{snippet}`](models.md) &mdash; or `{snippet}`.<br>")

    # Assert
    assert line == f"See `{snippet}` — or `{snippet}`."


def test_footnotes_and_text_inside_html_are_retained():
    # Arrange
    note = """[^1]: <div>Annotated as `Optional['int']`</div> <a name="anchor"></a>"""

    # Act
    lines = [clean_line(note), clean_line("[label]: https://example.org/")]

    # Assert
    assert lines == ["[^1]: Annotated as `Optional['int']`", ""]


def test_config_example_uses_the_same_fence_rules_as_markdown():
    # Arrange
    files = {
        "pydantic/config.py": '''
class ConfigDict:
    extra: str
    """
    ```python {test="skip" requires="3.12"}
    print("extra")
    ```
    """
''',
        "pydantic-core/python/pydantic_core/__init__.py": "",
    }

    # Act
    (section,) = docstrings(files)

    # Assert
    assert section.text == 'Requires Python 3.12.\n\n```python\nprint("extra")\n```'


def test_v1_error_codes_use_the_inherited_category_and_declared_suffix():
    # Arrange
    files = {
        "pydantic/errors.py": """
class IntegerError(PydanticTypeError):
    msg_template = 'not an integer'

class PositiveError(IntegerError):
    code = 'positive_number'
    msg_template = 'must be positive'
""",
        "pydantic/error_wrappers.py": "def _get_exc_type(cls): pass",
    }

    # Act
    codes = [section.error_code for section in v1_errors(files)]

    # Assert
    assert "type_error.integer" in codes
    assert "type_error.positive_number" in codes


def test_v2_registry_rejects_a_missing_validation_error():
    # Arrange
    page = "docs/errors/usage_errors.md"
    files = {
        page: "## First {#first}\nExample\n## Second {#second}\nExample",
        "pydantic/errors.py": 'PydanticErrorCodes = Literal["first", "second"]',
        "pydantic-core/python/pydantic_core/core_schema.py": (
            'ErrorType = Literal["int_parsing", "timezone_offset"]'
        ),
        "pydantic-core/src/errors/types.rs": 'Self::TimezoneOffset { .. } => "offset"',
    }
    sections = parse_page(page, files, [])

    # Act and Assert
    with pytest.raises(ValueError, match="ErrorType.*int_parsing"):
        v2_errors(files, sections)


def test_static_library_extraction_keeps_distinct_messages_and_audits_repetitions():
    # Arrange
    files = {
        "pydantic/types.py": """
raise RuntimeError('module must not be executed')
PydanticCustomError('bytes_type', 'first')
PydanticCustomError('bytes_type', 'first')
PydanticCustomError('bytes_type', f'second {name}')
schema(custom_error_type='another', custom_error_message='third')
PydanticCustomError(dynamic_code, 'unknown')
""",
        "pydantic/v1/items.py": "PydanticCustomError('legacy', 'unrelated')",
        "tests/example.py": "PydanticCustomError('test', 'test')",
    }
    audit = []

    # Act
    rows = list(library_errors(files, audit=audit))

    # Assert
    assert [row.error_code for row in rows] == ["bytes_type", "bytes_type", "another"]
    assert [row.start for row in rows] == [3, 5, 6]
    assert rows[0].text == "first"
    assert "second {name}" in rows[1].text
    assert len(audit) == 1
    assert audit[0]["line"] == 4
    assert "#L3-L3" in audit[0]["detail"]


def test_never_valid_is_not_labeled_as_a_lax_conversion():
    # Arrange
    path = "docs/plugins/conversion_table.py"
    rows = """table_rows: list = [
        Row(callable, '-', json_input=True, condition='Never valid.'),
        Row(str, bytes, python_input=True),
    ]"""

    # Act
    rejected, allowed = conversions({path: rows})

    # Assert
    assert "Never valid" in rejected.text and "lax" not in rejected.text
    assert "Python, lax" in allowed.text


def test_schema_mappings_separate_keywords_from_json_types_and_flag_stale_rows():
    # Arrange
    path = "docs/plugins/schema_mappings.toml"
    source = """
[ConstrainedInt]
py_type = "ConstrainedInt"
[Union]
py_type = "Union"
json_type = "anyOf"
additional = ""
defined_in = "JSON Schema Validation"
notes = ""
"""
    audit = []

    # Act
    (row,) = schema_mappings({path: source}, "v2", audit)

    # Assert
    assert row.start == 4
    assert "keyword anyOf" in row.text
    assert audit[0]["detail"] == "ConstrainedInt"


# Arrange
@pytest.mark.skipif(
    not all((CACHE / f"{sha}.zip").is_file() for sha in REVISIONS.values()),
    reason="Requires the pinned source archives",
)
def test_pinned_error_sources_keep_specialized_messages_for_documented_codes():
    v1, v2 = [get_sources(CACHE, sha, offline=True) for sha in REVISIONS.values()]
    reference = [
        section
        for group in ("usage", "validation")
        for section in parse_page(f"docs/errors/{group}_errors.md", v2, [])
    ]
    v2_errors(v2, reference)
    audit = []

    # Act
    extra = list(library_errors(v2, audit=audit))
    legacy = {
        v: {row.error_code for row in legacy_errors(files, v)}
        for v, files in (("v1", v1), ("v2", v2))
    }

    # Assert
    codes = {row.error_code for row in extra}
    documented = {s.error_code for s in reference}
    assert codes & documented == {"bytes_type", "value_error"}
    assert len(codes - documented) == 35
    assert len(extra) == len({(row.error_code, row.text) for row in extra}) == 46
    assert len(audit) == 11
    assert {row.text for row in extra if row.error_code == "bytes_type"} == {
        "Input must be bytes",
        "Input must be valid bytes",
    }
    assert {row.text for row in extra if row.error_code == "value_error"} == {
        "value is not a valid email address: {reason}",
    }
    assert len({row.text for row in extra if row.error_code == "color_error"}) == 7
    for row in extra:
        lines = v2[row.path].splitlines()[row.start - 1 : row.end]
        assert row.error_code in "\n".join(lines)
    assert {"value_error.jsondecode", "value_error.unicodedecode"} <= legacy["v1"] & legacy[
        "v2"
    ]
    assert {"value_error.unicode", "value_error.unicodeencode"} <= legacy["v1"]
    assert "type_error" in legacy["v2"]
