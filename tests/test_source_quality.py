import pytest

from pydantic_support_assistant.corpus.markdown import clean_line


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
