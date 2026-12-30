import pytest
from pydantic import ValidationError

from pydantic_support_assistant.tool_args import LookupErrorArgs, SearchDocsArgs


def test_search_keeps_the_version_unknown_when_omitted():
    # Arrange
    payload = {"query": "  Reject unknown keys  "}

    # Act
    args = SearchDocsArgs.model_validate(payload)

    # Assert
    assert args.query == "Reject unknown keys"
    assert args.version is None


# Arrange
@pytest.mark.parametrize(
    ("code", "version"),
    [("type_error.integer", "v1"), ("int_parsing", "v2"), ("import-error", "v2")],
)
def test_lookup_accepts_pydantic_identifiers(code, version):
    # Act
    args = LookupErrorArgs.model_validate({"code": code, "version": version})

    # Assert
    assert args.code == code
    assert args.version == version


# Arrange
@pytest.mark.parametrize(
    ("schema", "payload", "field", "error_type"),
    [
        (SearchDocsArgs, {"query": "  "}, "query", "string_too_short"),
        (SearchDocsArgs, {"query": "extra", "limit": 5}, "limit", "extra_forbidden"),
        (LookupErrorArgs, {"code": "Field required"}, "code", "string_pattern_mismatch"),
        (LookupErrorArgs, {"code": "missing", "version": "v3"}, "version", "literal_error"),
        (LookupErrorArgs, {"code": 42}, "code", "string_type"),
        (LookupErrorArgs, {}, "code", "missing"),
        (SearchDocsArgs, {}, "query", "missing"),
        (LookupErrorArgs, {"code": b"int_parsing"}, "code", "string_type"),
    ],
)
def test_rejects_invalid_tool_arguments(schema, payload, field, error_type):
    # Act
    with pytest.raises(ValidationError) as exc:
        schema.model_validate(payload)

    # Assert
    error = exc.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == error_type
