import pytest
from pydantic import ValidationError

from pydantic_support_assistant.tool_args import LookupErrorArgs, SearchDocsArgs


def test_search_keeps_the_version_unknown_when_omitted():
    args = SearchDocsArgs.model_validate({"query": "  Reject unknown keys  "})

    assert args.query == "Reject unknown keys"
    assert args.version is None


@pytest.mark.parametrize(
    ("code", "version"),
    [("type_error.integer", "v1"), ("int_parsing", "v2"), ("import-error", "v2")],
)
def test_lookup_accepts_pydantic_identifiers(code, version):
    args = LookupErrorArgs.model_validate({"code": code, "version": version})

    assert args.code == code
    assert args.version == version


@pytest.mark.parametrize(
    ("schema", "payload", "field", "error_type"),
    [
        (SearchDocsArgs, {"query": "  "}, "query", "string_too_short"),
        (SearchDocsArgs, {"query": "extra", "limit": 5}, "limit", "extra_forbidden"),
        (LookupErrorArgs, {"code": "Field required"}, "code", "string_pattern_mismatch"),
        (LookupErrorArgs, {"code": "missing", "version": "v3"}, "version", "literal_error"),
        (LookupErrorArgs, {"code": 42}, "code", "string_type"),
        (LookupErrorArgs, {}, "code", "missing"),
    ],
)
def test_rejects_invalid_tool_arguments(schema, payload, field, error_type):
    with pytest.raises(ValidationError) as exc:
        schema.model_validate(payload)

    error = exc.value.errors()[0]
    assert error["loc"] == (field,)
    assert error["type"] == error_type
