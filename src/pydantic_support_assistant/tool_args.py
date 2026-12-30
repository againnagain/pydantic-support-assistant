"""Validate the arguments proposed by the model before running a tool."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    version: Literal["v1", "v2"] | None = Field(
        default=None,
        description="Pydantic API used by the caller. Omit if unknown.",
    )


class LookupErrorArgs(ToolArgs):
    """Arguments for lookup_error."""

    code: str = Field(
        pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$",
        description="Pydantic error identifier, such as int_parsing or type_error.integer.",
    )


class SearchDocsArgs(ToolArgs):
    """Arguments for search_docs."""

    query: str = Field(min_length=1, description="English question or search terms.")
