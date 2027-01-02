"""Executable checks for the version-specific claims in dev-01 through dev-07.

The project uses the v1 compatibility API bundled with Pydantic 2. The same v1
cases also run on standalone Pydantic 1.10.27 with pytest -k v1.
"""

from typing import Optional

import pydantic
import pytest
from pydantic import v1


def test_v1_optional_allows_omission_unless_marked_required():
    # Arrange
    class Profile(v1.BaseModel):
        nickname: Optional[str]  # noqa: UP045 - match the reported declaration
        title: str | None = ...

    # Act
    omitted = Profile(title=None)
    explicit = Profile(nickname=None, title=None)
    with pytest.raises(v1.ValidationError) as exc:
        Profile()

    # Assert
    assert omitted.nickname is None
    assert omitted.dict(exclude_unset=True) == {"title": None}
    assert explicit.dict(exclude_unset=True) == {"nickname": None, "title": None}
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
        (("title",), "value_error.missing")
    ]


def test_v2_optional_requires_a_default_for_omission():
    # Arrange
    class Profile(pydantic.BaseModel):
        nickname: Optional[str]  # noqa: UP045 - match the reported declaration

    class PartialProfile(Profile):
        nickname: str | None = None

    class RequiredProfile(Profile):
        nickname: str | None = pydantic.Field(...)

    # Act
    with pytest.raises(pydantic.ValidationError) as exc:
        Profile()
    explicit = Profile(nickname=None)
    omitted = PartialProfile()
    required = RequiredProfile.model_fields["nickname"].is_required()

    # Assert
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [(("nickname",), "missing")]
    assert explicit.model_dump(exclude_unset=True) == {"nickname": None}
    assert omitted.nickname is None
    assert omitted.model_dump(exclude_unset=True) == {}
    assert required


def test_v1_extra_forbid_rejects_an_otherwise_ignored_key():
    # Arrange
    class Counter(v1.BaseModel):
        count: int

    class CheckedCounter(Counter):
        class Config:
            extra = "forbid"

    payload = {"count": 3, "coutn": 4}

    # Act
    accepted = Counter(**payload)
    with pytest.raises(v1.ValidationError) as exc:
        CheckedCounter(**payload)

    # Assert
    assert accepted.dict() == {"count": 3}
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
        (("coutn",), "value_error.extra")
    ]


def test_v2_extra_forbid_rejects_an_otherwise_ignored_key():
    # Arrange
    class Counter(pydantic.BaseModel):
        count: int

    class CheckedCounter(Counter):
        model_config = pydantic.ConfigDict(extra="forbid")

    payload = {"count": 3, "coutn": 4}

    # Act
    accepted = Counter(**payload)
    with pytest.raises(pydantic.ValidationError) as exc:
        CheckedCounter(**payload)

    # Assert
    assert accepted.model_dump() == {"count": 3}
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
        (("coutn",), "extra_forbidden")
    ]


# Arrange
@pytest.mark.parametrize(
    ("api", "code"),
    [(v1, "type_error.integer"), (pydantic, "int_parsing")],
    ids=["v1", "v2"],
)
def test_integer_parsing_error_identifies_the_field_and_version(api, code):
    class Counter(api.BaseModel):
        count: int

    # Act
    with pytest.raises(api.ValidationError) as exc:
        Counter(count="xx")
    valid = Counter(count=3)

    # Assert
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [(("count",), code)]
    assert valid.count == 3


def test_v1_inherited_list_needs_a_whole_field_validator():
    # Arrange
    class Parent(v1.BaseModel):
        names: list[str]

    class PerItem(Parent):
        @v1.validator("names", each_item=True)
        def check_name(cls, name):
            if not name:
                raise ValueError("Empty name")
            return name

    class WholeField(Parent):
        @v1.validator("names")
        def check_names(cls, names):
            for name in names:
                if not name:
                    raise ValueError("Empty name")
            return names

    # Act
    skipped = PerItem(names=["Ada", ""])
    with pytest.raises(v1.ValidationError) as exc:
        WholeField(names=["Ada", ""])
    valid = WholeField(names=["Ada"])

    # Assert
    assert skipped.names == ["Ada", ""]
    assert [(e["loc"], e["msg"]) for e in exc.value.errors()] == [(("names",), "Empty name")]
    assert valid.names == ["Ada"]
