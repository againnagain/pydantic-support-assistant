"""Check the tracked pilot labels on a clean checkout, without downloading the corpus."""

from collections import Counter
from pathlib import Path

import pytest

from pydantic_support_assistant.corpus.evaluation import read_questions, resolve_questions
from pydantic_support_assistant.corpus.storage import save_jsonl

CATALOG = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
REF = "docs/models.md#L15"


@pytest.fixture
def label():
    return {
        "id": "dev-01",
        "split": "dev",
        "topic": "copy",
        "query": "Can a copied object be independent?",
        "actions": ["search_docs"],
        "version": "v2",
        "criterion": "Demonstrate a deep copy.",
        "evidence": [REF],
        "passage_anchors": {REF: ["deep=True"]},
    }


@pytest.fixture
def parent():
    return {
        "section_id": "s1",
        "path": "docs/models.md",
        "line_start": 15,
        "version": "v2",
        "error_code": None,
    }


def test_pilot_catalog_is_valid_without_generated_data():
    # Arrange
    expected = {
        "dev": {"search_docs": 5, "lookup_error": 2, "clarify": 1},
        "test": {"search_docs": 22, "lookup_error": 8, "clarify": 2},
    }

    # Act
    questions = read_questions(CATALOG)

    # Assert
    for split, counts in expected.items():
        cases = [q for q in questions if q.split == split]
        assert Counter(q.actions[0] for q in cases) == counts
    for q in questions:
        if "search_docs" in q.actions:
            assert set(q.evidence) == set(q.passage_anchors)
        if q.error_code:
            assert q.error_code in q.query
    dev = {ref for q in questions if q.split == "dev" for ref in q.evidence}
    test = {ref for q in questions if q.split == "test" for ref in q.evidence}
    assert dev.isdisjoint(test)


# Arrange
@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "test-01"},
        {"version": "v3"},
        {"criterion": "  "},
        {"topic": "   "},
        {"actions": []},
        {"actions": ["unknown"]},
        {"actions": ["clarify"]},
        {"actions": ["search_docs", "search_docs"]},
        {"actions": ["lookup_error"]},
        {"actions": ["lookup_error", "search_docs"], "error_code": "value_error"},
        {"actions": ["lookup_error"], "error_code": "value_error"},
        {"actions": ["search_docs", "clarify"]},
        {"error_code": "unexpected"},
        {"evidence": [REF, REF]},
        {"evidence": [], "passage_anchors": {}},
        {"evidence": ["docs/models.md#L0"]},
        {"passage_anchors": {REF: [" "]}},
        {"passage_anchors": {REF: []}},
        {"passage_anchors": {REF: ["foo", "foo"]}},
        {"passage_anchors": {"docs/missing.md#L2": ["foo"]}},
        {"unknown": True},
    ],
)
def test_inconsistent_labels_are_rejected(tmp_path, label, invalid):
    path = tmp_path / "labels.jsonl"
    save_jsonl(path, [label | invalid])

    # Act and Assert
    with pytest.raises(ValueError, match=r"labels.jsonl:1:"):
        read_questions(path)


def test_missing_rubric_is_an_error(tmp_path, label):
    # Arrange
    path = tmp_path / "labels.jsonl"
    del label["criterion"]
    save_jsonl(path, [label])

    # Act and Assert
    with pytest.raises(ValueError, match="criterion"):
        read_questions(path)


def test_unknown_error_is_not_masked_by_supplementary_reference(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    label.update(actions=["lookup_error"], error_code="typo", passage_anchors={})
    save_jsonl(path, [label])

    # Act and Assert
    with pytest.raises(ValueError, match="unknown error code"):
        resolve_questions(path, [parent])


def test_keyword_in_a_heading_is_not_sufficient_for_relevance(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    save_jsonl(path, [label])
    passages = [
        {"section_id": "s1", "passage_id": "p1", "text": "deep=True\n\nIntroduces copy()."},
        {"section_id": "s1", "passage_id": "p2", "text": "Copy\n\nUse model_copy(deep=True)."},
        {"section_id": "s2", "passage_id": "p3", "text": "Copy\n\ndeep=True"},
    ]

    # Act
    (question,) = resolve_questions(path, [parent], passages)

    # Assert
    assert question["section_ids"] == ["s1"]
    assert question["passage_ids"] == ["p2"]


def test_all_anchors_must_occur_in_the_same_passage(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    label["passage_anchors"][REF].append("model_copy")
    save_jsonl(path, [label])
    passages = [
        {"section_id": "s1", "passage_id": "p1", "text": "Copy\n\nmodel_copy"},
        {"section_id": "s1", "passage_id": "p2", "text": "Copy\n\ndeep=True"},
    ]

    # Act and Assert
    with pytest.raises(ValueError, match="no passage supports"):
        resolve_questions(path, [parent], passages)


def test_missing_multi_passage_anchors_are_rejected(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    del label["passage_anchors"]
    save_jsonl(path, [label])
    passages = [
        {"section_id": "s1", "passage_id": "p1", "text": "Copy\n\nA"},
        {"section_id": "s1", "passage_id": "p2", "text": "Copy\n\nB"},
    ]

    # Act and Assert
    with pytest.raises(ValueError, match="multi-passage"):
        resolve_questions(path, [parent], passages)


def test_same_evidence_cannot_move_between_splits(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    test = dict(label, topic="other", query="Other question", split="test", id="test-01")
    save_jsonl(path, [label, test])

    # Act and Assert
    with pytest.raises(ValueError, match="evidence leakage"):
        resolve_questions(path, [parent])


def test_case_and_spacing_cannot_hide_topic_leakage(tmp_path, label):
    # Arrange
    path = tmp_path / "labels.jsonl"
    dev = dict(label, topic="Model  Copy")
    test = dict(label, topic="model copy", query="Other question", split="test", id="test-01")
    save_jsonl(path, [dev, test])

    # Act and Assert
    with pytest.raises(ValueError, match="topic leakage"):
        read_questions(path)


def test_only_an_explicit_version_can_resolve_an_ambiguous_reference(tmp_path, label, parent):
    # Arrange
    path = tmp_path / "labels.jsonl"
    sections = [parent, dict(parent, version="v1", section_id="other")]
    save_jsonl(path, [label | {"version": None}])

    # Act
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_questions(path, sections)
    save_jsonl(path, [label])
    (resolved,) = resolve_questions(path, sections)

    # Assert
    assert resolved["version"] == "v2"
    assert resolved["section_ids"] == ["s1"]
