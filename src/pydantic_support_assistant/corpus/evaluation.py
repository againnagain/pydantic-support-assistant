"""Validate hand-written questions and resolve evidence without exposing labels to retrieval."""

from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Text = Annotated[str, Field(min_length=1)]
Reference = Annotated[str, Field(pattern=r"^[\w./-]+#L[1-9]\d*$")]


class Question(BaseModel):
    """One expected first action per question, independent of later tool calls."""

    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^(dev|test)-\d{2,}$")
    split: Literal["dev", "test"]
    topic: Text
    query: Text
    version: Literal["v1", "v2"] | None
    actions: list[Literal["lookup_error", "search_docs", "clarify"]] = Field(
        min_length=1, max_length=1
    )
    criterion: Text
    error_code: Text | None = None
    evidence: list[Reference] = Field(default_factory=list)
    passage_anchors: dict[Reference, list[Text]] = Field(default_factory=dict)
    inspired_by: str | None = Field(
        default=None, pattern=r"^https://github\.com/pydantic/pydantic/issues/[1-9]\d*$"
    )

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if not self.id.startswith(self.split + "-"):
            raise ValueError("ID does not match split")
        action = self.actions[0]
        if action == "clarify" and self.evidence:
            raise ValueError("Clarification cannot carry a tool target")
        if (action == "lookup_error") != bool(self.error_code):
            raise ValueError("Only exact lookups require an error code")
        if action == "search_docs" and not self.evidence:
            raise ValueError("Search requires evidence")
        if action != "search_docs" and self.passage_anchors:
            raise ValueError("Only document search uses passage anchors")
        if len(set(self.evidence)) != len(self.evidence):
            raise ValueError("Duplicate source reference")
        if self.passage_anchors.keys() - set(self.evidence):
            raise ValueError("Passage anchors must belong to an evidence source")
        if any(
            not terms or len(set(terms)) != len(terms)
            for terms in self.passage_anchors.values()
        ):
            raise ValueError("Passage anchors must be nonempty and distinct")
        return self


def read_questions(path: Path) -> list[Question]:
    """Validate the catalog even on a clean checkout without downloaded sources."""
    topics, identifiers, texts = {}, set(), set()
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            q = Question.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        query = " ".join(q.query.casefold().split())
        if query in texts or q.id in identifiers:
            raise ValueError(f"Duplicate question: {q.id}")
        topic = " ".join(q.topic.casefold().split())
        if topics.setdefault(topic, q.split) != q.split:
            raise ValueError(f"Cross-split topic leakage: {q.topic}")
        identifiers.add(q.id)
        texts.add(query)
        questions.append(q)
    if not questions:
        raise ValueError("Empty evaluation set")
    return questions


def _gold_passages(q, ref, candidates):
    """Match literal anchors in the body only. A repeated heading is not evidence."""
    terms = q.passage_anchors.get(ref, [])
    if len(candidates) > 1 and not terms:
        raise ValueError(f"{q.id}: add anchors for multi-passage section {ref}")
    hits = []
    for passage in candidates:
        body = passage["text"].split("\n\n", 1)[-1]
        if all(term in body for term in terms):
            hits.append(passage["passage_id"])
    if not hits:
        raise ValueError(f"{q.id}: no passage supports {ref}")
    return hits


def resolve_questions(path: Path, sections: list[dict], passages: list[dict] | None = None):
    """Resolve source coordinates without filling in an unspecified query version."""
    references = defaultdict(list)
    codes = defaultdict(list)
    children = defaultdict(list)
    for passage in passages or ():
        children[passage["section_id"]].append(passage)
    for section in sections:
        key = f"{section['path']}#L{section['line_start']}"
        references[key].append(section)
        if section["error_code"]:
            codes[section["version"], section["error_code"]].append(section)

    questions = []
    assigned = {}
    for q in read_questions(path):
        matches, gold = [], []
        if q.error_code:
            for v in [q.version] if q.version else ["v1", "v2"]:
                matches.extend(codes[v, q.error_code])
            if not matches:
                raise ValueError(f"{q.id}: unknown error code {q.error_code}")
        for ref in q.evidence:
            candidates = [
                s for s in references[ref] if not q.version or s["version"] == q.version
            ]
            if len(candidates) != 1:
                raise ValueError(f"{q.id}: unresolved or ambiguous gold section {ref}")
            section = candidates[0]
            matches.append(section)
            if passages is not None and q.actions[0] == "search_docs":
                gold.extend(_gold_passages(q, ref, children[section["section_id"]]))
        ids = [s["section_id"] for s in matches]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{q.id}: duplicate gold section")
        if any(assigned.setdefault(key, q.split) != q.split for key in ids):
            raise ValueError(f"{q.id}: cross-split evidence leakage")
        question = q.model_dump(exclude_unset=True)
        question["section_ids"] = ids
        question["evidence_versions"] = sorted({s["version"] for s in matches})
        if passages is not None and q.actions[0] == "search_docs":
            question["passage_ids"] = gold
        questions.append(question)
    return questions
