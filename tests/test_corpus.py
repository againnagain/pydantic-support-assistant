import json
import sqlite3
from contextlib import closing
from zipfile import ZipFile

import pytest
from sqlalchemy.exc import IntegrityError
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from pydantic_support_assistant.corpus.evaluation import resolve_questions
from pydantic_support_assistant.corpus.markdown import Section, blocks, parse_page
from pydantic_support_assistant.corpus.passages import (
    error_index,
    make_passages,
    make_sections,
    split_text,
)
from pydantic_support_assistant.corpus.sources import get_sources
from pydantic_support_assistant.corpus.storage import save_jsonl, save_sqlite
from pydantic_support_assistant.corpus.supplement import v1_errors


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


@pytest.fixture
def tokenizer():
    # No network access or pretrained vocabulary is necessary to test the budget.
    tok = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


def test_token_budget_includes_heading_and_preserves_long_examples(tokenizer):
    # Arrange
    title = "Pydantic v2 | Fields"
    lines = [f"x{i} = {i}" for i in range(20)]
    example = "```python\n" + "\n".join(lines) + "\n```"

    # Act
    parts = list(split_text(title, example, tokenizer, budget=19))

    # Assert
    assert len(parts) > 1
    assert all(partial for _, partial in parts)
    assert all(len(tokenizer.encode(title + "\n\n" + p).ids) <= 19 for p, _ in parts)
    assert [line for p, _ in parts for line in p.splitlines()[1:-1]] == lines
    assert all(len(list(blocks(p))) == 1 for p, _ in parts)


def test_example_moves_with_its_intro_when_it_fits(tokenizer):
    # Arrange
    intro = "For example:"
    example = "```python\nx = 1\n```"
    body = "word " * 20 + "\n\n" + intro + "\n\n" + example

    # Act
    parts = list(split_text("Title", body, tokenizer, budget=25))

    # Assert
    assert parts[-1] == (intro + "\n\n" + example, False)


def test_token_budget_counts_special_tokens_at_the_boundary(tokenizer):
    # Arrange
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )

    # Act
    parts = list(split_text("Title", "one two\nthree", tokenizer, budget=5))

    # Assert
    assert parts == [("one two", False), ("three", False)]
    assert len(tokenizer.encode("Title\n\none two").ids) == 5


def test_citations_match_the_visible_part_of_an_included_example(tokenizer):
    # Arrange
    page, source = "docs/usage/models.md", "docs/examples/model.py"
    files = {
        page: "## Model\n{!.tmp_examples/model.md!}",
        source: "setup()\n# ignore-above\nprint(user)\n# ignore-below\ncleanup()",
    }
    parts = parse_page(page, files, [])

    # Act
    sections = list(make_sections("v1", "1.10.27", "a" * 40, files, parts))
    (passage,) = make_passages(sections, tokenizer)

    # Assert
    assert passage["example_urls"] == [
        f"https://github.com/pydantic/pydantic/blob/{'a' * 40}/{source}"
    ]
    assert "print(user)" in passage["text"]
    assert "setup()" not in passage["text"] and "cleanup()" not in passage["text"]


def test_different_exceptions_can_share_one_code():
    # Arrange
    files = {
        "pydantic/errors.py": """
class UrlError(PydanticValueError):
    code = 'url'

class HostError(UrlError):
    code = 'url.host'
    msg_template = 'bad host'

class TldError(UrlError):
    code = 'url.host'
    msg_template = 'bad top level domain'
""",
        "pydantic/error_wrappers.py": "def _get_exc_type(cls): pass",
    }

    # Act
    sections = list(make_sections("v1", "1.0", "a" * 40, files, v1_errors(files)))
    index = error_index(sections)

    # Assert
    entry = next(row for row in index if row["code"] == "value_error.url.host")
    assert len(set(entry["section_ids"])) == 2


def test_invalid_range_has_no_citation():
    # Arrange
    item = Section("test.md", "Title", 1, 20, "Content")

    # Act and Assert
    with pytest.raises(ValueError, match="line range"):
        list(make_sections("v2", "2.0", "b" * 40, {"test.md": "Content"}, [item]))


def test_each_piece_of_a_large_table_keeps_the_column_names(tokenizer):
    # Arrange
    header = "| Source | Target |\n| :--- | ---: |"
    rows = [f"| old{i} | new{i} |" for i in range(8)]
    table = header + "\n" + "\n".join(rows)

    # Act
    pieces = list(split_text("Migration", table, tokenizer, budget=23))

    # Assert
    assert len(pieces) > 1
    assert all(body.startswith(header) and not partial for body, partial in pieces)
    assert [row for body, _ in pieces for row in body.splitlines()[2:]] == rows
    assert all(len(tokenizer.encode("Migration\n\n" + body).ids) <= 23 for body, _ in pieces)


def test_code_lead_is_removed_before_splitting_a_wide_line(tokenizer):
    # Arrange
    code = "```python\none two three four five six seven\nnext line\n```"
    text = "Intro:\n\n" + code

    # Act
    pieces = list(split_text("Title", text, tokenizer, budget=10))

    # Assert
    assert [body for body, partial in pieces if partial] == [
        "```python\none two three four five six seven\n```",
        "```python\nnext line\n```",
    ]


def test_oversized_later_line_never_escapes_the_budget(tokenizer):
    # Arrange
    code = "```python\nx = 1\n" + "word " * 40 + "\n```"

    # Act and Assert
    with pytest.raises(ValueError, match="Single line"):
        list(split_text("Title", code, tokenizer, budget=20))


def test_passages_cite_only_the_included_examples(tokenizer):
    # Arrange
    page, first, second = "p.md", "docs/examples/first.py", "docs/examples/second.py"
    files = {
        page: "First:\n{!.tmp_examples/first.md!}\n```bash\npython demo.py\n```\n"
        "Second:\n{!.tmp_examples/second.md!}",
        first: "print(1)",
        second: "\n".join(f"x{i} = {i}" for i in range(360)),
    }
    parents = list(make_sections("v1", "1.0", "a" * 40, files, parse_page(page, files, [])))

    # Act
    first_part, *others = make_passages(parents, tokenizer)

    # Assert
    first_url, second_url = parents[0]["example_urls"]
    assert first_part["example_urls"] == [first_url]
    assert len(others) > 1
    assert all(p["example_urls"] == [second_url] and p["partial_code"] for p in others)
    assert all(first_url not in p["example_urls"] for p in others)


def test_reversed_example_sources_fail_before_publication():
    # Arrange
    section = Section("p.md", "Title", 1, 1, "```python\nprint(1)\n```", examples=("other.py",))
    files = {"p.md": "Title", "other.py": "print(2)"}

    # Act and Assert
    with pytest.raises(ValueError, match="Example sources"):
        list(make_sections("v1", "1.0", "1" * 40, files, [section]))


def test_versioned_ids_are_stable_and_sqlite_links_to_parents(tmp_path, tokenizer):
    # Arrange
    files = {"p.md": "## Heading\ntext"}
    page = parse_page("p.md", files, [])
    db = tmp_path / "corpus.sqlite"

    # Act
    sections = list(make_sections("v1", "1.0", "a" * 40, files, page))
    repeat = list(make_sections("v1", "1.0", "a" * 40, files, page))
    other = list(make_sections("v2", "2.0", "b" * 40, files, page))
    passages = list(make_passages(sections, tokenizer))
    save_sqlite(db, sections, passages)

    # Assert
    assert passages == list(make_passages(repeat, tokenizer))
    assert sections[0]["section_id"] != other[0]["section_id"]
    assert sections[0]["source_url"].endswith("/p.md?plain=1#L1-L2")
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT count(*) FROM passages").fetchone() == (1,)


def test_sqlite_rejects_a_passage_with_a_missing_parent(tmp_path, tokenizer):
    # Arrange
    files = {"p.md": "Content"}
    sections = list(make_sections("v2", "2.0", "a" * 40, files, parse_page("p.md", files, [])))
    (passage,) = make_passages(sections, tokenizer)
    passage["section_id"] = "missing"

    # Act and Assert
    with pytest.raises(IntegrityError, match="FOREIGN KEY"):
        save_sqlite(tmp_path / "corpus.sqlite", sections, [passage])


def test_sqlite_keeps_example_links_per_passage_and_rejects_append(tmp_path, tokenizer):
    # Arrange
    files = {
        "p.md": "{!.tmp_examples/a.md!}\n{!.tmp_examples/b.md!}",
        "docs/examples/a.py": "print(1)",
        "docs/examples/b.py": "word " * 505,
    }
    rows = list(make_sections("v1", "1.0", "a" * 40, files, parse_page("p.md", files, [])))
    passages = list(make_passages(rows, tokenizer))
    path = tmp_path / "corpus.sqlite"

    # Act
    save_sqlite(path, rows, passages)
    with pytest.raises(FileExistsError):
        save_sqlite(path, rows, passages)

    # Assert
    with closing(sqlite3.connect(path)) as conn:
        links = conn.execute("SELECT example_urls FROM passages ORDER BY ordinal")
        assert [json.loads(row[0]) for row in links] == [
            [url] for url in rows[0]["example_urls"]
        ]


def test_topic_cannot_leak_between_splits(tmp_path):
    # Arrange
    path = tmp_path / "questions.jsonl"
    case = {
        "topic": "input",
        "version": None,
        "actions": ["clarify"],
        "criterion": "Ask for a minimal reproduction.",
    }
    save_jsonl(
        path,
        [
            {**case, "id": "dev-01", "split": "dev", "query": "What's wrong?"},
            {**case, "id": "test-01", "split": "test", "query": "What went wrong?"},
        ],
    )

    # Act and Assert
    with pytest.raises(ValueError, match="topic leakage"):
        resolve_questions(path, [])


def test_unknown_version_is_not_filled_from_answer_key(tmp_path):
    # Arrange
    path = tmp_path / "questions.jsonl"
    payload = {
        "id": "test-01",
        "split": "test",
        "query": "int_parsing",
        "topic": "parsing",
        "version": None,
        "actions": ["lookup_error"],
        "error_code": "int_parsing",
        "criterion": "Describe the invalid integer.",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    section = {
        "section_id": "s1",
        "version": "v2",
        "path": "p.md",
        "line_start": 1,
        "error_code": "int_parsing",
    }

    # Act
    (case,) = resolve_questions(path, [section])

    # Assert
    assert case["version"] is None
    assert case["evidence_versions"] == ["v2"]
    assert case["section_ids"] == ["s1"]
