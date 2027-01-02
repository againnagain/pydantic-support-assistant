"""Parse the two pinned documentation layouts, preserving line numbers and code fences."""

import re
from dataclasses import dataclass
from html import unescape
from pathlib import PurePosixPath
from textwrap import dedent

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
INCLUDE = re.compile(r"\{!\.tmp_examples/([\w-]+)\.md!\}")
DIRECTIVE = re.compile(r"\{!|^\s*(?:\{\{|:::|--8<--|\{%|!!!|\?\?\?|=== |///)")
# Tables and the MISSING docstring are imported from their actual definitions in supplement.py.
# pydantic-settings lives in a different project. Keep only its local overview.
GENERATED = {
    "{!.tmp_schema_mappings.html!}",
    "{{ schema_mappings_table }}",
    "{{ pydantic_settings }}",
    "::: pydantic_core.MISSING",
    *(
        f"{{{{ conversion_table_{key} }}}}"
        for key in ("all", "json", "json_strict", "python", "python_strict")
    ),
}


@dataclass(frozen=True)
class Section:
    path: str
    heading: str
    start: int
    end: int
    text: str
    error_code: str | None = None
    examples: tuple[str, ...] = ()


def clean_line(line: str) -> str:
    """Simplify presentation syntax only outside code blocks."""
    line = line.strip()
    if line in {"{ .annotate }", "---"} or line.startswith(("[](){#", "{#", "![")):
        return ""
    if re.match(r"^\[(?!\^)[^\]]+\]:\s+", line):  # Link definitions, except footnotes
        return ""
    if line.startswith("??? api "):
        return "API reference:"
    if line == "!!!note":
        return "Note:"

    # GenericModel[str](...) and fields['name']['env'] look like Markdown links.
    # Protect code spans even when the surrounding label is itself a link.
    spans = []

    def protect(match):
        spans.append(match[0])
        return f"\0{len(spans) - 1}\0"

    if "\0" in line:
        raise ValueError("Unexpected null character in Markdown")
    line = INLINE_CODE.sub(protect, line)
    if line.startswith("///"):
        line = line[3:].strip().replace(" | ", " ")
    if line.startswith(("!!! ", "??? ", "???+ ", '=== "')):
        line = line.split(" ", 1)[1].strip('"').replace(' "', ": ") + ":"
    line = re.sub(r"</?(?:a|div|figure|h[3-6])(?:\s+[^>]*)?>", "", line)
    line = re.sub(r"<br\s*/?>", " ", line)
    line = re.sub(r"\[([^\]]+)\](?:\([^)\n]+\)|\[[^\]]*\])", r"\1", line)
    return re.sub(r"\0(\d+)\0", lambda m: spans[int(m[1])], unescape(line).strip())


def visible_example(source: str) -> str:
    """Apply the line markers from v1's docs/build/exec_examples.py without running it."""
    lines = source.splitlines()
    if "# ignore-above" in lines:
        lines = lines[lines.index("# ignore-above") + 1 :]
    if "# ignore-below" in lines:
        lines = lines[: lines.index("# ignore-below")]
    return "\n".join(lines).rstrip()


def parse_page(path: str, files: dict[str, str], audit: list[dict]) -> list[Section]:
    lines = files[path].splitlines()
    title = PurePosixPath(path).stem.replace("_", " ").title()
    parts: list[Section] = []
    headings: dict[int, str] = {}
    start, error_code = 1, None
    body, examples = [], []

    def record(kind, line, detail):
        audit.append({"path": path, "line": line, "kind": kind, "detail": detail})

    def flush(end: int):
        text = "\n\n".join(blocks("\n".join(body)))
        heading = " > ".join(dict.fromkeys([title, *headings.values()]))
        if text:
            parts.append(Section(path, heading, start, end, text, error_code, tuple(examples)))
        elif headings:
            record("empty_or_container", start, heading)
        body.clear()
        examples.clear()

    fence, comment, skip_options = "", False, False
    if lines and lines[0] == "---":
        start = lines.index("---", 1) + 2
    for n, line in enumerate(lines[start - 1 :], start):
        stripped = line.strip()
        if fence:
            body.append(line)
            if stripped == fence:
                fence = ""
            continue
        if comment:
            comment = "-->" not in stripped
            continue
        if stripped.startswith("<!--"):
            comment = "-->" not in stripped
            continue
        if skip_options and line.startswith("    "):
            continue
        skip_options = False
        if match := FENCE.match(line):
            fence = match[1]
            body.append(line)
        elif match := re.match(r"^(#{1,6})\s+(.+)$", line):
            flush(n - 1)
            start = n
            level, label = len(match[1]), match[2].strip()
            anchor = re.search(r"\{#([^}]+)\}", label)
            label = clean_line(re.sub(r"\s*\{#.*?\}", "", label)).replace("`", "")
            headings = {k: v for k, v in headings.items() if k < level}
            headings[level] = label
            if level <= 2 and path.endswith("/validation_errors.md"):
                error_code = label
            if level <= 2 and path.endswith("/usage_errors.md"):
                error_code = anchor[1] if anchor else None
        elif match := INCLUDE.fullmatch(stripped):
            source = f"docs/examples/{match[1]}.py"
            example = visible_example(files.get(source, ""))
            if not example:
                raise ValueError(f"Missing or empty example {source} at {path}:{n}")
            body.extend(["", "```python", example, "```", ""])
            examples.append(source)
        elif stripped == "{!.tmp_examples/devtools_main.html!}":
            # The v1 site build generates this file by capturing stdout.
            body.append("[Generated terminal output omitted.]")
            record("omitted_output", n, stripped)
        elif stripped in GENERATED:
            skip_options = stripped.startswith(":::")
            kind = "external_project" if stripped == "{{ pydantic_settings }}" else "generated"
            record(kind, n, stripped)
        elif path.endswith("/conversion_table.md") and stripped.startswith("=== "):
            continue
        else:
            cleaned = clean_line(line)
            if DIRECTIVE.search(cleaned):
                raise ValueError(f"Unresolved directive at {path}:{n}: {cleaned}")
            body.append(cleaned)
    if fence or comment:
        raise ValueError(f"Unclosed block in {path}")
    flush(len(lines))
    return parts


def _fence_caption(options: str) -> str:
    """Keep reader-facing attributes together, excluding build flags like lint and test."""
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', options))
    lines = []
    if title := attrs.get("title"):
        lines.append(title)
    if version := attrs.get("requires"):
        lines.append(f"Requires Python {version}.")
    return "\n".join(lines)


def blocks(text: str):
    """Yield paragraphs, captions and intact examples from Markdown or docstrings."""
    lines, fence = [], ""
    for line in text.splitlines():
        if fence:
            lines.append(line)
            if line.strip() == fence:
                yield dedent("\n".join(lines))
                fence, lines = "", []
        elif match := FENCE.match(line):
            if lines:
                yield "\n".join(lines)
            if options := re.search(r"\s*\{(.*)\}\s*$", line):
                if caption := _fence_caption(options[1]):
                    yield caption
                line = line[: options.start()]
            fence, lines = match[1], [line]
        elif line.strip():
            lines.append(line)
        elif lines:
            yield "\n".join(lines)
            lines = []
    if fence:
        raise ValueError("Unclosed code fence")
    if lines:
        yield "\n".join(lines)
