"""Create short, searchable passages while keeping complete sections available by ID."""

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable

from tokenizers import Tokenizer

from .markdown import DIRECTIVE, FENCE, Section, blocks, visible_example
from .sources import REPO

MAX_TOKENS = 512


def split_text(title: str, text: str, tokenizer: Tokenizer, budget=MAX_TOKENS):
    """Count the actual title, separator and special tokens. Never truncate silently."""
    for body, partial, _ in _split(title, text, tokenizer, budget, []):
        yield body, partial


def _split(title: str, text: str, tokenizer: Tokenizer, budget: int, example_urls: list[str]):
    """Keep source URLs attached to their Python example, including each partial block."""

    def size(body):
        return len(tokenizer.encode(title + "\n\n" + body).ids)

    current = ""
    current_urls = []
    examples = iter(example_urls)
    previous = ""
    for block in blocks(text):
        code = FENCE.match(block)
        # make_sections verifies that these Python fences are in inclusion order.
        urls = [next(examples)] if example_urls and block.startswith("```python\n") else []
        candidate = (current + "\n\n" + block).strip()
        if size(candidate) <= budget:
            current = candidate
            current_urls.extend(urls)
            previous = block
            continue
        lead = ""
        if current:
            # Carry the immediate explanation along if a new example starts a passage.
            if code and not FENCE.match(previous) and size(previous) < budget // 3:
                lead = previous + "\n\n"
            yield current, False, current_urls
            current = ""
            current_urls = []
        if size(block) <= budget:
            current = lead + block if size(lead + block) <= budget else block
            current_urls = urls
            previous = block
            continue

        # Repeat the table header or code fences rather than losing column meanings
        # or leaving an unclosed example in the next retrieval result.
        lines = block.splitlines()
        prefix, suffix = "", ""
        if code:
            prefix = lines.pop(0) + "\n"
            suffix = "\n" + lines.pop()
            if lead and all(size(lead + prefix + line + suffix) <= budget for line in lines):
                prefix = lead + prefix
        elif len(lines) > 2 and "|" in lines[0] and re.fullmatch(r"[ |:\-]+", lines[1]):
            prefix = "\n".join(lines[:2]) + "\n"
            lines = lines[2:]
        buf = []
        for line in lines:
            if size(prefix + "\n".join([*buf, line]) + suffix) > budget:
                if not buf or size(prefix + line + suffix) > budget:
                    raise ValueError(f"Single line exceeds budget in {title}")
                yield prefix + "\n".join(buf) + suffix, bool(code), urls
                buf = []
            buf.append(line)
        if buf:
            yield prefix + "\n".join(buf) + suffix, bool(code), urls
        else:
            raise ValueError(f"No content fits the token budget in {title}")
    if current:
        yield current, False, current_urls


def make_sections(
    major: str, release: str, sha: str, files: dict[str, str], sections: Iterable[Section]
):
    """Attach a release and validate citations against the exact files used for parsing."""
    base = f"https://github.com/{REPO}/blob/{sha}/"
    line_counts = {}
    for section in sections:
        if section.path not in line_counts:
            line_counts[section.path] = len(files[section.path].splitlines())
        if not 1 <= section.start <= section.end <= line_counts[section.path]:
            raise ValueError(f"Invalid line range: {section.heading}")
        if not section.text.strip() or not section.heading.strip():
            raise ValueError(f"Empty section: {section.path}")
        examples = []
        for block in blocks(section.text):
            if section.examples and block.startswith("```python\n"):
                examples.append("\n".join(block.splitlines()[1:-1]).rstrip())
            if not FENCE.match(block) and any(DIRECTIVE.search(s) for s in block.splitlines()):
                raise ValueError(f"Unresolved directive in {section.heading}")
        if examples != [visible_example(files[name]) for name in section.examples]:
            raise ValueError(f"Example sources do not match Python fences in {section.heading}")
        loc = f"{section.path}#L{section.start}-L{section.end}"
        link = loc.replace(".md#", ".md?plain=1#")
        key = f"{sha}|{loc}|{section.heading}".encode()
        yield {
            "section_id": major + "-" + hashlib.sha256(key).hexdigest()[:20],
            "version": major,
            "release": release,
            "commit_sha": sha,
            "path": section.path,
            "heading": section.heading,
            "line_start": section.start,
            "line_end": section.end,
            "source_url": base + link,
            "example_urls": [base + name for name in section.examples],
            "error_code": section.error_code,
            "text": section.text,
        }


def make_passages(sections, tokenizer):
    """Passage IDs identify positions in a snapshot. They do not hash the passage text."""
    for section in sections:
        heading = section["heading"]
        if section["error_code"] and section["error_code"] not in heading:
            heading += f" ({section['error_code']})"
        title = f"Pydantic {section['version']} | {heading}"
        pieces = _split(title, section["text"], tokenizer, MAX_TOKENS, section["example_urls"])
        for idx, (body, partial, urls) in enumerate(pieces, 1):
            text = title + "\n\n" + body
            count = len(tokenizer.encode(text).ids)
            if count > MAX_TOKENS or not body.strip():
                raise ValueError(f"Invalid passage in {title}")
            yield {
                **section,
                "example_urls": urls,
                "passage_id": f"{section['section_id']}-{idx:03d}",
                "ordinal": idx,
                "text": text,
                "tokens": count,
                "partial_code": partial,
            }


def error_index(sections):
    """Preserve the reference and any more specific causes for each version and code."""
    codes = defaultdict(list)
    for row in sections:
        if row["error_code"]:
            codes[row["version"], row["error_code"]].append(row["section_id"])
    return [
        {"version": v, "code": code, "section_ids": ids}
        for (v, code), ids in sorted(codes.items())
    ]
