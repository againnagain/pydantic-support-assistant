# Pydantic support dataset

The search corpus contains **1,285 passages** from two pinned Pydantic releases. The builder also validates 40 English support questions. Only the corpus should go into a search index.

## Build from the repository root

```sh
uv sync --locked
uv run --locked python -m pydantic_support_assistant.corpus
```

The first run downloads two source archives through the [GitHub REST API](https://docs.github.com/en/rest/repos/contents#download-a-repository-archive-zip) and a tokenizer file. Building this dataset requires no model weights, GPU or API key. The builder reads [eval/questions.jsonl](../eval/questions.jsonl) from the repository root.

To rebuild from the local cache after the first run, disable network access for both uv and the builder.

```sh
uv run --locked --offline python -m pydantic_support_assistant.corpus --offline
```

The cache lives in `data/raw/` and the finished snapshot in `data/dataset/`. Git ignores both. Pass `--data-dir other-folder` to the builder to keep a separate cache and snapshot. A missing or invalid cached input stops an offline build.

## Rebuild and recovery

Run one builder at a time and close readers during a rebuild. The builder writes the new files to a temporary directory alongside the destination. Before replacing a nonempty snapshot it checks the file list and SHA-256 hashes against the previous manifest. An unexpected file or a local edit stops the swap. Keep personal files outside the snapshot and use a new `--data-dir` if needed.

The builder moves the previous directory to `.dataset.previous` and then moves the new directory into place. The destination can be briefly absent. If the second rename fails, the builder attempts to restore the previous directory. A cleanup error after a successful swap leaves the new snapshot active.

If `.dataset.previous` remains after an interruption, inspect both directories and preserve a copy before rebuilding. If the destination is missing and the backup matches its manifest, restore the backup to `dataset/`. If a verified new snapshot is already active, move the leftover backup out of the way. The builder refuses to overwrite a pending backup.

## Snapshot and coverage

| Release | Markdown pages | Sections | Passages | Error codes | Tokens, median / p95 / max | Passages with partial code |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [1.10.27](https://github.com/pydantic/pydantic/tree/63bb6f491de4de90d1caee8a6bc58294c7f6fbef) | 14 | 321 | 376 | 97 | 101 / 490 / 512 | 10 |
| [2.14.4](https://github.com/pydantic/pydantic/tree/1642a816171707dd8c58da6fff8061a59348402c) | 37 | 723 | 909 | 199 | 178 / 500 / 512 | 35 |

The 51 Markdown pages contribute 672 sections. Another 372 come from Python, TOML and Rust sources, bringing the total to 1,044. Coverage includes installation, v1 usage guides, v2 concepts, standard library types, validation and usage errors, migration, examples, internals and the v2 version policy. The corpus excludes generated API stubs, third-party packages, integration guides, blog posts and changelogs.

Each `version` identifies the source release family. A v2 migration passage may discuss v1 behavior. The snapshot only represents the two listed releases, so a question about a specific minor version can require an additional check.

## Extraction and citations

[Source loading](../src/pydantic_support_assistant/corpus/sources.py) checks each ZIP's commit SHA and a SHA-256 digest of the sorted relative paths and uncompressed file contents selected for ingestion. This makes verification independent of ZIP compression or file order. The tokenizer has its own pinned revision and SHA-256 digest.

[Markdown parsing](../src/pydantic_support_assistant/corpus/markdown.py) preserves heading paths, fenced code, inline code and source line ranges. For v1, the builder includes the visible lines of 145 Python examples and records the omission of generated terminal output. It never executes upstream code. In v2 the parser keeps file names and Python version requirements next to the code.

[Static extraction](../src/pydantic_support_assistant/corpus/supplement.py) reads schema mappings, v2 conversion rules, `ConfigDict` option docstrings and the `MISSING` sentinel. Six outdated v2 schema rows are excluded and logged, including removed constrained types and an overly narrow decimal mapping. Generated summaries and message templates point back to their source declarations.

[Passage generation](../src/pydantic_support_assistant/corpus/passages.py) packs paragraphs, tables and code blocks into a 512-token budget that includes the title and special tokens. Oversized blocks split at line boundaries, with table headers and code fences repeated where needed. The 45 passages marked `partial_code` belong to 18 sections. Use `section_id` to retrieve the complete example before presenting it as runnable code.

The GitHub line range in `source_url` covers the parent section. For included v1 examples, `example_urls` identifies the original files represented in that passage. Passage IDs depend on the source revision, section location, heading and chunk order. An ID may stay the same when a parser fix changes the text. Use the checksum of `passages.jsonl` to detect changes and rebuild downstream indexes.

## Exact error lookup

The index contains 296 `(version, code)` pairs and 291 distinct code strings. Five strings occur in both versions. For example, `value_error.jsondecode` can occur in v1 and in the deprecated v2 `BaseModel.parse_raw` method. An error code alone can leave the version ambiguous.

- **v1** combines exception declarations, the exception-to-code rules in `error_wrappers.py` and known JSON and Unicode failures. Multiple exception classes can share a code.
- **v2** checks 112 core validation codes and 49 usage codes against the release's registries. The message for `timezone_offset` comes from [pydantic-core](https://github.com/pydantic/pydantic/blob/1642a816171707dd8c58da6fff8061a59348402c/pydantic-core/src/errors/types.rs#L606) because the validation guide lacks a dedicated section. Static analysis of bundled validators retains 46 distinct code/message pairs, including 35 new codes and specialized messages for `bytes_type` and `value_error`. Legacy `parse_raw` contributes three more unique codes and an additional source for `value_error`.

The index preserves distinct messages for the same code. It cannot enumerate arbitrary application-defined errors, dynamically generated codes or errors from external validators. Some messages contain placeholders that depend on the input.

## Files under `data/dataset/`

| File | Use |
| --- | --- |
| `sections.jsonl` | Full sections, release, revision, heading, source and example URLs, source lines and optional error code |
| `passages.jsonl` | Retrieval inputs. Index `text` as written, including its title. Join on `section_id` for context |
| `errors.jsonl` | Exact matches by version and code with all corresponding section IDs |
| `corpus.sqlite` | SQLAlchemy projection of sections and passages, with an index on `(version, error_code)` |
| `dev.jsonl`, `test.jsonl` | Questions with resolved section IDs and, for search questions, passage IDs |
| `audit.jsonl` | 12 empty or container sections, 8 generated entries, 1 omitted output, 1 external dependency, 6 outdated mappings and 11 duplicate error sources |
| `manifest.json` | Input revisions and digests, counts, token statistics and SHA-256 checksums of the other ten output files |
| `LICENSE-*.txt` | Original upstream license notices |

## Licenses

The builder copies the MIT notices from [Pydantic 1.10.27](https://github.com/pydantic/pydantic/blob/63bb6f491de4de90d1caee8a6bc58294c7f6fbef/LICENSE), [Pydantic 2.14.4](https://github.com/pydantic/pydantic/blob/1642a816171707dd8c58da6fff8061a59348402c/LICENSE) and [pydantic-core](https://github.com/pydantic/pydantic/blob/1642a816171707dd8c58da6fff8061a59348402c/pydantic-core/LICENSE) into the snapshot. Keep these notices with redistributed extracts. The [pinned BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md) lists MIT. The tokenizer stays in the local source cache.

## Evaluation questions

The pilot set covers 27 topics. Three questions link to public GitHub issues that inspired the scenarios. The corpus contains no issue posts or answers. The labels have not been independently adjudicated and may omit useful passages.

| Split | Search | Exact lookup | Clarification |
| --- | ---: | ---: | ---: |
| Development | 5 | 2 | 1 |
| Test | 22 | 8 | 2 |

Only `query` is input to the assistant. In 17 questions the user gives no explicit version. The labels can still identify version-specific evidence. For search questions covering a multi-passage section, text anchors identify the relevant passage bodies so a repeated heading alone cannot count as a hit.

Each question has one expected first action. The builder rejects shared topic labels or target section IDs across splits. Use the development split to tune retrieval and reserve the test split for evaluation. The split checks cannot rule out every semantic overlap between questions.

## Inspect the database

Open `data/dataset/corpus.sqlite`. JSONL is the canonical export. The SQLite tables preserve the per-passage example links and reference their source sections via `section_id`.

```sql
SELECT version, release, heading, text, source_url
FROM sections
WHERE error_code IN ('type_error.integer', 'int_parsing')
ORDER BY version;
```

```sql
SELECT s.version, s.heading, p.ordinal, p.tokens, p.text, s.source_url
FROM passages AS p
JOIN sections AS s USING (section_id)
WHERE s.heading LIKE '%Required, optional, and nullable%'
ORDER BY p.ordinal;
```
