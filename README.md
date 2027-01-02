# Pydantic Support Assistant

A local assistant for Python developers working with Pydantic v1 and v2.
The goal is to answer questions, explain validation errors, and cite
the documentation for the relevant version.

## Design

The planned chat loop lets the model request an error-code lookup or a search
over documentation. Python will validate the request, run the selected tool,
and resolve citations from the retrieved passages.

The evaluation will compare BM25 and dense retrieval on the same questions.
Tool selection and answer correctness will be measured separately.

## Current scope

The [input schemas](src/pydantic_support_assistant/tool_args.py) validate
arguments for two planned tools.

| Tool | Required argument | Example |
| --- | --- | --- |
| `lookup_error` | `code` | `{"code": "int_parsing", "version": "v2"}` |
| `search_docs` | `query` | `{"query": "How do I reject unknown keys?"}` |

Both tools accept an optional API version (`v1` or `v2`). Omitting it leaves
the version unknown. The schemas reject unexpected arguments.

## Build the support corpus

Run from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The first build downloads two pinned Pydantic archives and a tokenizer.

```sh
uv sync --locked
uv run --locked python -m pydantic_support_assistant.corpus
```

The builder writes 1,044 source sections, 1,285 search passages and 296
versioned error entries to `data/dataset/`. It also validates 40 English
[evaluation questions](eval/questions.jsonl) and keeps the answer keys
separate from the search passages.

Once the cache is populated, the following command rebuilds the dataset offline.

```sh
uv run --locked --offline python -m pydantic_support_assistant.corpus --offline
```

See the [dataset guide](docs/dataset.md) for coverage, citations, SQL
examples and how to recover from an interrupted rebuild.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then
run these commands from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

The project uses Python 3.12. The lockfile pins the dependency versions.
These checks run without a model server, GPU, or API credentials.

**Status** · Early development.
