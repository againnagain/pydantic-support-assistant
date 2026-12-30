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

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then
run these commands from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The project uses Python 3.12. The lockfile pins the dependency versions.

**Status** · Early development.
