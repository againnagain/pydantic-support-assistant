# Pydantic Support Assistant

A local assistant for Python developers working with Pydantic v1 and v2.
The goal is to answer questions, explain validation errors, and cite
the documentation for the relevant version.

## Design

The model can request an error-code lookup or a search over documentation.
Python validates each request, runs the selected tool, and resolves citations
from the retrieved passages.

The evaluation will compare BM25 and dense retrieval on the same questions.
Tool selection and answer correctness will be measured separately.

**Status** · Early development.
