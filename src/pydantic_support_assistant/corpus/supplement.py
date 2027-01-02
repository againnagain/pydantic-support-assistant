"""Static extraction for documentation generated from Python and TOML at site build time."""

import ast
import json
import tomllib
from collections import defaultdict
from itertools import pairwise
from textwrap import dedent

from .markdown import FENCE, Section, blocks, clean_line

CORE = "pydantic-core/python/pydantic_core/"
ERRORS = "pydantic/errors.py"


def _record(audit, path, line, kind, detail):
    if audit is not None:
        audit.append({"path": path, "line": line, "kind": kind, "detail": detail})


def v1_errors(files):
    # Mirrors _get_exc_type in this version's pydantic/error_wrappers.py.
    kinds = {"PydanticTypeError": "type_error", "PydanticValueError": "value_error"}
    for cls in ast.parse(files[ERRORS]).body:
        if not isinstance(cls, ast.ClassDef) or not cls.bases:
            continue
        kind = kinds.get(ast.unparse(cls.bases[0]))
        if not kind:
            continue
        kinds[cls.name] = kind
        if cls.name.startswith("_") or cls.name == "UrlError":  # shared bases
            continue
        values = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in cls.body
            if isinstance(n, ast.Assign)
        }
        suffix = values.get("code", cls.name.replace("Error", "").lower())
        code = f"{kind}.{suffix}"
        message = values.get("msg_template")
        if not message:
            # Some messages depend on the runtime context (e.g. legal enum values).
            message = next(
                ast.unparse(n)
                for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name == "__str__"
            )
            message = f"```python\n{message}\n```"
        yield Section(
            ERRORS,
            f"Validation errors > {code}",
            cls.lineno,
            cls.end_lineno,
            f"{cls.name} ({code})\n\n{message}",
            code,
        )

    path = "pydantic/error_wrappers.py"
    fn = next(
        n
        for n in ast.parse(files[path]).body
        if isinstance(n, ast.FunctionDef) and n.name == "_get_exc_type"
    )
    for name, code in (
        ("ValueError", "value_error"),
        ("TypeError", "type_error"),
        ("AssertionError", "assertion_error"),
    ):
        yield Section(
            path,
            f"Validation errors > {code}",
            fn.lineno,
            fn.end_lineno,
            f"{name} raised during validation maps to `{code}`.",
            code,
        )


def v2_errors(files, sections):
    # The validation reference is one entry short of the core API in 2.14.4.
    path = "pydantic-core/src/errors/types.rs"
    line, source = next(
        (i, s)
        for i, s in enumerate(files[path].splitlines(), 1)
        if "Self::TimezoneOffset { .. } =>" in s
    )
    code = "timezone_offset"
    sections.append(
        Section(path, f"Validation Errors > {code}", line, line, source.split('"')[1], code)
    )
    for path, key, group in [
        (ERRORS, "PydanticErrorCodes", "Usage Errors"),
        (CORE + "core_schema.py", "ErrorType", "Validation Errors"),
    ]:
        node = next(
            n
            for n in ast.parse(files[path]).body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            and ast.unparse(n).startswith((key + " =", key + ":"))
        )
        # A single Literal argument is a string in the AST, multiple arguments form a tuple.
        values = ast.literal_eval(node.value.slice)
        declared = {values} if isinstance(values, str) else set(values)
        found = {s.error_code for s in sections if s.error_code and s.heading.startswith(group)}
        if declared != found:
            raise ValueError(f"{key} differs from the corpus: {declared ^ found}")


def _custom_message(call):
    """Get only declarations in the library. Never evaluate dynamic user code."""
    kwargs = {item.arg: item.value for item in call.keywords}
    if ast.unparse(call.func).split(".")[-1] == "PydanticCustomError" and len(call.args) >= 2:
        key, message = call.args[:2]
    else:
        key = kwargs.get("custom_error_type")
        message = kwargs.get("custom_error_message")
    if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
        return None
    if isinstance(message, ast.Constant) and isinstance(message.value, str):
        return key.value, message.value
    if isinstance(message, ast.JoinedStr):
        return key.value, f"Message template: `{ast.unparse(message)}`"
    raise ValueError(f"Unknown message for {key.value} at line {call.lineno}")


def library_errors(files, *, audit=None):
    """Keep each distinct (code, message) from bundled validators, including known codes."""
    seen = {}
    for path, source in sorted(files.items()):
        if not path.startswith("pydantic/") or path.startswith("pydantic/v1/"):
            continue
        if not path.endswith(".py") or not any(
            term in source for term in ("PydanticCustomError", "custom_error_type")
        ):
            continue
        tree = ast.parse(source)
        calls = (n for n in ast.walk(tree) if isinstance(n, ast.Call))
        for call in sorted(calls, key=lambda n: n.lineno):
            pair = _custom_message(call)
            if pair is None:
                continue
            code, message = pair
            if pair in seen:
                detail = f"{code} at L{call.lineno}-L{call.end_lineno} repeats {seen[pair]}"
                _record(audit, path, call.lineno, "duplicate_error_source", detail)
                continue
            seen[pair] = f"{path}#L{call.lineno}-L{call.end_lineno}"
            yield Section(
                path,
                f"Library validators > {code}",
                call.lineno,
                call.end_lineno,
                message,
                code,
            )


def legacy_errors(files, major):
    """Known stdlib failures that escape v1 validation and v2's legacy parse_raw."""
    path = "pydantic/main.py"
    fn = next(
        n
        for n in ast.walk(ast.parse(files[path]))
        if isinstance(n, ast.FunctionDef) and n.name == "parse_raw"
    )
    cases = {
        "value_error.jsondecode": "The JSON decoder raised JSONDecodeError on invalid JSON.",
        "value_error.unicodedecode": "UnicodeDecodeError occurred while decoding input bytes.",
    }
    method = "BaseModel.parse_raw"
    if major == "v2":
        method += " (deprecated in v2)"
        cases.update(
            value_error="Other ValueError from the input parser.",
            type_error="TypeError from the input parser, e.g. an invalid input type.",
        )
    for code, message in cases.items():
        yield Section(path, f"{method} > {code}", fn.lineno, fn.end_lineno, message, code)

    if major == "v1":
        # _get_exc_type derives codes from the lowercased exception class name.
        for path, statement, code, reason in (
            (
                "pydantic/validators.py",
                "return v.decode()",
                "unicodedecode",
                "UnicodeDecodeError while decoding bytes to a string using UTF-8.",
            ),
            (
                "pydantic/validators.py",
                "return v.encode()",
                "unicodeencode",
                "UnicodeEncodeError while encoding a string to bytes using UTF-8.",
            ),
            (
                "pydantic/networks.py",
                "host = host.encode('idna')",
                "unicode",
                "UnicodeError during IDNA encoding of an international domain name.",
            ),
        ):
            line = next(i for i, s in enumerate(files[path].splitlines(), 1) if statement in s)
            key = f"value_error.{code}"
            yield Section(path, f"Validation errors > {key}", line, line, reason, key)


def docstrings(files):
    """Read ConfigDict option docs and the MISSING sentinel without importing either."""
    for path in ("pydantic/config.py", CORE + "__init__.py"):
        body = ast.parse(files[path]).body
        if path.endswith("config.py"):
            body = next(
                n.body for n in body if isinstance(n, ast.ClassDef) and n.name == "ConfigDict"
            )
        for field, doc in pairwise(body):
            if not isinstance(doc, ast.Expr) or not isinstance(doc.value, ast.Constant):
                continue
            if isinstance(field, ast.AnnAssign):
                heading = f"ConfigDict > {field.target.id}"
            elif isinstance(field, ast.Assign) and ast.unparse(field.targets[0]) == "MISSING":
                heading = "Types > MISSING sentinel"
            else:
                continue
            text = "\n\n".join(
                block if FENCE.match(block) else "\n".join(map(clean_line, block.splitlines()))
                for block in blocks(dedent(doc.value.value).strip())
            )
            yield Section(path, heading, field.lineno, doc.end_lineno, text.strip())


def conversions(files):
    path = "docs/plugins/conversion_table.py"
    table = next(
        n.value
        for n in ast.parse(files[path]).body
        if isinstance(n, ast.AnnAssign) and n.target.id == "table_rows"
    )
    groups = defaultdict(list)
    for row in table.elts:
        target, source = (ast.unparse(arg).strip("'") for arg in row.args)
        flags = {kw.arg: ast.literal_eval(kw.value) for kw in row.keywords}
        modes = "/".join(m for m in ("Python", "JSON") if flags.get(m.lower() + "_input"))
        condition = flags.get("condition", "")
        if source == "-":
            text = f"- {modes} input for {target}: {condition}"
        else:
            strict = "strict and lax" if flags.get("strict") else "lax"
            text = f"- {source} to {target} ({modes}, {strict}). {condition}"
        groups[target].append((row, text.strip()))
    for target, entries in groups.items():
        yield Section(
            path,
            f"Conversion table > {target}",
            entries[0][0].lineno,
            entries[-1][0].end_lineno,
            "\n".join(t for _, t in entries),
        )


def schema_mappings(files, major, audit=None):
    # The same generated table is stored as tuples in v1 and TOML records in v2.
    if major == "v1":
        path = "docs/build/schema_mapping.py"
        rows = next(
            n.value.elts
            for n in ast.parse(files[path]).body
            if isinstance(n, ast.AnnAssign) and n.target.id == "table"
        )
        for row in rows:
            yield mapping(path, row.lineno, row.end_lineno, *ast.literal_eval(row))
    else:
        path = "docs/plugins/schema_mappings.toml"
        data = tomllib.loads(files[path])
        starts = [
            i
            for i, line in enumerate(files[path].splitlines(), 1)
            if line.startswith("[") and ".additional" not in line
        ]
        ends = [n - 1 for n in starts[1:]] + [len(files[path].splitlines())]
        for start, end, row in zip(starts, ends, data.values(), strict=True):
            # The pinned TOML still lists removed v1 classes and a number-only
            # condecimal schema. Keep the migration guide as the source of truth.
            name = row["py_type"]
            if name.startswith(("Constrained", "condecimal(")) or name == "Color":
                _record(audit, path, start, "outdated_v2_mapping", name)
                continue
            yield mapping(path, start, end, **row)


def mapping(path, start, end, py_type, json_type, additional, defined_in, notes):
    keyword = "keyword" if json_type in {"anyOf", "enum"} else "type"
    extra = (
        json.dumps(additional, ensure_ascii=False)
        if isinstance(additional, dict)
        else additional
    )
    text = f"Python {py_type} maps to JSON Schema {keyword} {json_type}. {extra} {notes}"
    return Section(
        path,
        f"JSON Schema mappings > {py_type}",
        start,
        end,
        f"{text.strip()}\nDefined in {defined_in}.",
    )


def supplement(major, files, sections, audit=None):
    sections.extend(schema_mappings(files, major, audit))
    if major == "v1":
        sections.extend(v1_errors(files))
    else:
        sections.extend(docstrings(files))
        sections.extend(conversions(files))
        v2_errors(files, sections)
        sections.extend(library_errors(files, audit=audit))
    sections.extend(legacy_errors(files, major))
