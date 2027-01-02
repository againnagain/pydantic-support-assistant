"""Read immutable GitHub releases as data. No repository code is imported or run."""

import zlib
from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

from tokenizers import Tokenizer

REVISIONS = {
    "1.10.27": "63bb6f491de4de90d1caee8a6bc58294c7f6fbef",
    "2.14.4": "1642a816171707dd8c58da6fff8061a59348402c",
}
# Digest relative names and uncompressed contents, independent of ZIP metadata and ordering.
SOURCE_HASHES = {
    REVISIONS["1.10.27"]: "c8e8183f796ecf6b921164d7ee64b5eb2839c92596bb3ea67850b3c302db0922",
    REVISIONS["2.14.4"]: "67b357b3e02b37d49305642e2c196f8b5378346c8bb989edf2f42cbf6218229d",
}
TOKENIZER_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
TOKENIZER_HASH = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
REPO = "pydantic/pydantic"


def _load[T](path: Path, url: str, offline: bool, decode: Callable[[bytes], T]) -> T:
    """Validate cached and fresh inputs before use. Only publish a verified download."""
    if path.is_file():
        try:
            return decode(path.read_bytes())
        except (BadZipFile, ValueError, zlib.error):
            if offline:
                raise
    elif offline:
        raise FileNotFoundError(f"Missing cached source: {path}")
    request = Request(url, headers={"User-Agent": "pydantic-support-assistant"})
    with urlopen(request, timeout=60) as response:
        data = response.read(32_000_001)
    if len(data) > 32_000_000:
        raise ValueError(f"Unexpected file size: {url}")
    result = decode(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        temp.write_bytes(data)
        temp.replace(path)
    return result


def get_tokenizer(cache: Path, offline: bool) -> Tokenizer:
    path = cache / "bge-tokenizer.json"
    url = (
        f"https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/{TOKENIZER_REV}/tokenizer.json"
    )

    def decode(data: bytes) -> Tokenizer:
        if sha256(data).hexdigest() != TOKENIZER_HASH:
            raise ValueError(f"Incorrect tokenizer checksum: {path}")
        tokenizer = Tokenizer.from_buffer(data)
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer

    return _load(path, url, offline, decode)


def get_sources(cache: Path, revision: str, offline: bool) -> dict[str, str]:
    """Read UTF-8 inputs only when both the revision and file inventory match."""
    path = cache / f"{revision}.zip"
    url = f"https://api.github.com/repos/{REPO}/zipball/{revision}"

    def decode(data: bytes) -> dict[str, str]:
        files = {}
        checksum = sha256()
        with ZipFile(BytesIO(data)) as archive:
            if archive.comment != revision.encode():
                raise ValueError(f"GitHub archive revision mismatch: {path}")
            for key in sorted(archive.namelist()):
                if not key.endswith((".md", ".py", ".toml", ".rs", "/LICENSE")):
                    continue
                name = key.partition("/")[2]
                content = archive.read(key)
                checksum.update(name.encode() + b"\0" + sha256(content).digest())
                files[name] = content.decode("utf-8-sig")
        if checksum.hexdigest() != SOURCE_HASHES.get(revision):
            raise ValueError(f"Source inventory mismatch: {path}")
        return files

    return _load(path, url, offline, decode)


def markdown_paths(files: dict[str, str]) -> list[str]:
    groups = (
        "docs/usage/",
        "docs/concepts/",
        "docs/errors/",
        "docs/examples/",
        "docs/internals/",
    )
    pages = {
        "docs/migration.md",
        "docs/api/standard_library_types.md",
        "docs/install.md",
        "docs/version-policy.md",
    }
    return sorted(
        k for k in files if k.endswith(".md") and (k.startswith(groups) or k in pages)
    )
