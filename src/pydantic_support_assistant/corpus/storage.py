"""Keep the canonical dataset in JSONL. SQLite is a local, rebuildable projection."""

import hashlib
import json
from pathlib import Path

from sqlalchemy import (
    JSON,
    URL,
    Boolean,
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    create_engine,
)

metadata = MetaData()
section_table = Table(
    "sections",
    metadata,
    Column("section_id", String, primary_key=True),
    Column("version", String, nullable=False),
    Column("release", String, nullable=False),
    Column("commit_sha", String, nullable=False),
    Column("path", String, nullable=False),
    Column("heading", String, nullable=False),
    Column("line_start", Integer, nullable=False),
    Column("line_end", Integer, nullable=False),
    Column("source_url", String, nullable=False),
    Column("example_urls", JSON, nullable=False),
    Column("error_code", String),
    Column("text", String, nullable=False),
    CheckConstraint("line_start > 0 AND line_end >= line_start"),
    Index("ix_version_code", "version", "error_code"),
)
passage_table = Table(
    "passages",
    metadata,
    Column("passage_id", String, primary_key=True),
    Column("section_id", ForeignKey("sections.section_id"), nullable=False),
    Column("ordinal", Integer, nullable=False),
    Column("text", String, nullable=False),
    Column("tokens", Integer, nullable=False),
    Column("partial_code", Boolean, nullable=False),
    Column("example_urls", JSON, nullable=False),
    CheckConstraint("ordinal > 0 AND tokens > 0"),
    UniqueConstraint("section_id", "ordinal"),
)


def save_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_sqlite(path: Path, sections, passages):
    """Build a new SQLite projection and check both structure and references."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"SQLite output already exists: {path}")
    engine = create_engine(URL.create("sqlite", database=str(path)))
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            metadata.create_all(conn)
            conn.execute(section_table.insert(), sections)
            keys = passage_table.columns.keys()
            conn.execute(
                passage_table.insert(), [{k: row[k] for k in keys} for row in passages]
            )
            if conn.exec_driver_sql("PRAGMA integrity_check").scalar_one() != "ok":
                raise ValueError("Invalid SQLite database")
            if conn.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
                raise ValueError("Unresolved SQLite foreign key")
    finally:
        engine.dispose()


def snapshot_hashes(folder: Path) -> dict[str, str]:
    """Hash the generated files in a stable order, excluding the manifest itself."""
    hashes = {}
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise FileExistsError(f"Unmanaged item in dataset directory: {path}")
        if path.name != "manifest.json":
            with path.open("rb") as handle:
                hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def _verified_files(folder: Path) -> set[str]:
    hashes = snapshot_hashes(folder)
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError) as exc:
        raise FileExistsError(f"Unmanaged dataset directory: {folder}") from exc
    if not hashes or not isinstance(manifest, dict) or manifest.get("sha256") != hashes:
        raise FileExistsError(f"Unmanaged or modified dataset files in {folder}")
    return {*hashes, "manifest.json"}


def publish_snapshot(stage: Path, destination: Path) -> None:
    """Replace an offline snapshot with a single writer. Roll back a failed second rename.

    Readers can briefly see a missing directory, but never a mixed set of files.
    A backup left after process termination must be inspected before another build.
    """
    backup = destination.with_name(f".{destination.name}.previous")
    if stage.is_symlink() or stage.is_junction() or not stage.is_dir():
        raise FileExistsError(f"Invalid staging directory: {stage}")
    if destination.is_symlink() or destination.is_junction():
        raise FileExistsError(f"Dataset destination must be a real directory: {destination}")
    if backup.exists() or backup.is_symlink() or backup.is_junction():
        raise FileExistsError(f"Check the previous dataset before rebuilding: {backup}")
    managed = _verified_files(stage)
    if not destination.exists():
        stage.replace(destination)
        return

    previous = _verified_files(destination) if any(destination.iterdir()) else set()
    if not previous <= managed:
        raise FileExistsError(f"Unmanaged files in dataset directory: {destination}")

    destination.rename(backup)
    try:
        stage.replace(destination)
    except BaseException:
        backup.rename(destination)
        raise
    try:
        for name in sorted(previous):
            (backup / name).unlink()
        backup.rmdir()
    except OSError as exc:
        raise OSError(f"New dataset published. Check the remaining backup at {backup}") from exc
