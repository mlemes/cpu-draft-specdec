"""Pure-stdlib helpers for durable binary files and JSONL recovery."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import tempfile
from typing import BinaryIO, Iterator, TextIO


def sync_file(stream: BinaryIO | TextIO) -> None:
    """Flush a writable binary stream, then fsync its file descriptor."""
    stream.flush()
    os.fsync(stream.fileno())


def sync_dir(path: pathlib.Path) -> None:
    """fsync a directory to make directory-entry changes durable."""
    fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_binary(path: pathlib.Path) -> Iterator[BinaryIO]:
    """Commit a sibling temporary file, then make the directory update durable."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", delete=False) as stream:
        try:
            yield stream
            sync_file(stream)
            stream.close()
            os.replace(stream.name, path)
            sync_dir(path.parent)
        finally:
            pathlib.Path(stream.name).unlink(missing_ok=True)


def _archive_torn(path: pathlib.Path, fragment: bytes) -> None:
    candidate = path.with_name(path.name + ".torn")
    index = 0
    while True:
        try:
            with candidate.open("xb") as out:
                out.write(fragment)
                sync_file(out)
            sync_dir(path.parent)
            return
        except FileExistsError:
            index += 1
            candidate = path.with_name(f"{path.name}.torn.{index}")


def _invalid_number(value: str):
    raise ValueError(f"invalid JSON number: {value}")


def recover_jsonl(path: pathlib.Path) -> list[dict]:
    """Read and validate a JSONL file, recovering only a torn final fragment.

    Missing files return [] without being created. Every LF-terminated record
    must be a non-blank, valid UTF-8 JSON object; any malformed terminated
    record raises ValueError without modifying the file. If the final fragment
    lacks a terminating newline (even if it is valid JSON), it is archived to
    a unique sibling '<name>.torn' (preserving existing archives) and trimmed
    from the file, which is then fsynced.

    Intended for offline recovery with an exclusive writer.
    """
    path = pathlib.Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []

    chunks = data.split(b"\n")
    terminated = chunks[:-1]
    trailing = chunks[-1]

    records: list[dict] = []
    for chunk in terminated:
        if not chunk.strip():
            raise ValueError("blank JSONL record")
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in JSONL record") from exc
        try:
            obj = json.loads(text, parse_constant=_invalid_number)
        except json.JSONDecodeError as exc:
            raise ValueError("malformed JSONL record") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSONL record is not an object")
        records.append(obj)

    if data and trailing != b"":
        # Final fragment lacks a newline; archive before trimming.
        _archive_torn(path, trailing)
        keep = len(data) - len(trailing)
        with open(path, "r+b") as stream:
            stream.truncate(keep)
            sync_file(stream)

    return records
