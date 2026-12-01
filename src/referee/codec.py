"""Encoding of one referee prediction cell.

A cell is ``<contrast_id>|<key>=<ids>;<key>=<ids>;...`` where a key is
``<arm>@<run>`` and ``<ids>`` is a space-separated list of integer token ids.
``encode_row`` and ``decode_row`` are exact inverses for valid inputs.

This module is deliberately tiny and dependency-free.  ``evaluator.py`` has its
own copy of the decoder because it is sealed and runs outside the repository.
"""

from __future__ import annotations

import numbers
import re
from typing import Iterable

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")


def _check_contrast_id(contrast_id: object) -> str:
    if not isinstance(contrast_id, str) or "|" in contrast_id:
        raise ValueError("contrast_id must be a string without '|'")
    return contrast_id


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise ValueError("prediction key must be a string")
    if any(ch in key for ch in "|=;"):
        raise ValueError("prediction key contains a separator")
    if any(ch.isspace() for ch in key):
        raise ValueError("prediction key contains whitespace")
    if key.count("@") != 1:
        raise ValueError("prediction key must be <arm>@<run>")
    arm, run = key.split("@", 1)
    if not arm or not run:
        raise ValueError("prediction key must be <arm>@<run>")
    if not _INT_RE.fullmatch(run):
        raise ValueError("prediction run must be an integer")
    return key


def _encode_ids(ids: Iterable[int]) -> str:
    if isinstance(ids, (str, bytes)):
        raise ValueError("ids must be an iterable of integers")
    try:
        iterator = iter(ids)
    except TypeError:
        raise ValueError("ids must be an iterable of integers") from None
    parts: list[str] = []
    for value in iterator:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError("ids must be integers")
        parts.append(str(int(value)))
    return " ".join(parts)


def encode_row(contrast_id: str, preds: dict[str, list[int]]) -> str:
    """Encode one contrast's predictions into a single prediction-cell string."""
    cid = _check_contrast_id(contrast_id)
    if not isinstance(preds, dict):
        raise ValueError("preds must be a dict")
    items: list[tuple[str, str]] = []
    for key, ids in preds.items():
        checked = _check_key(key)
        items.append((checked, _encode_ids(ids)))
    items.sort(key=lambda item: item[0])
    body = ";".join(f"{key}={ids}" for key, ids in items)
    return f"{cid}|{body}"


def _decode_ids(text: str) -> list[int]:
    if text == "":
        return []
    values: list[int] = []
    for token in text.split():
        if not _INT_RE.fullmatch(token):
            raise ValueError("ids must be integers")
        values.append(int(token))
    return values


def decode_row(cell: str) -> tuple[str, dict[str, list[int]]]:
    """Decode a prediction-cell string produced by :func:`encode_row`."""
    if not isinstance(cell, str):
        raise ValueError("prediction cell must be a string")
    if "|" not in cell:
        raise ValueError("prediction cell is missing '|'")
    contrast_id, body = cell.split("|", 1)
    if "|" in body:
        raise ValueError("prediction cell contains more than one '|'")

    preds: dict[str, list[int]] = {}
    if body == "":
        return contrast_id, preds
    for part in body.split(";"):
        if part == "" or part.count("=") != 1:
            raise ValueError("malformed prediction entry")
        key, ids_text = part.split("=", 1)
        checked = _check_key(key)
        if checked in preds:
            raise ValueError("duplicate prediction key")
        preds[checked] = _decode_ids(ids_text)
    return contrast_id, preds
