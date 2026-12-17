"""Freshness and leakage guard for train/evaluation prompt splits."""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from urllib.parse import urlsplit

_REQUIRED = ("id", "domain", "group", "published", "source", "evidence", "prompt", "material")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold()
    out: list[str] = []
    in_sep = False
    for ch in text:
        if ch.isalnum():
            out.append(ch)
            in_sep = False
        elif not in_sep:
            out.append(" ")
            in_sep = True
    return "".join(out).strip()


def _parse_date(value, label: str) -> date:
    if not isinstance(value, str) or _DATE_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a canonical YYYY-MM-DD date, got {value!r}")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label} is not a calendar date: {value!r}") from None
    if parsed.isoformat() != value:
        raise ValueError(f"{label} must be canonical YYYY-MM-DD, got {value!r}")
    return parsed


def _validate_source(value: str, label: str) -> None:
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{label} must be an absolute https URL with hostname")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        parts.port
    except ValueError:
        raise ValueError(f"{label} must be an absolute https URL with hostname") from None
    if parts.scheme != "https" or not parts.netloc or not host:
        raise ValueError(f"{label} must be an absolute https URL with hostname")


def _short(value: str, limit: int = 72) -> str:
    if len(value) <= limit:
        return repr(value)
    return repr(value[: limit - 3] + "...")


def _validate_rows(rows, split: str, cutoff: date, as_of: date) -> list[dict]:
    out: list[dict] = []
    for idx, row in enumerate(rows):
        base = f"{split}[{idx}]"
        if not isinstance(row, dict):
            raise ValueError(f"{base}: row must be a dict")
        for field in _REQUIRED:
            if field not in row:
                raise ValueError(f"{base}: missing required field {field!r}")
            value = row[field]
            if not isinstance(value, str):
                raise ValueError(f"{base}: field {field!r} must be a string")
            if value == "":
                raise ValueError(f"{base}: field {field!r} must be nonempty")

        where = f"{base} (id={row['id']!r})"
        norms: dict[str, str] = {}
        for field in ("id", "domain", "group", "evidence", "prompt", "material"):
            norm = _normalize(row[field])
            if not norm:
                raise ValueError(f"{where}: field {field!r} is empty after normalization")
            norms[field] = norm

        _validate_source(row["source"], f"{where}: source")
        published = _parse_date(row["published"], f"{where}: published")
        if not (cutoff < published <= as_of):
            raise ValueError(
                f"{where}: published {row['published']!r} must satisfy cutoff < published <= as_of"
            )

        if "content" in row:
            if not isinstance(row["content"], str) or not _normalize(row["content"]):
                raise ValueError(f"{where}: invalid generated response")
            norms["content"] = _normalize(row["content"])

        if split == "train" and "text" in row:
            value = row["text"]
            if not isinstance(value, str) or value == "":
                raise ValueError(f"{where}: optional text must be a nonempty string")
            text_norm = _normalize(value)
            if not text_norm:
                raise ValueError(f"{where}: optional text is empty after normalization")
            norms["text"] = text_norm

        out.append({"raw": row, "norm": norms, "where": where})
    return out


def _shingles(tokens: list[str]) -> frozenset[tuple[str, ...]]:
    return frozenset(tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4))


def validate_splits(train, evaluation, *, cutoff, as_of) -> None:
    """Reject invalid, stale, duplicated or leaked train/evaluation splits."""
    if not isinstance(train, (list, tuple)):
        raise ValueError("train must be a list of dicts")
    if not isinstance(evaluation, (list, tuple)):
        raise ValueError("evaluation must be a list of dicts")
    if not train:
        raise ValueError("train split must be nonempty")
    if not evaluation:
        raise ValueError("evaluation split must be nonempty")

    cutoff_date = _parse_date(cutoff, "cutoff")
    as_of_date = _parse_date(as_of, "as_of")
    if cutoff_date >= as_of_date:
        raise ValueError("cutoff must be earlier than as_of")

    train_rows = _validate_rows(train, "train", cutoff_date, as_of_date)
    eval_rows = _validate_rows(evaluation, "evaluation", cutoff_date, as_of_date)

    # Global ID uniqueness across both splits.
    seen_ids: dict[str, str] = {}
    for rec in train_rows + eval_rows:
        key = rec["raw"]["id"]
        if key in seen_ids:
            raise ValueError(
                f"duplicate id {rec['raw']['id']!r} at {seen_ids[key]} and {rec['where']}"
            )
        seen_ids[key] = rec["where"]

    # Both splits must cover the same set of raw domain names.
    train_domains = {rec["raw"]["domain"] for rec in train_rows}
    eval_domains = {rec["raw"]["domain"] for rec in eval_rows}
    if train_domains != eval_domains:
        only_train = sorted(train_domains - eval_domains)
        only_eval = sorted(eval_domains - train_domains)
        raise ValueError(
            f"domain sets differ: only in train={only_train}, only in evaluation={only_eval}"
        )

    # Shared identifiers or normalized content across splits, regardless of domain.
    for field in ("group", "source", "prompt", "material"):
        view = "raw" if field in ("group", "source") else "norm"
        train_map: dict[str, dict] = {}
        for rec in train_rows:
            train_map.setdefault(rec[view][field], rec)
        for rec in eval_rows:
            key = rec[view][field]
            if key in train_map:
                other = train_map[key]
                raise ValueError(
                    f"shared {field} between {other['where']} and {rec['where']}: {_short(key)}"
                )

    # Complete evaluation prompt/material inside any train prompt/material/text,
    # matched on normalized token boundaries.
    train_haystacks: list[tuple[str, str]] = []
    for rec in train_rows:
        for field in ("prompt", "material", "text", "content"):
            value = rec["norm"].get(field)
            if value:
                train_haystacks.append((f"{rec['where']}.{field}", f" {value} "))
    for rec in eval_rows:
        for field in ("prompt", "material", "content"):
            if field not in rec["norm"]:
                continue
            needle = f" {rec['norm'][field]} "
            for hay_label, haystack in train_haystacks:
                if needle in haystack:
                    raise ValueError(
                        f"evaluation {field} from {rec['where']} occurs inside train {hay_label}"
                    )

    # Material-only near-duplicate check. Prompts may be short and shared.
    train_mats: list[tuple[dict, frozenset[tuple[str, ...]]]] = []
    by_shingle: dict[tuple[str, ...], list[int]] = {}
    for rec in train_rows:
        tokens = rec["norm"]["material"].split()
        if len(tokens) < 5:
            continue
        shingles = _shingles(tokens)
        mat_idx = len(train_mats)
        train_mats.append((rec, shingles))
        for shingle in shingles:
            by_shingle.setdefault(shingle, []).append(mat_idx)

    for eval_rec in eval_rows:
        tokens = eval_rec["norm"]["material"].split()
        if len(tokens) < 5:
            continue
        eval_shingles = _shingles(tokens)
        candidate_indices: set[int] = set()
        for shingle in eval_shingles:
            candidate_indices.update(by_shingle.get(shingle, ()))
        for mat_idx in candidate_indices:
            train_rec, train_shingles = train_mats[mat_idx]
            inter = len(eval_shingles & train_shingles)
            if inter == 0:
                continue
            union = len(eval_shingles) + len(train_shingles) - inter
            if 10 * inter >= 7 * union:
                raise ValueError(
                    f"near-duplicate material between {train_rec['where']} and "
                    f"{eval_rec['where']} (5-shingle Jaccard {inter / union:.3f})"
                )
