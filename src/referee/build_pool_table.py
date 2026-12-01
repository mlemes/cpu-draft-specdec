#!/usr/bin/env python3
"""Build the sealed-pool parquet table from teacher-scored eval JSONL files.

Usage::

    python src/referee/build_pool_table.py --teacher DIR --out FILE.parquet

``DIR/eval_*.jsonl`` files are read in file-name order.  Every JSON line is a row
with at least ``id``, ``domain``, ``prompt_tokens`` and ``gen_tokens`` (the shape
written by ``src/data/gen_eval_set.py``).  The output has five columns:

    prompt_id, domain, prompt_tokens, gen_input, gen_tokens

The last three hold space-separated integer token ids.  ``gen_input`` equals
``gen_tokens``: the predictor is teacher-forced on the continuation, so the same
ids are its input and the evaluator's label.  Row order is file order, then line
order within each file.

Only pyarrow is needed here; torch is never imported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

COLUMNS = ("prompt_id", "domain", "prompt_tokens", "gen_input", "gen_tokens")


def _join_ids(values: object, field: str) -> str:
    """Render a list of token ids as one space-separated string."""
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{field} must be a list of integers")
    parts: list[str] = []
    for value in values:
        # Integral values only: a fractional id must not be truncated silently.
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field} must be a list of integers")
        parts.append(str(value))
    return " ".join(parts)


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    """Read every non-blank JSON line of ``paths``, preserving order."""
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{path.name}: each line must be a JSON object")
                gen = _join_ids(record["gen_tokens"], "gen_tokens")
                # The label is the teacher's top-1 id per position, the target eval_alpha scores
                # against (top_ids[:, 0]); it equals the generated token except for rare ties.
                # The generated tokens stay the teacher-forcing input.
                top_ids = record.get("top_ids")
                if top_ids is not None:
                    if not isinstance(top_ids, list) or len(top_ids) != len(record["gen_tokens"]):
                        raise ValueError(f"{path.name}: top_ids must have one row per generated token")
                    label = _join_ids([row[0] for row in top_ids], "top_ids")
                else:
                    label = gen
                rows.append(
                    {
                        "prompt_id": str(record["id"]),
                        "domain": str(record["domain"]),
                        "prompt_tokens": _join_ids(record["prompt_tokens"], "prompt_tokens"),
                        "gen_input": gen,
                        "gen_tokens": label,
                    }
                )
    return rows


def write_table(out: Path, rows: list[dict[str, str]]) -> None:
    """Write ``rows`` as a string-typed parquet table, creating the parent dir."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "prompt_id": pa.array([row["prompt_id"] for row in rows], type=pa.string()),
            "domain": pa.array([row["domain"] for row in rows], type=pa.string()),
            "prompt_tokens": pa.array(
                [row["prompt_tokens"] for row in rows], type=pa.string()
            ),
            "gen_input": pa.array([row["gen_input"] for row in rows], type=pa.string()),
            "gen_tokens": pa.array([row["gen_tokens"] for row in rows], type=pa.string()),
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", type=Path, required=True,
                        help="directory containing eval_*.jsonl files")
    parser.add_argument("--out", type=Path, required=True, help="output .parquet file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out: Path = args.out
    if out.exists():
        print(f"error: output already exists: {out}", file=sys.stderr)
        return 2

    teacher: Path = args.teacher
    paths = (
        sorted(teacher.glob("eval_*.jsonl"), key=lambda path: path.name)
        if teacher.is_dir()
        else []
    )
    if not paths:
        print(f"error: no eval_*.jsonl files found in {teacher}", file=sys.stderr)
        return 2

    try:
        rows = read_rows(paths)
        write_table(out, rows)
    except Exception as exc:  # malformed input or unwritable output
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
