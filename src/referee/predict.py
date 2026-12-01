#!/usr/bin/env python3
"""ml-referee predict command for the b11 contrasts.

Usage::

    python src/referee/predict.py --features F.csv --out O.csv \
        --contrast CID --ckpts MANIFEST.json --self-sha SHA [--device cpu]

``MANIFEST.json`` maps ``<arm>@<run>`` keys to student checkpoint paths.  Each
checkpoint is a dict with ``config`` (``asdict(StudentConfig)``), ``state_dict``
and ``vprime``.  For every feature row the model is teacher-forced on
``prompt_tokens + gen_input[:-1]`` (keeping the last ``cfg.max_seq`` tokens) and
the argmax over V' is mapped back to token ids.  Predictions for all keys are
encoded with ``referee.codec.encode_row`` into one CSV column.

The script binds its own content: if the sha256 of this file differs from
``--self-sha`` it exits 3 before reading inputs or writing output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import sys
import tempfile

# Running as a script puts src/referee on sys.path; the repository imports need src.
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

FEATURE_COLUMNS = ("prompt_id", "domain", "prompt_tokens", "gen_input")


class _UsageError(Exception):
    """Invalid manifest, features or checkpoint (exit 2)."""


def _self_sha256() -> str:
    """sha256 of this file's own bytes."""
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _parse_ids(value: object, column: str) -> list[int]:
    """Parse a space-separated integer cell; empty cells mean an empty list."""
    if value is None:
        return []
    if isinstance(value, float):
        if math.isnan(value):
            return []
        if value.is_integer():
            value = int(value)
    text = str(value).strip()
    if not text:
        return []
    ids: list[int] = []
    for part in text.split():
        try:
            ids.append(int(part))
        except ValueError as exc:
            raise _UsageError(
                f"invalid {column}: expected space-separated integers"
            ) from exc
    return ids


def _read_features(path: Path) -> list[tuple[list[int], list[int]]]:
    """Return (prompt_tokens, gen_input) for every CSV row, in order."""
    if not path.is_file():
        raise _UsageError(f"features file not found: {path}")
    import pandas as pd

    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise _UsageError(f"cannot read features CSV: {path}") from exc
    if "gen_tokens" in frame.columns:
        raise _UsageError("features CSV must not contain the label column gen_tokens")
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise _UsageError(f"features CSV missing columns: {', '.join(missing)}")
    rows: list[tuple[list[int], list[int]]] = []
    for record in frame.to_dict("records"):
        rows.append(
            (
                _parse_ids(record["prompt_tokens"], "prompt_tokens"),
                _parse_ids(record["gen_input"], "gen_input"),
            )
        )
    return rows


def _read_manifest(path: Path) -> dict[str, str]:
    """Return the ``<arm>@<run>`` -> checkpoint-path mapping."""
    if not path.is_file():
        raise _UsageError(f"checkpoint manifest not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise _UsageError(f"invalid checkpoint manifest: {path}") from exc
    if not isinstance(data, dict) or not data:
        raise _UsageError("checkpoint manifest must be a non-empty JSON object")
    manifest: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value:
            raise _UsageError(
                "checkpoint manifest entries must map string keys to checkpoint paths"
            )
        manifest[key] = value
    return manifest


def _resolve_checkpoint(manifest_path: Path, raw: str) -> Path:
    """Resolve a manifest path, falling back to the manifest's directory."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    if path.is_file():
        return path
    beside_manifest = manifest_path.parent / path
    if beside_manifest.is_file():
        return beside_manifest
    return path


def _load_model(path: Path, device, torch, student_module):
    """Load one checkpoint; return (model, vprime ids, max_seq)."""
    Student, StudentConfig = student_module
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:
        raise _UsageError(f"invalid checkpoint: {path}") from exc
    if not isinstance(checkpoint, dict):
        raise _UsageError(f"invalid checkpoint: {path} is not a dict")
    missing = [key for key in ("config", "state_dict", "vprime")
               if key not in checkpoint]
    if missing:
        raise _UsageError(
            f"invalid checkpoint: {path} is missing {', '.join(missing)}"
        )
    if not isinstance(checkpoint["config"], dict):
        raise _UsageError(f"invalid checkpoint: {path} has a non-dict config")
    if not isinstance(checkpoint["state_dict"], dict):
        raise _UsageError(f"invalid checkpoint: {path} has a non-dict state_dict")

    try:
        cfg = StudentConfig(**checkpoint["config"])
        max_seq = int(cfg.max_seq)
        if max_seq < 1:
            raise ValueError("max_seq must be positive")
        model = Student(cfg)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device=device, dtype=torch.float32)
        model.eval()
    except Exception as exc:
        raise _UsageError(f"invalid checkpoint: {path}") from exc

    raw_vprime = checkpoint["vprime"]
    if not isinstance(raw_vprime, (list, tuple)) or not raw_vprime:
        raise _UsageError(f"invalid checkpoint: {path} has an invalid vprime")
    vprime: list[int] = []
    for value in raw_vprime:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise _UsageError(f"invalid checkpoint: {path} has a non-integer vprime")
        vprime.append(int(value))
    return model, vprime, max_seq


def _predict_rows(model, vprime: list[int], rows, max_seq: int, device, torch):
    """Greedy student ids for every feature row, left-padded with -1."""
    vprime_t = torch.tensor(vprime, dtype=torch.long, device=device)
    predictions: list[list[int]] = []
    with torch.no_grad():
        for prompt_tokens, gen_tokens in rows:
            full_input = prompt_tokens + gen_tokens[:-1]
            input_ids = full_input[-max_seq:]
            kept = min(len(gen_tokens), len(input_ids))
            if kept <= 0:
                ids: list[int] = []
            else:
                tokens_t = torch.tensor(
                    [input_ids], dtype=torch.long, device=device
                )
                logits = model(tokens_t)[0, -kept:, :]
                ids = vprime_t[logits.argmax(dim=-1)].tolist()
            pad = len(gen_tokens) - len(ids)
            if pad > 0:
                ids = [-1] * pad + ids
            predictions.append([int(value) for value in ids])
    return predictions


def _write_predictions(path: Path, cells: list[str]) -> None:
    """Write the one-column CSV atomically via a temp file in the same dir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["prediction"])
            for cell in cells:
                writer.writerow([cell])
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _run(args) -> int:
    from referee.codec import encode_row

    manifest = _read_manifest(args.ckpts)
    features = _read_features(args.features)
    try:
        # Validate the contrast id and every manifest key before doing any work.
        encode_row(args.contrast, {key: [] for key in manifest})
    except Exception as exc:
        raise _UsageError(f"invalid contrast or manifest key: {exc}") from exc

    import torch
    from train.student import Student, StudentConfig

    try:
        device = torch.device(args.device)
    except Exception as exc:
        raise _UsageError(f"invalid device: {args.device}") from exc

    per_row: list[dict[str, list[int]]] = [{} for _ in features]
    for key, raw_path in manifest.items():
        checkpoint_path = _resolve_checkpoint(args.ckpts, raw_path)
        if not checkpoint_path.is_file():
            raise _UsageError(f"checkpoint not found: {checkpoint_path}")
        model, vprime, max_seq = _load_model(
            checkpoint_path, device, torch, (Student, StudentConfig)
        )
        try:
            predictions = _predict_rows(
                model, vprime, features, max_seq, device, torch
            )
        except Exception as exc:
            raise _UsageError(
                f"invalid checkpoint or features for {key}: {checkpoint_path}"
            ) from exc
        finally:
            del model
        for row_predictions, ids in zip(per_row, predictions):
            row_predictions[key] = ids

    cells: list[str] = []
    for row_predictions in per_row:
        try:
            cells.append(encode_row(args.contrast, row_predictions))
        except Exception as exc:
            raise _UsageError(f"invalid predictions: {exc}") from exc

    _write_predictions(args.out, cells)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, required=True,
                        help="CSV with prompt_id, domain, prompt_tokens, gen_input")
    parser.add_argument("--out", type=Path, required=True, help="output predictions CSV")
    parser.add_argument("--contrast", required=True, help="registered contrast id")
    parser.add_argument("--ckpts", type=Path, required=True,
                        help="JSON mapping <arm>@<run> to checkpoint paths")
    parser.add_argument("--self-sha", required=True,
                        help="expected sha256 of this script's bytes")
    # Scoring runs on the CPU in float32 (project scoring conditions); other devices are refused.
    parser.add_argument("--device", default="cpu", choices=["cpu"], help="torch device (cpu only)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        digest = _self_sha256()
    except OSError as exc:
        print(f"error: cannot read own bytes: {exc}", file=sys.stderr)
        return 1
    if digest.lower() != args.self_sha.strip().lower():
        print("error: self sha256 does not match --self-sha", file=sys.stderr)
        return 3

    try:
        return _run(args)
    except _UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
