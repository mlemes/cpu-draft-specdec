"""Focused tests for the ml-referee pool-table builder and predict command."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
torch = pytest.importorskip("torch")
pytest.importorskip("pandas")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BUILD = SRC / "referee" / "build_pool_table.py"
PREDICT = SRC / "referee" / "predict.py"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from referee.codec import decode_row  # noqa: E402


# ---------------------------------------------------------------- pool builder

def _run_build(teacher: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(BUILD), "--teacher", str(teacher), "--out", str(out)],
        capture_output=True,
        text=True,
    )


def _eval_line(**record: object) -> str:
    return json.dumps(record) + "\n"


def test_build_pool_table_columns_order_and_string_ids(tmp_path: Path) -> None:
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "eval_b.jsonl").write_text(
        _eval_line(id="b1", domain="json", prompt_tokens=[5, 6], gen_tokens=[7, 8, 9],
                   top_ids=[[7], [8], [9]])
        + "\n"
        + _eval_line(id="b0", domain="json", prompt_tokens=[], gen_tokens=[1]),
        encoding="utf-8",
    )
    (teacher / "eval_a.jsonl").write_text(
        _eval_line(id="a1", domain="general", prompt_tokens=[1, 2], gen_tokens=[3, 4],
                   extra="ignored"),
        encoding="utf-8",
    )
    out = tmp_path / "pool.parquet"

    result = _run_build(teacher, out)
    assert result.returncode == 0, result.stderr

    table = pq.read_table(out)
    assert table.column_names == [
        "prompt_id", "domain", "prompt_tokens", "gen_input", "gen_tokens",
    ]
    for name in table.column_names:
        assert table.schema.field(name).type == pa.string()

    columns = table.to_pydict()
    # File-name order (eval_a before eval_b), then line order inside each file.
    assert columns["prompt_id"] == ["a1", "b1", "b0"]
    assert columns["domain"] == ["general", "json", "json"]
    assert columns["prompt_tokens"] == ["1 2", "5 6", ""]
    assert columns["gen_input"] == ["3 4", "7 8 9", "1"]
    assert columns["gen_tokens"] == columns["gen_input"]


def test_build_pool_table_refuses_existing_out_and_missing_eval(tmp_path: Path) -> None:
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "eval_a.jsonl").write_text(
        _eval_line(id="a", domain="general", prompt_tokens=[1], gen_tokens=[2]),
        encoding="utf-8",
    )

    existing = tmp_path / "existing.parquet"
    existing.write_text("keep me", encoding="utf-8")
    result = _run_build(teacher, existing)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert existing.read_text(encoding="utf-8") == "keep me"

    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "new.parquet"
    result = _run_build(empty, out)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert not out.exists()


# --------------------------------------------------------------------- predict

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_checkpoint(path: Path, *, seed: int = 0, max_seq: int = 4):
    from dataclasses import asdict

    from train.student import Student, StudentConfig

    torch.manual_seed(seed)
    cfg = StudentConfig(
        n_vocab_in=64,
        n_vprime=8,
        hidden=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        ffn=24,
        max_seq=max_seq,
    )
    model = Student(cfg)
    vprime = list(range(10, 18))
    torch.save(
        {"config": asdict(cfg), "state_dict": model.state_dict(), "vprime": vprime},
        path,
    )
    return cfg, model, vprime


def _write_features(path: Path, rows: list[tuple[str, str, list[int], list[int]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prompt_id", "domain", "prompt_tokens", "gen_input"])
        for prompt_id, domain, prompt_tokens, gen_input in rows:
            writer.writerow([
                prompt_id,
                domain,
                " ".join(str(token) for token in prompt_tokens),
                " ".join(str(token) for token in gen_input),
            ])


def _write_manifest(path: Path, mapping: dict[str, str]) -> None:
    path.write_text(json.dumps(mapping), encoding="utf-8")


def _run_predict(
    *,
    features: Path,
    out: Path,
    ckpts: Path,
    contrast: str,
    sha: str | None = None,
    device: str = "cpu",
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PREDICT),
            "--features", str(features),
            "--out", str(out),
            "--contrast", contrast,
            "--ckpts", str(ckpts),
            "--self-sha", _sha256(PREDICT) if sha is None else sha,
            "--device", device,
        ],
        capture_output=True,
        text=True,
    )


def _read_predictions(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows, "predictions file is empty"
    assert rows[0] == ["prediction"]
    for row in rows:
        assert len(row) == 1
    return [row[0] for row in rows[1:]]


def _reference_ids(model, vprime: list[int], prompt: list[int], gen: list[int],
                   max_seq: int) -> list[int]:
    """The eval_alpha.py greedy-id computation, including left padding."""
    full_input = prompt + gen[:-1]
    input_ids = full_input[-max_seq:]
    kept = min(len(gen), len(input_ids))
    if kept <= 0:
        ids: list[int] = []
    else:
        with torch.no_grad():
            logits = model(
                torch.tensor([input_ids], dtype=torch.long)
            )[0, -kept:, :]
        ids = [vprime[int(index)] for index in logits.argmax(dim=-1)]
    return [-1] * (len(gen) - len(ids)) + ids


def test_predict_matches_eval_alpha_and_encodes_rows(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.pt"
    cfg, model, vprime = _make_checkpoint(ckpt, max_seq=4)
    model.eval()

    rows = [
        ("p0", "general", [1, 2, 3], [4, 5, 6, 7, 8, 9, 10]),  # truncated, padded
        ("p1", "pt_fin", [], [11, 12, 13]),                    # empty prompt, padded
        ("p2", "json", [14, 15], [16]),                        # ordinary row
        ("p3", "general", [17], []),                           # empty continuation
    ]
    features = tmp_path / "features.csv"
    _write_features(features, rows)
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {"arm-a@0": str(ckpt)})
    out = tmp_path / "predictions.csv"

    result = _run_predict(
        features=features, out=out, ckpts=manifest, contrast="rt-test"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    cells = _read_predictions(out)
    assert len(cells) == len(rows)
    for cell, (_, _, prompt, gen) in zip(cells, rows):
        contrast, predictions = decode_row(cell)
        assert contrast == "rt-test"
        assert set(predictions) == {"arm-a@0"}
        expected = _reference_ids(model, vprime, prompt, gen, cfg.max_seq)
        assert predictions["arm-a@0"] == expected
        assert len(predictions["arm-a@0"]) == len(gen)


def test_predict_loads_each_manifest_checkpoint(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    cfg_a, model_a, vprime_a = _make_checkpoint(ckpt_a, seed=0, max_seq=8)
    cfg_b, model_b, vprime_b = _make_checkpoint(ckpt_b, seed=1, max_seq=8)
    model_a.eval()
    model_b.eval()

    rows = [
        ("p0", "general", [1, 2], [3, 4, 5]),
        ("p1", "json", [6], [7, 8]),
    ]
    features = tmp_path / "features.csv"
    _write_features(features, rows)
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {
        "arm-a@0": str(ckpt_a),
        "arm-b@1": str(ckpt_b),
    })
    out = tmp_path / "predictions.csv"

    result = _run_predict(
        features=features, out=out, ckpts=manifest, contrast="rt-two"
    )
    assert result.returncode == 0, result.stderr

    cells = _read_predictions(out)
    assert len(cells) == len(rows)
    for cell, (_, _, prompt, gen) in zip(cells, rows):
        contrast, predictions = decode_row(cell)
        assert contrast == "rt-two"
        assert set(predictions) == {"arm-a@0", "arm-b@1"}
        assert predictions["arm-a@0"] == _reference_ids(
            model_a, vprime_a, prompt, gen, cfg_a.max_seq
        )
        assert predictions["arm-b@1"] == _reference_ids(
            model_b, vprime_b, prompt, gen, cfg_b.max_seq
        )


def test_predict_self_sha_mismatch_exits_3_without_output(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.pt"
    _make_checkpoint(ckpt)
    features = tmp_path / "features.csv"
    _write_features(features, [("p0", "general", [1], [2])])
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {"arm-a@0": str(ckpt)})
    out = tmp_path / "predictions.csv"

    result = _run_predict(
        features=features, out=out, ckpts=manifest, contrast="rt-test",
        sha="0" * 64,
    )
    assert result.returncode == 3
    assert result.stdout == ""
    assert result.stderr.strip()
    assert not out.exists()

    # The hash is checked before any input path is opened.
    result = _run_predict(
        features=tmp_path / "missing.csv", out=out, ckpts=tmp_path / "missing.json",
        contrast="rt-test", sha="0" * 64,
    )
    assert result.returncode == 3
    assert not out.exists()


def test_predict_invalid_inputs_exit_2(tmp_path: Path) -> None:
    ckpt = tmp_path / "ckpt.pt"
    cfg, model, vprime = _make_checkpoint(ckpt)
    features = tmp_path / "features.csv"
    _write_features(features, [("p0", "general", [1], [2])])
    manifest = tmp_path / "manifest.json"
    _write_manifest(manifest, {"arm-a@0": str(ckpt)})

    def assert_usage_error(
        *, features_path: Path, manifest_path: Path, out_name: str,
        contrast: str = "rt-test",
    ) -> None:
        out = tmp_path / out_name
        result = _run_predict(
            features=features_path, out=out, ckpts=manifest_path, contrast=contrast
        )
        assert result.returncode == 2, result.stderr
        assert result.stderr.strip()
        assert not out.exists()

    assert_usage_error(
        features_path=tmp_path / "missing.csv",
        manifest_path=manifest,
        out_name="missing-features.csv",
    )
    assert_usage_error(
        features_path=features,
        manifest_path=tmp_path / "missing.json",
        out_name="missing-manifest.csv",
    )

    bad_manifest = tmp_path / "bad.json"
    bad_manifest.write_text("{not json", encoding="utf-8")
    assert_usage_error(
        features_path=features,
        manifest_path=bad_manifest,
        out_name="bad-manifest.csv",
    )

    missing_ckpt_manifest = tmp_path / "missing-ckpt.json"
    _write_manifest(missing_ckpt_manifest, {"arm-a@0": str(tmp_path / "nope.pt")})
    assert_usage_error(
        features_path=features,
        manifest_path=missing_ckpt_manifest,
        out_name="missing-ckpt.csv",
    )

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, bad_ckpt)
    bad_ckpt_manifest = tmp_path / "bad-ckpt.json"
    _write_manifest(bad_ckpt_manifest, {"arm-a@0": str(bad_ckpt)})
    assert_usage_error(
        features_path=features,
        manifest_path=bad_ckpt_manifest,
        out_name="bad-ckpt.csv",
    )

    bad_features = tmp_path / "bad-features.csv"
    bad_features.write_text("prompt_id,domain,gen_input\np0,general,1 2\n", encoding="utf-8")
    assert_usage_error(
        features_path=bad_features,
        manifest_path=manifest,
        out_name="bad-features-out.csv",
    )

    bad_key_manifest = tmp_path / "bad-key.json"
    _write_manifest(bad_key_manifest, {"not-a-key": str(ckpt)})
    assert_usage_error(
        features_path=features,
        manifest_path=bad_key_manifest,
        out_name="bad-key.csv",
    )
