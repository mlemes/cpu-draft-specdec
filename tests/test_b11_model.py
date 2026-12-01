"""b11: per-map KAN ranges, scaled FFN fits and the --kan-range-p99 CLI path."""
from __future__ import annotations

import json
import math
from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from train import ffn_init  # noqa: E402
from train.student import Student, StudentConfig  # noqa: E402

V, VP, H, FFN, LAYERS, HD = 64, 16, 32, 64, 2, 16


def _cfg(**kw) -> dict:
    base = {
        "n_vocab_in": V,
        "n_vprime": VP,
        "hidden": H,
        "n_layers": LAYERS,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": HD,
        "ffn": FFN,
        "max_seq": 32,
    }
    base.update(kw)
    return base


def _checkpoint(ffn_type: str = "swiglu", **cfg_kw) -> dict:
    torch.manual_seed(0)
    cfg = _cfg(ffn_type=ffn_type, **cfg_kw)
    model = Student(StudentConfig(**cfg))
    return {
        "config": cfg,
        "state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "vprime": list(range(VP)),
        "step": 3,
    }


def _source_and_destination(ckpt: dict) -> tuple[Student, Student]:
    src = Student(StudentConfig(**ckpt["config"]))
    src.load_state_dict(ckpt["state_dict"])
    dst = Student(StudentConfig(**_cfg(ffn_type="mlp")))
    return src, dst


def _write_source(tmp_path, **cfg_kw) -> tuple[object, dict]:
    ckpt = _checkpoint(**cfg_kw)
    path = tmp_path / "src.pt"
    torch.save(ckpt, path)
    return path, ckpt


# --- StudentConfig.kan_ranges -------------------------------------------------


def test_kan_ranges_default_is_none_and_matches_kan_range():
    torch.manual_seed(0)
    model = Student(StudentConfig(**_cfg(ffn_type="bspline_kan")))
    assert model.cfg.kan_ranges is None
    for layer in model.layers:
        assert layer.mlp.kan1.rng == 2.0
        assert layer.mlp.kan2.rng == 2.0

    # A config dict as written before the field existed builds the same model.
    torch.manual_seed(0)
    old = Student(
        StudentConfig(
            **_cfg(ffn_type="bspline_kan", kan_grid=5, kan_order=3, kan_range=2.0)
        )
    )
    assert set(old.state_dict()) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, old.state_dict()[name]), name


def test_kan_ranges_reach_both_maps_per_layer():
    ranges = [0.5, 4.0, 1.25, 3.5]
    model = Student(StudentConfig(**_cfg(ffn_type="bspline_kan", kan_ranges=ranges)))
    for layer in range(LAYERS):
        assert model.layers[layer].mlp.kan1.rng == ranges[2 * layer]
        assert model.layers[layer].mlp.kan2.rng == ranges[2 * layer + 1]

    default = Student(StudentConfig(**_cfg(ffn_type="bspline_kan")))
    assert set(model.state_dict()) == set(default.state_dict())
    for name, tensor in model.state_dict().items():
        assert tensor.shape == default.state_dict()[name].shape, name


@pytest.mark.parametrize(
    "bad",
    [
        (1.0, 2.0, 3.0),  # too short
        (1.0, 2.0, 3.0, 4.0, 5.0),  # too long
        (1.0, 2.0, 0.0, 4.0),  # not > 0
        (1.0, 2.0, -1.0, 4.0),
        (1.0, 2.0, float("nan"), 4.0),
        (1.0, 2.0, float("inf"), 4.0),
    ],
)
def test_invalid_kan_ranges_raise_value_error(bad):
    cfg = StudentConfig(**_cfg(ffn_type="bspline_kan", kan_ranges=bad))
    with pytest.raises(ValueError):
        Student(cfg)


def test_kan_ranges_need_bspline_kan():
    cfg = StudentConfig(
        **_cfg(ffn_type="swiglu", kan_ranges=[1.0] * (2 * LAYERS))
    )
    with pytest.raises(ValueError):
        Student(cfg)


def test_kan_ranges_round_trip_through_asdict_and_json():
    cfg = StudentConfig(
        **_cfg(ffn_type="bspline_kan", kan_ranges=[0.5, 4.0, 1.25, 3.5])
    )
    again = StudentConfig(**asdict(cfg))
    assert list(again.kan_ranges) == [0.5, 4.0, 1.25, 3.5]

    as_json = StudentConfig(**json.loads(json.dumps(asdict(cfg))))
    model = Student(as_json)
    assert model.layers[1].mlp.kan2.rng == 3.5


# --- fit_ffn_layerwise(input_scale=...) --------------------------------------


def test_fit_without_input_scale_feeds_the_captured_input():
    ckpt = _checkpoint()
    src, dst = _source_and_destination(ckpt)
    src.eval()
    tokens = torch.randint(2, V, (2, 8))
    hidden = ffn_init._capture_ffn_io(src, tokens)[0][0]

    seen: list[torch.Tensor] = []
    handle = dst.layers[0].mlp.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().clone())
    )
    try:
        ffn_init.fit_ffn_layerwise(src, dst, iter([tokens]), steps=2, lr=1e-2)
    finally:
        handle.remove()

    assert len(seen) == 4  # measure before, 2 train steps, measure after
    for got in seen:
        assert torch.allclose(got, hidden)


def test_fit_with_input_scale_feeds_scaled_input():
    ckpt = _checkpoint()
    src, dst = _source_and_destination(ckpt)
    src.eval()
    tokens = torch.randint(2, V, (2, 8))
    hidden = ffn_init._capture_ffn_io(src, tokens)[0][0]
    scale0 = torch.linspace(0.5, 1.5, H)
    scales = [scale0, scale0 * 2.0]

    seen: list[torch.Tensor] = []
    handle = dst.layers[0].mlp.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().clone())
    )
    try:
        report = ffn_init.fit_ffn_layerwise(
            src, dst, iter([tokens]), steps=2, lr=1e-2, input_scale=scales
        )
    finally:
        handle.remove()

    assert len(report) == LAYERS
    assert len(seen) == 4
    expected = hidden * scale0
    for got in seen:
        assert torch.allclose(got, expected)


@pytest.mark.parametrize("bad", ["short", "wide"])
def test_invalid_input_scale_raises(bad):
    ckpt = _checkpoint()
    src, dst = _source_and_destination(ckpt)
    tokens = torch.randint(2, V, (1, 8))
    if bad == "short":
        scales = [torch.ones(H)] * (LAYERS - 1)
    else:
        scales = [torch.ones(H + 1)] * LAYERS
    with pytest.raises(ValueError):
        ffn_init.fit_ffn_layerwise(
            src, dst, iter([tokens]), steps=1, lr=1e-2, input_scale=scales
        )


# --- CLI: --fit with --reset-ffn-norm -----------------------------------------


class _FakeBatcher:
    """Stands in for TeacherBatcher: deterministic batches, no shards on disk."""

    def __init__(self, dirs, vmap, batch_seqs, seed):
        self.batch_seqs = batch_seqs
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.index += 1
        token = self.index % (V - 2) + 2
        return {"tokens": torch.full((self.batch_seqs, 8), token, dtype=torch.long)}


def _fake_data(monkeypatch):
    monkeypatch.setattr(ffn_init, "TeacherBatcher", _FakeBatcher)
    monkeypatch.setattr(ffn_init, "_parse_data_spec", lambda spec: [("fake", 1.0)])


def _fit_args(src_path, out_path, *extra):
    return [
        "--src",
        str(src_path),
        "--config",
        '{"ffn_type": "mlp"}',
        "--out",
        str(out_path),
        "--fit",
        "--fit-data",
        "fake:1.0",
        "--fit-steps",
        "2",
        "--fit-tokens",
        "16",
        "--fit-batch-seqs",
        "2",
        *extra,
    ]


def test_fit_with_reset_ffn_norm_records_and_uses_input_scale(tmp_path, monkeypatch):
    src_path, ckpt = _write_source(tmp_path)
    gains = [n for n in ckpt["state_dict"] if n.endswith(".post_attention_layernorm.weight")]
    assert len(gains) == LAYERS
    for index, name in enumerate(gains):
        ckpt["state_dict"][name] = torch.full((H,), 1.0 + index)
    torch.save(ckpt, src_path)

    _fake_data(monkeypatch)
    captured: dict[str, object] = {}
    original = ffn_init.fit_ffn_layerwise

    def spy(src, dst, batches, steps, lr, input_scale=None):
        captured["input_scale"] = None if input_scale is None else [s.clone() for s in input_scale]
        return original(src, dst, batches, steps, lr, input_scale=input_scale)

    monkeypatch.setattr(ffn_init, "fit_ffn_layerwise", spy)

    out_path = tmp_path / "out.pt"
    assert ffn_init.main(_fit_args(src_path, out_path, "--reset-ffn-norm")) == 0
    out = torch.load(out_path, map_location="cpu", weights_only=False)

    assert out["ffn_init"]["fit_input_scale"] == "dst_gain/src_gain"
    assert len(out["ffn_init"]["fit"]) == LAYERS
    scales = captured["input_scale"]
    assert scales is not None and len(scales) == LAYERS
    # dst gain is 1 after the reset, so the scale is 1 / src_gain.
    for index, scale in enumerate(scales):
        assert torch.allclose(scale, torch.full((H,), 1.0 / (1.0 + index)))
    for name in gains:
        assert torch.equal(out["state_dict"][name], torch.ones(H))
    Student(StudentConfig(**out["config"])).load_state_dict(out["state_dict"])


def test_fit_with_reset_ffn_norm_rejects_tiny_source_gain(tmp_path, monkeypatch, capsys):
    src_path, ckpt = _write_source(tmp_path)
    first = sorted(n for n in ckpt["state_dict"] if n.endswith(".post_attention_layernorm.weight"))[0]
    ckpt["state_dict"][first] = torch.zeros(H)
    torch.save(ckpt, src_path)
    _fake_data(monkeypatch)

    out_path = tmp_path / "out.pt"
    assert ffn_init.main(_fit_args(src_path, out_path, "--reset-ffn-norm")) == 2
    assert "1e-6" in capsys.readouterr().err
    assert not out_path.exists()


def test_fit_without_reset_has_no_fit_input_scale(tmp_path, monkeypatch):
    src_path, _ = _write_source(tmp_path)
    _fake_data(monkeypatch)
    out_path = tmp_path / "out.pt"
    assert ffn_init.main(_fit_args(src_path, out_path)) == 0
    out = torch.load(out_path, map_location="cpu", weights_only=False)
    assert "fit_input_scale" not in out["ffn_init"]
    assert "kan_ranges_p99" not in out["ffn_init"]


# --- kan_input_quantiles ------------------------------------------------------


def _kan_model() -> Student:
    torch.manual_seed(0)
    return Student(StudentConfig(**_cfg(ffn_type="bspline_kan")))


def _reference_quantiles(model: Student, batches, q: float) -> list[float]:
    captured: list[list[torch.Tensor]] = [[] for _ in range(2 * len(model.layers))]
    handles = []
    for layer, block in enumerate(model.layers):
        for index, module in ((2 * layer, block.mlp.kan1), (2 * layer + 1, block.mlp.kan2)):
            handles.append(
                module.register_forward_pre_hook(
                    lambda m, args, index=index: captured[index].append(
                        args[0].detach().abs().reshape(-1).float()
                    )
                )
            )
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return [float(torch.quantile(torch.cat(values), q)) for values in captured]


def test_kan_input_quantiles_match_reference_and_keep_state():
    model = _kan_model()
    batches = [torch.randint(2, V, (2, 8)), torch.randint(2, V, (1, 5))]
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    model.train()

    quantiles = ffn_init.kan_input_quantiles(model, iter(batches), q=0.99)

    assert len(quantiles) == 2 * LAYERS
    assert all(math.isfinite(value) and value > 0.0 for value in quantiles)
    assert model.training is True
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, before[name]), name
    for block in model.layers:
        assert not block.mlp.kan1._forward_pre_hooks
        assert not block.mlp.kan2._forward_pre_hooks

    expected = _reference_quantiles(model, batches, 0.99)
    assert quantiles == pytest.approx(expected, rel=1e-5)


def test_kan_input_quantiles_default_q_is_p99():
    model = _kan_model()
    batches = [torch.randint(2, V, (2, 8))]
    assert ffn_init.kan_input_quantiles(model, iter(batches)) == ffn_init.kan_input_quantiles(
        model, iter(batches), q=0.99
    )


def test_kan_input_quantiles_numpy_fallback_matches(monkeypatch):
    model = _kan_model()
    batches = [torch.randint(2, V, (2, 8)), torch.randint(2, V, (1, 5))]
    exact = ffn_init.kan_input_quantiles(model, iter(batches), q=0.9)
    monkeypatch.setattr(ffn_init, "TORCH_QUANTILE_LIMIT", 1)
    fallback = ffn_init.kan_input_quantiles(model, iter(batches), q=0.9)
    assert fallback == pytest.approx(exact, rel=1e-6)


@pytest.mark.parametrize("q", [0.0, -0.5, 1.5, float("nan"), float("inf")])
def test_kan_input_quantiles_reject_bad_q(q):
    model = _kan_model()
    with pytest.raises(ValueError):
        ffn_init.kan_input_quantiles(model, iter([torch.randint(2, V, (1, 4))]), q=q)


def test_kan_input_quantiles_requires_bspline_kan():
    model = Student(StudentConfig(**_cfg(ffn_type="mlp")))
    with pytest.raises(ValueError):
        ffn_init.kan_input_quantiles(model, iter([torch.randint(2, V, (1, 4))]))


# --- CLI: --kan-range-p99 -----------------------------------------------------


def test_cli_kan_range_p99_sets_config_and_reloads_state(tmp_path, monkeypatch):
    src_path, _ = _write_source(tmp_path)
    _fake_data(monkeypatch)
    out_path = tmp_path / "out.pt"

    assert (
        ffn_init.main(
            [
                "--src",
                str(src_path),
                "--config",
                '{"ffn_type": "bspline_kan"}',
                "--out",
                str(out_path),
                "--kan-range-p99",
                "--fit-data",
                "fake:1.0",
                "--range-tokens",
                "32",
                "--fit-batch-seqs",
                "2",
            ]
        )
        == 0
    )
    out = torch.load(out_path, map_location="cpu", weights_only=False)
    ranges = out["config"]["kan_ranges"]
    assert len(ranges) == 2 * LAYERS
    assert all(math.isfinite(value) and value > 0.0 for value in ranges)
    assert out["ffn_init"]["kan_ranges_p99"] == ranges
    assert out["ffn_init"]["fit"] is None

    model = Student(StudentConfig(**out["config"]))
    model.load_state_dict(out["state_dict"])
    for layer in range(LAYERS):
        assert model.layers[layer].mlp.kan1.rng == pytest.approx(ranges[2 * layer])
        assert model.layers[layer].mlp.kan2.rng == pytest.approx(ranges[2 * layer + 1])


def test_cli_kan_range_p99_then_fit_uses_the_new_dst(tmp_path, monkeypatch):
    src_path, _ = _write_source(tmp_path)
    _fake_data(monkeypatch)
    out_path = tmp_path / "out.pt"

    assert (
        ffn_init.main(
            [
                "--src",
                str(src_path),
                "--config",
                '{"ffn_type": "bspline_kan"}',
                "--out",
                str(out_path),
                "--kan-range-p99",
                "--range-tokens",
                "16",
                "--fit",
                "--fit-data",
                "fake:1.0",
                "--fit-steps",
                "1",
                "--fit-tokens",
                "16",
                "--fit-batch-seqs",
                "1",
            ]
        )
        == 0
    )
    out = torch.load(out_path, map_location="cpu", weights_only=False)
    assert len(out["config"]["kan_ranges"]) == 2 * LAYERS
    assert len(out["ffn_init"]["fit"]) == LAYERS
    assert "fit_input_scale" not in out["ffn_init"]
    Student(StudentConfig(**out["config"])).load_state_dict(out["state_dict"])


def test_cli_kan_range_p99_requires_fit_data(tmp_path, capsys):
    src_path, _ = _write_source(tmp_path)
    out_path = tmp_path / "out.pt"
    assert (
        ffn_init.main(
            [
                "--src",
                str(src_path),
                "--config",
                '{"ffn_type": "bspline_kan"}',
                "--out",
                str(out_path),
                "--kan-range-p99",
            ]
        )
        == 2
    )
    assert "fit-data" in capsys.readouterr().err
    assert not out_path.exists()


def test_cli_kan_range_p99_requires_bspline_kan(tmp_path, monkeypatch, capsys):
    src_path, _ = _write_source(tmp_path)
    _fake_data(monkeypatch)
    out_path = tmp_path / "out.pt"
    assert (
        ffn_init.main(
            [
                "--src",
                str(src_path),
                "--config",
                '{"ffn_type": "mlp"}',
                "--out",
                str(out_path),
                "--kan-range-p99",
                "--fit-data",
                "fake:1.0",
            ]
        )
        == 2
    )
    assert "bspline_kan" in capsys.readouterr().err
    assert not out_path.exists()


def test_kan_input_quantiles_sample_frac_close_to_exact():
    torch.manual_seed(0)
    model = _kan_model()
    batches = [torch.randint(2, V, (4, 16)) for _ in range(4)]
    exact = ffn_init.kan_input_quantiles(model, iter(batches), q=0.9)
    sampled = ffn_init.kan_input_quantiles(model, iter(batches), q=0.9, sample_frac=0.5, seed=1)
    again = ffn_init.kan_input_quantiles(model, iter(batches), q=0.9, sample_frac=0.5, seed=1)
    assert sampled == again
    assert sampled == pytest.approx(exact, rel=0.15)
    with pytest.raises(ValueError):
        ffn_init.kan_input_quantiles(model, iter(batches), sample_frac=0.0)
