"""Tests for the b11 glue module (skipped where torch/numpy are absent)."""
from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from train.student import Student, StudentConfig  # noqa: E402
from wsp import b11  # noqa: E402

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
        "ffn_type": "swiglu",
    }
    base.update(kw)
    return base


def _ckpt(ffn_type: str = "swiglu", **cfg_kw) -> dict:
    torch.manual_seed(0)
    cfg = _cfg(ffn_type=ffn_type, **cfg_kw)
    model = Student(StudentConfig(**cfg))
    return {
        "config": cfg,
        "state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "vprime": list(range(VP)),
        "step": 3,
    }


def _batches() -> list:
    torch.manual_seed(1)
    return [torch.randint(2, V, (2, 8)), torch.randint(2, V, (1, 5))]


# --- checkpoint io -----------------------------------------------------------


def test_save_load_round_trip_leaves_no_tmp_file(tmp_path):
    ckpt = _ckpt()
    path = tmp_path / "sub" / "ckpt.pt"
    b11.save_ckpt(ckpt, path)
    assert path.is_file()
    assert not (tmp_path / "sub" / "ckpt.pt.tmp").exists()

    again = b11.load_ckpt(path)
    assert again["config"] == ckpt["config"]
    assert again["vprime"] == ckpt["vprime"]
    assert set(again["state_dict"]) == set(ckpt["state_dict"])
    for name, tensor in ckpt["state_dict"].items():
        assert torch.equal(again["state_dict"][name], tensor)


def test_build_model_is_float32_eval():
    model = b11.build_model(_ckpt())
    assert model.training is False
    for tensor in model.state_dict().values():
        assert tensor.dtype == torch.float32
    with torch.no_grad():
        out = model(torch.randint(2, V, (1, 4)))
    assert out.shape == (1, 4, VP)


def test_ffn_tensors_and_with_ffn_do_not_mutate_the_input():
    ckpt = _ckpt()
    tensors = b11.ffn_tensors(ckpt)
    assert tensors
    assert all(".mlp." in name for name in tensors)
    assert all(".self_attn." not in name for name in tensors)

    target = sorted(tensors)[0]
    tensors[target] = tensors[target] + 1.0
    new = b11.with_ffn(ckpt, tensors)
    assert not torch.equal(new["state_dict"][target], ckpt["state_dict"][target])
    for name, tensor in ckpt["state_dict"].items():
        if name != target:
            assert torch.equal(new["state_dict"][name], tensor)
    # The clone in ffn_tensors does not alias the checkpoint either.
    assert not torch.equal(b11.ffn_tensors(ckpt)[target], tensors[target])

    with pytest.raises(ValueError):
        b11.with_ffn(ckpt, {"nope": torch.zeros(1)})


# --- parsing -----------------------------------------------------------------


def test_parse_json_response_prefers_fenced_block():
    text = 'noise {"a": 1} then\n```json\n{"b": 2}\n```\n'
    assert b11.parse_json_response(text) == {"b": 2}


def test_parse_json_response_scans_each_brace():
    assert b11.parse_json_response('prefix {"x": [1, 2]} suffix') == {"x": [1, 2]}
    assert b11.parse_json_response('a {oops} b {"y": 3}') == {"y": 3}
    with pytest.raises(ValueError):
        b11.parse_json_response("no object here")


def test_parse_radii_accepts_exact_count():
    assert b11.parse_radii('{"radii": [1, 2.5, 3]}', 3) == [1.0, 2.5, 3.0]


@pytest.mark.parametrize(
    "text,n",
    [
        ('{"radii": [1, 2]}', 3),
        ('{"radii": [1, 2, 0]}', 3),
        ('{"radii": [1, 2, -1]}', 3),
        ('{"radii": [1, 2, null]}', 3),
        ('{"radii": [1, 2, true]}', 3),
        ('{"radii": [1, 2, NaN]}', 3),
        ('{"radii": 3}', 1),
        ('{"other": [1]}', 1),
        ("not json", 1),
    ],
)
def test_parse_radii_rejects_bad_input(text, n):
    with pytest.raises(ValueError):
        b11.parse_radii(text, n)


def test_parse_q2_returns_candidates_and_prefix_within_budget():
    text = json.dumps(
        {
            "candidates": [
                [{"op": "scale", "tensor": "w", "factor": 1.1}],
                [],
            ],
            "queries": [
                {"tensor": "w", "rows": [0, 2], "cols": [0, 2]},   # 4
                {"tensor": "w", "rows": [0, 3], "cols": None},     # 3
                {"tensor": "w", "rows": None, "cols": None},       # 1
                {"tensor": "w", "rows": [0, 2], "cols": [0, 3]},   # 6, over budget
            ],
        }
    )
    candidates, queries = b11.parse_q2(text, max_candidates=2, max_query_values=8)
    assert candidates[0][0]["op"] == "scale"
    assert len(queries) == 3
    assert queries[0]["rows"] == [0, 2]
    assert queries[2]["rows"] is None and queries[2]["cols"] is None


def test_parse_q2_prefix_stops_at_first_over_budget_query():
    text = json.dumps(
        {
            "candidates": [],
            "queries": [
                {"tensor": "w", "rows": [0, 1000], "cols": [0, 1000]},
                {"tensor": "w", "rows": None, "cols": None},
            ],
        }
    )
    _candidates, queries = b11.parse_q2(text, max_query_values=10)
    assert queries == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": "nope"},
        {"candidates": [[1]]},
        {"candidates": [[{}], [{}], [{}]]},
    ],
)
def test_parse_q2_rejects_bad_candidates(payload):
    kwargs = {"max_candidates": 2} if len(payload.get("candidates", [])) == 3 else {}
    with pytest.raises(ValueError):
        b11.parse_q2(json.dumps(payload), **kwargs)


def test_parse_q2_without_queries_is_allowed():
    candidates, queries = b11.parse_q2('{"candidates": [[{"op": "add"}]]}')
    assert candidates == [[{"op": "add"}]]
    assert queries == []


# --- query answers -----------------------------------------------------------


def test_answer_queries_formats_slices_and_rounds():
    tensors = {"w": torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7.0}
    text = b11.answer_queries(
        tensors,
        [
            {"tensor": "w", "rows": [0, 2], "cols": None},
            {"tensor": "w", "rows": [2, 3], "cols": [1, 2]},
        ],
    )
    lines = text.splitlines()
    assert len(lines) == 2
    head, payload = lines[0].split(" = ", 1)
    assert head == "w[0:2][0:4]"
    values = json.loads(payload)
    assert values == [[0.0, 0.1429, 0.2857, 0.4286], [0.5714, 0.7143, 0.8571, 1.0]]
    assert json.loads(lines[1].split(" = ", 1)[1]) == [[1.286]]


def test_answer_queries_reports_errors_per_line():
    tensors = {"w": torch.zeros(3, 4)}
    lines = b11.answer_queries(
        tensors,
        [
            {"tensor": "missing", "rows": None, "cols": None},
            {"tensor": "w", "rows": [0, 9], "cols": None},
            {"tensor": "w", "rows": [2, 1], "cols": None},
        ],
    ).splitlines()
    assert len(lines) == 3
    assert all("error" in line for line in lines)


# --- digests -----------------------------------------------------------------


def test_tensor_digest_reports_shape_and_drift():
    parent = {"w": torch.zeros(2, 3)}
    tensors = {"w": torch.tensor([[1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])}
    line = b11.tensor_digest(tensors, parent)
    assert line.startswith("w shape=(2,3)")
    for key in ("rms=", "mean=", "min=", "max=", "drms=", "changed="):
        assert key in line
    assert "changed=0.3333" in line
    assert b11.tensor_digest({"w": torch.zeros(2, 3)}, parent).endswith("changed=0")


def test_q1_digest_has_one_line_per_map_and_is_deterministic():
    ckpt = _ckpt(ffn_type="bspline_kan")
    batches = _batches()
    digest = b11.q1_digest(ckpt, iter(batches))
    lines = digest.splitlines()
    assert len(lines) == 2 * LAYERS
    assert len(digest) < 8000
    assert "rng=2" in lines[0] and "h=" in lines[0]
    assert "full=" in lines[0] and "p99.9=" in lines[0]
    assert "sw_rms=[" in lines[0]
    assert digest == b11.q1_digest(ckpt, iter(batches))


def test_q1_digest_requires_bspline_kan():
    with pytest.raises(ValueError):
        b11.q1_digest(_ckpt(ffn_type="mlp"), iter(_batches()))


# --- q1_apply ----------------------------------------------------------------


def test_q1_apply_sets_config_and_leaves_the_input_alone():
    ckpt = _ckpt(ffn_type="bspline_kan")
    before = {k: v.clone() for k, v in ckpt["state_dict"].items()}
    radii = [1.5] * (2 * LAYERS)

    new_ckpt, report = b11.q1_apply(ckpt, radii, iter(_batches()), max_samples=128)

    assert new_ckpt["config"]["kan_ranges"] == radii
    assert len(report) == 2 * LAYERS
    assert all(math.isfinite(item["rel_err"]) for item in report)
    for name, tensor in ckpt["state_dict"].items():
        assert torch.equal(tensor, before[name]), name
    model = b11.build_model(new_ckpt)
    for layer in range(LAYERS):
        assert model.layers[layer].mlp.kan1.rng == pytest.approx(1.5)


@pytest.mark.parametrize("radii", [[1.0] * 3, [1.0, -1.0] * LAYERS])
def test_q1_apply_rejects_bad_radii(radii):
    with pytest.raises(ValueError):
        b11.q1_apply(_ckpt(ffn_type="bspline_kan"), radii, iter(_batches()))


def test_q1_apply_requires_bspline_kan():
    with pytest.raises(ValueError):
        b11.q1_apply(_ckpt(ffn_type="mlp"), [1.0] * (2 * LAYERS), iter(_batches()))


# --- feedback scorer and KD --------------------------------------------------


def _feedback_dir(tmp_path, n_rows=4, k=3):
    directory = tmp_path / "feedback"
    directory.mkdir()
    rows = []
    for index in range(n_rows):
        prompt = [2, 3 + index]
        gen = [4, 5, 6]
        top_ids = [[(index + j) % VP for j in range(k)] for _ in gen]
        top_logp = [[-0.1 * (j + 1) for j in range(k)] for _ in gen]
        rows.append(
            {
                "prompt_tokens": prompt,
                "gen_tokens": gen,
                "top_ids": top_ids,
                "top_logp": top_logp,
            }
        )
    with open(directory / "eval_general.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return directory


def test_feedback_scorer_returns_mean_agreement_per_present_domain(tmp_path):
    ckpt = _ckpt()
    directory = _feedback_dir(tmp_path)
    score = b11.feedback_scorer(ckpt, directory)
    tensors = b11.ffn_tensors(ckpt)
    values = score(tensors)
    assert set(values) == {"general"}
    assert isinstance(values["general"], float)
    assert 0.0 <= values["general"] <= 1.0
    assert score(tensors) == pytest.approx(values)


def test_kd_reference_trains_only_mlp_and_is_seed_deterministic(tmp_path):
    ckpt = _ckpt()
    directory = _feedback_dir(tmp_path)

    first = b11.kd_reference(ckpt, directory, seed=0, steps=3, batch=2)
    second = b11.kd_reference(ckpt, directory, seed=0, steps=3, batch=2)

    assert first["kd_reference"] == {
        "seed": 0,
        "steps": 3,
        "batch": 2,
        "lr": 1e-4,
        "n_rows": 4,
    }
    changed = False
    for name, tensor in ckpt["state_dict"].items():
        if ".mlp." in name:
            assert torch.equal(first["state_dict"][name], second["state_dict"][name])
            changed = changed or not torch.equal(
                first["state_dict"][name], tensor
            )
        else:
            assert torch.equal(first["state_dict"][name], tensor), name
    assert changed
    assert ckpt["vprime"] == first["vprime"]
    assert torch.equal(ckpt["state_dict"][sorted(ckpt["state_dict"])[0]],
                       first["state_dict"][sorted(ckpt["state_dict"])[0]])
    b11.build_model(first)  # the checkpoint still loads


def test_kd_reference_zero_steps_is_a_no_op_copy(tmp_path):
    ckpt = _ckpt()
    directory = _feedback_dir(tmp_path)
    out = b11.kd_reference(ckpt, directory, seed=3, steps=0)
    assert out["kd_reference"]["steps"] == 0
    for name, tensor in ckpt["state_dict"].items():
        assert torch.equal(out["state_dict"][name], tensor)
