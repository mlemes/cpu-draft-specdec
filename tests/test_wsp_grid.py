"""Tests for wsp.grid: support fractions, range refitting and p99 radii."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    import torch.nn as nn

    from train.ffn_init import kan_input_quantiles
    from train.student import KANLinear, Student, StudentConfig
    from wsp import grid
else:  # keep collection/import working without torch
    torch = None
    nn = None
    kan_input_quantiles = None
    KANLinear = Student = StudentConfig = None
    grid = None

V, VP, H, FFN, LAYERS, HD = 32, 16, 8, 12, 2, 4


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
        "ffn_type": "bspline_kan",
        "kan_grid": 4,
        "kan_order": 2,
        "kan_range": 1.0,
    }
    base.update(kw)
    return base


def _student(**kw) -> Student:
    torch.manual_seed(0)
    return Student(StudentConfig(**_cfg(**kw)))


def _batches() -> list[torch.Tensor]:
    torch.manual_seed(1)
    return [torch.randint(0, V, (2, 6), dtype=torch.long)]


if HAS_TORCH:

    class _FakeMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Different radii so that each map must use its own support interval.
            self.kan1 = KANLinear(1, 1, grid=2, order=1, rng=1.0)
            self.kan2 = KANLinear(1, 1, grid=2, order=1, rng=2.0)

    class _FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _FakeMLP()

    class _FakeModel(nn.Module):
        def __init__(self, x1: torch.Tensor, x2: torch.Tensor) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(ffn_type="bspline_kan")
            self.layers = nn.ModuleList([_FakeBlock()])
            self.register_buffer("x1", x1)
            self.register_buffer("x2", x2)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            self.layers[0].mlp.kan1(self.x1)
            self.layers[0].mlp.kan2(self.x2)
            return tokens


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class WspGridTests(unittest.TestCase):
    def test_support_fractions_uses_each_maps_own_rng(self):
        values = torch.tensor(
            [-3.0, -2.0, -1.5, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
            dtype=torch.float32,
        ).reshape(1, -1, 1)
        model = _FakeModel(values, values)
        model.train()

        result = grid.support_fractions(
            model, [torch.zeros((1, 2), dtype=torch.long)]
        )

        self.assertEqual([entry["map"] for entry in result], ["kan1", "kan2"])
        self.assertEqual([entry["layer"] for entry in result], [0, 0])
        # kan1: rng=1, h=1 -> full [-1, 1), zero x < -2 or x >= 2.
        self.assertAlmostEqual(result[0]["full"], 0.3)
        self.assertAlmostEqual(result[0]["partial"], 0.4)
        self.assertAlmostEqual(result[0]["zero"], 0.3)
        # kan2: rng=2, h=2 -> full [-2, 2), zero x < -4 or x >= 4.
        self.assertAlmostEqual(result[1]["full"], 0.7)
        self.assertAlmostEqual(result[1]["partial"], 0.3)
        self.assertAlmostEqual(result[1]["zero"], 0.0)
        self.assertTrue(model.training)

    def test_support_fractions_non_bspline_raises(self):
        model = _student(ffn_type="swiglu")
        with self.assertRaises(ValueError):
            grid.support_fractions(model, _batches())

    def test_refit_same_radius_keeps_the_old_spline_function(self):
        model = _student()
        before = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        batches = _batches()

        refitted, reports = grid.refit_radii(
            model, [1.0] * (2 * LAYERS), batches, max_samples=11
        )

        self.assertIsNot(refitted, model)
        self.assertEqual(list(refitted.cfg.kan_ranges), [1.0] * (2 * LAYERS))
        self.assertEqual(len(reports), 2 * LAYERS)
        self.assertEqual(
            [entry["map"] for entry in reports], ["kan1", "kan2"] * LAYERS
        )
        self.assertTrue(all(entry["rel_err"] < 1e-8 for entry in reports))
        self.assertEqual(
            next(refitted.parameters()).device, next(model.parameters()).device
        )
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_refit_new_radius_replaces_spline_weight_and_leaves_base_weight(self):
        model = _student(kan_range=0.25)
        fixed_base = {
            (layer, name): getattr(
                getattr(model.layers[layer].mlp, name), "base_weight"
            )
            .detach()
            .clone()
            for layer in range(LAYERS)
            for name in ("kan1", "kan2")
        }
        batches = _batches()
        new_ranges = [2.0] * (2 * LAYERS)

        refitted, reports = grid.refit_radii(
            model, new_ranges, batches, max_samples=12
        )

        self.assertEqual(len(reports), 2 * LAYERS)
        self.assertTrue(all(entry["rel_err"] >= 0.0 for entry in reports))
        for layer in range(LAYERS):
            for name in ("kan1", "kan2"):
                old_map = getattr(model.layers[layer].mlp, name)
                new_map = getattr(refitted.layers[layer].mlp, name)
                self.assertAlmostEqual(old_map.rng, 0.25)
                self.assertAlmostEqual(new_map.rng, 2.0)
                self.assertTrue(
                    torch.equal(new_map.base_weight, fixed_base[(layer, name)])
                )
                self.assertFalse(
                    torch.equal(new_map.spline_weight, old_map.spline_weight)
                )

    def test_refit_validates_new_ranges(self):
        model = _student()
        batches = _batches()
        for bad in (
            [1.0] * (2 * LAYERS - 1),
            [1.0] * (2 * LAYERS - 1) + [0.0],
            [float("nan")] + [1.0] * (2 * LAYERS - 1),
            [float("inf")] + [1.0] * (2 * LAYERS - 1),
            2.0,
        ):
            with self.assertRaises(ValueError):
                grid.refit_radii(model, bad, batches)

    def test_refit_non_bspline_raises(self):
        model = _student(ffn_type="swiglu")
        with self.assertRaises(ValueError):
            grid.refit_radii(model, [1.0] * (2 * LAYERS), _batches())

    def test_p99_radii_matches_ffn_init(self):
        model = _student()
        batches = _batches()
        self.assertEqual(
            grid.p99_radii(model, batches),
            kan_input_quantiles(model, batches, q=0.99),
        )


if __name__ == "__main__":
    unittest.main()




def test_refit_clamp_fits_edge_continuation_on_samples():
    import pytest
    from wsp import grid

    model = _student()  # kan_range 1.0, grid 4, order 2
    batches = [torch.randint(0, VP, (4, 16)) for _ in range(4)]
    _, rep_none = grid.refit_radii(model, [1.0] * (2 * LAYERS), batches, extend="none")
    _, rep_clamp = grid.refit_radii(model, [4.0] * (2 * LAYERS), batches, extend="clamp")
    # Same radius, no extension: exact reproduction. Wide radius against the clamped target:
    # a smooth continuation is representable, so the on-sample error stays small.
    assert max(r["rel_err"] for r in rep_none) < 1e-10
    assert max(r["rel_err"] for r in rep_clamp) < 0.2
    with pytest.raises(ValueError):
        grid.refit_radii(model, [3.0] * (2 * LAYERS), batches, extend="mirror")


def test_refit_keep_same_leaves_map_unchanged():
    from wsp import grid

    model = _student()
    batches = [torch.randint(0, VP, (4, 16)) for _ in range(2)]
    radii = [1.0] * (2 * LAYERS)
    radii[1] = 2.0
    new, rep = grid.refit_radii(model, radii, batches, extend="clamp", keep_same=True)
    assert torch.equal(new.layers[0].mlp.kan1.spline_weight, model.layers[0].mlp.kan1.spline_weight)
    assert not torch.equal(new.layers[0].mlp.kan2.spline_weight, model.layers[0].mlp.kan2.spline_weight)
    assert rep[0]["rel_err"] == 0.0
