"""Per-map support statistics and B-spline range refitting for a KAN student.

The KAN maps in :mod:`train.student` use one uniform B-spline radius ``rng`` per map.
Two operations live here:

* :func:`support_fractions` measures how much of a map's input mass sits in the fully
  supported interval ``[-rng, rng)``, in the partially supported wings and in the zero
  region beyond the outer knots.
* :func:`refit_radii` changes the radii of a copy of the model while keeping each map's
  old spline function on a sample of its inputs, by solving a small least-squares
  problem per input feature.  The original model is never modified.

The helper :func:`p99_radii` exposes the rule-based radius choice from
:func:`train.ffn_init.kan_input_quantiles`.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Iterable

import torch

from train.ffn_init import kan_input_quantiles
from train.student import Student, bspline_basis

_MAP_NAMES = ("kan1", "kan2")
_MAX_REL_ERR_CHUNK = 2048


def _require_bspline(model: Student) -> None:
    ffn_type = getattr(getattr(model, "cfg", None), "ffn_type", None)
    if ffn_type != "bspline_kan":
        raise ValueError(
            "this helper needs ffn_type 'bspline_kan', got " f"{ffn_type!r}"
        )


def _map_modules(model: Student):
    """Yield ``(layer, name, module)`` in dependency order."""
    for layer, block in enumerate(model.layers):
        for name in _MAP_NAMES:
            yield layer, name, getattr(block.mlp, name)


def _model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def _as_token_batch(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(batch, dtype=torch.long).to(device)


def _validate_new_ranges(
    new_ranges: Iterable[float], n_layers: int
) -> list[float]:
    try:
        values = [float(value) for value in new_ranges]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"new_ranges must be a sequence of numbers, got {new_ranges!r}"
        ) from exc
    expected = 2 * n_layers
    if len(values) != expected:
        raise ValueError(
            f"new_ranges needs exactly 2 * n_layers = {expected} values, "
            f"got {len(values)}"
        )
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError(f"new_ranges values must be finite and > 0, got {values}")
    return values


def support_fractions(
    model: Student, batches: Iterable[torch.Tensor]
) -> list[dict]:
    """Return full/partial/zero input fractions for every KAN map of ``model``.

    ``batches`` yields int64 token tensors ``[B, T]``, moved to the model's device.  The
    model runs under ``no_grad`` in eval mode and its training flag is restored in a
    ``finally`` block.  For each map with radius ``rng``, grid ``G`` and order ``k``,
    with ``h = 2 * rng / G``:

    * ``full``: ``-rng <= x < rng``;
    * ``zero``: ``x < -rng - k * h`` or ``x >= rng + k * h``;
    * ``partial``: everything else.

    Counts, not values, are accumulated.  The result is ordered layer 0 ``kan1``,
    layer 0 ``kan2``, layer 1 ``kan1``, ... and each dict has the keys ``layer``,
    ``map``, ``full``, ``partial`` and ``zero``.
    """
    _require_bspline(model)
    maps = list(_map_modules(model))
    counts = [[0, 0, 0, 0] for _ in maps]  # full, partial, zero, total
    handles = []

    def _make_hook(index: int, module: torch.nn.Module):
        def _hook(_module: torch.nn.Module, args: tuple) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            values = args[0].detach()
            rng = float(module.rng)
            h = 2.0 * rng / float(module.grid)
            low = -rng - float(module.order) * h
            high = rng + float(module.order) * h

            full = int(((values >= -rng) & (values < rng)).sum().item())
            zero = int(((values < low) | (values >= high)).sum().item())
            total = int(values.numel())
            counts[index][0] += full
            counts[index][1] += total - full - zero
            counts[index][2] += zero
            counts[index][3] += total

        return _hook

    for index, (_layer, _name, module) in enumerate(maps):
        handles.append(module.register_forward_pre_hook(_make_hook(index, module)))

    device = _model_device(model)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                model(_as_token_batch(batch, device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    result = []
    for (layer, name, _module), (full, partial, zero, total) in zip(maps, counts):
        denominator = total if total else 1
        result.append(
            {
                "layer": layer,
                "map": name,
                "full": full / denominator,
                "partial": partial / denominator,
                "zero": zero / denominator,
            }
        )
    return result


def _capture_samples(
    model: Student,
    batches: Iterable[torch.Tensor],
    max_samples: int,
) -> list[torch.Tensor]:
    """Return ``[N, features]`` CPU float32 samples for each KAN map."""
    maps = list(_map_modules(model))
    samples: list[list[torch.Tensor]] = [[] for _ in maps]
    totals = [0 for _ in maps]
    handles = []

    def _make_hook(index: int):
        def _hook(_module: torch.nn.Module, args: tuple) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            remaining = max_samples - totals[index]
            if remaining <= 0:
                return
            values = args[0].detach()
            flat = values.reshape(-1, values.shape[-1]).to(
                device="cpu", dtype=torch.float32
            )
            if flat.shape[0] > remaining:
                flat = flat[:remaining]
            samples[index].append(flat)
            totals[index] += int(flat.shape[0])

        return _hook

    for index, (_layer, _name, module) in enumerate(maps):
        handles.append(module.register_forward_pre_hook(_make_hook(index)))

    device = _model_device(model)
    try:
        with torch.no_grad():
            for batch in batches:
                model(_as_token_batch(batch, device))
                if max_samples > 0 and all(total >= max_samples for total in totals):
                    break
    finally:
        for handle in handles:
            handle.remove()

    return [
        torch.cat(parts, dim=0) if parts else torch.empty((0, 0), dtype=torch.float32)
        for parts in samples
    ]


def _relative_spline_error(
    samples: torch.Tensor,
    old_weight: torch.Tensor,
    new_weight: torch.Tensor,
    grid: int,
    order: int,
    old_rng: float,
    new_rng: float,
    extend: str = "none",
) -> float:
    """Return ``||new - target||^2 / max(||target||^2, 1e-30)`` for one map (see refit_radii)."""
    n_samples = int(samples.shape[0])
    if n_samples == 0:
        return 0.0
    n_features = int(samples.shape[1])
    squared_error = 0.0
    squared_old = 0.0

    for start in range(0, n_samples, _MAX_REL_ERR_CHUNK):
        chunk = samples[start : start + _MAX_REL_ERR_CHUNK].to(torch.float64)
        blocks_old = []
        blocks_new = []
        for feature in range(n_features):
            x_feature = chunk[:, feature]
            blocks_old.append(bspline_basis(_target_x(x_feature, old_rng, extend), grid, order, old_rng))
            blocks_new.append(bspline_basis(x_feature, grid, order, new_rng))
        flat_old = torch.cat(blocks_old, dim=-1)
        flat_new = torch.cat(blocks_new, dim=-1)
        old_out = flat_old @ old_weight.T
        new_out = flat_new @ new_weight.T
        difference = new_out - old_out
        squared_error += float(difference.pow(2).sum().item())
        squared_old += float(old_out.pow(2).sum().item())

    return squared_error / max(squared_old, 1e-30)


def _target_x(x: torch.Tensor, old_rng: float, extend: str) -> torch.Tensor:
    """Where the old spline is evaluated for the refit target.

    ``"none"``: at x itself, so the target is the trained function, which is exactly zero
    beyond the old support. ``"clamp"``: at x clipped to the old grid [-rng, rng), so the
    target continues the spline with its edge value outside the grid (the out-of-grid repair).
    """
    if extend == "none":
        return x
    if extend == "clamp":
        return x.clamp(min=-old_rng, max=old_rng * (1.0 - 1e-9))
    raise ValueError(f"extend must be 'none' or 'clamp', got {extend!r}")


def refit_radii(
    model: Student,
    new_ranges: Iterable[float],
    batches: Iterable[torch.Tensor],
    max_samples: int = 200_000,
    extend: str = "none",
    keep_same: bool = False,
) -> tuple[Student, list[dict]]:
    """Return a copy of ``model`` with new per-map radii and refitted spline weights.

    ``new_ranges`` has one radius per map in layer order, ``[kan1_0, kan2_0, ...]``.
    It must contain ``2 * n_layers`` finite positive values.  Samples of each map's
    input are taken from the original model's forward pass on ``batches``; at most
    ``max_samples`` positions after flattening ``[B, T]`` are kept per map.  For every
    input feature ``j`` the new coefficients solve ``B_new @ M_j ~= B_old`` in float64
    on the CPU (minimum-norm least squares), and the old-weight block is replaced by
    ``W_old[:, block_j] @ M_j.T``.  ``base_weight`` is untouched.

    The returned model is on the same device (and dtype) as ``model``.  The report
    contains one dict per map with ``layer``, ``map`` and ``rel_err``, where
    ``rel_err`` is the relative squared error of the new spline output against the old
    one on that map's samples.
    """
    _require_bspline(model)
    _target_x(torch.zeros(1), 1.0, extend)  # validate ``extend`` early
    ranges = _validate_new_ranges(new_ranges, len(model.layers))
    max_samples = int(max_samples)
    if max_samples < 0:
        raise ValueError(f"max_samples must be non-negative, got {max_samples}")

    parameter = next(model.parameters())
    old_cfg = model.cfg
    new_cfg = replace(old_cfg, kan_ranges=list(ranges))
    # Match the source dtype before loading, so every copied tensor is exact even for
    # non-float32 source models.  The refit itself still runs in float64 on the CPU.
    new_model = Student(new_cfg).to(dtype=parameter.dtype)
    new_model.load_state_dict(model.state_dict(), strict=True)

    samples_by_map = _capture_samples(model, batches, max_samples)

    maps = list(_map_modules(model))
    reports = []
    for index, ((layer, name, old_module), samples) in enumerate(
        zip(maps, samples_by_map)
    ):
        grid = int(old_module.grid)
        order = int(old_module.order)
        n_basis = grid + order
        old_rng = float(old_module.rng)
        new_rng = float(ranges[index])

        old_weight = (
            old_module.spline_weight.detach()
            .to(device="cpu", dtype=torch.float64)
            .clone()
        )
        new_weight = old_weight.clone()
        n_features = int(old_module.in_f)

        if samples.numel() == 0:
            samples = torch.empty((0, n_features), dtype=torch.float32)

        for feature in range(n_features):
            block = slice(feature * n_basis, (feature + 1) * n_basis)
            x_feature = samples[:, feature].to(torch.float64)
            if x_feature.numel() == 0 or (keep_same and new_rng == old_rng):
                # keep_same: a map given its current radius is left exactly as trained.
                transform = torch.eye(n_basis, dtype=torch.float64)
            else:
                basis_old = bspline_basis(_target_x(x_feature, old_rng, extend), grid, order, old_rng)
                basis_new = bspline_basis(x_feature, grid, order, new_rng)
                transform = torch.linalg.lstsq(
                    basis_new, basis_old, driver="gelsd"
                ).solution
            new_weight[:, block] = old_weight[:, block] @ transform.T

        new_module = getattr(new_model.layers[layer].mlp, name)
        with torch.no_grad():
            new_module.spline_weight.copy_(
                new_weight.to(
                    device=new_module.spline_weight.device,
                    dtype=new_module.spline_weight.dtype,
                )
            )

        rel_err = 0.0 if (keep_same and new_rng == old_rng) else _relative_spline_error(
            samples,
            old_weight,
            new_weight,
            grid,
            order,
            old_rng,
            new_rng,
            extend,
        )
        reports.append({"layer": layer, "map": name, "rel_err": rel_err})

    new_model.to(device=parameter.device, dtype=parameter.dtype)
    return new_model, reports


def p99_radii(model: Student, batches: Iterable[torch.Tensor]) -> list[float]:
    """Return the per-map q=0.99 quantile of ``|KAN input|`` (see ``train.ffn_init``)."""
    return kan_input_quantiles(model, batches, q=0.99)
