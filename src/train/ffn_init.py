"""Build the FFN-variant initialization checkpoint for experiment b10.

Takes a trained source checkpoint (the format ``_save_checkpoint`` in ``train.py`` writes),
keeps every tensor that is not part of an FFN and replaces all FFNs with freshly
initialized ones of a different ``ffn_type``. With ``--fit`` each new FFN is also trained
layer by layer to reproduce the source FFN output on source hidden states; this is the
``kan-bspline-fit`` initialization of ``experiments/stage-b-distillation/b10-kan-ffn``.

``--reset-ffn-norm`` additionally resets every FFN input RMSNorm gain
(``layers.{i}.post_attention_layernorm.weight``) to 1, so a freshly initialized FFN sees
unit-gain inputs instead of the source's learned gains (up to |w| = 191 in layer 11).
Combined with ``--fit`` the fit then feeds each destination FFN
``hidden * dst_gain / src_gain``, so the target (the source FFN output) is unchanged.

``--kan-range-p99`` sets ``config.kan_ranges`` of a ``bspline_kan`` checkpoint to the
per-map q=0.99 quantile of the absolute KAN inputs, measured on the same teacher data as
the fit before any fitting happens.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

if __name__ == "__main__":
    # Run as a script: drop src/train from sys.path so `train` resolves to the package, not this file.
    _here = str(_Path(__file__).resolve().parent)
    _sys.path[:] = [p for p in _sys.path if str(_Path(p or ".").resolve()) != _here]
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
from dataclasses import asdict
from collections.abc import Iterable
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from train.data import TeacherBatcher
from train.student import FFN_TYPES, Student, StudentConfig
from train.train import UsageError, _parse_data_spec, _sha256_file
from train.vprime import vprime_map

# Only these StudentConfig fields may be changed by --config. Attention, norm and
# embedding geometry must stay identical, otherwise no tensor could be copied.
ALLOWED_OVERRIDES = (
    "ffn_type",
    "ffn",
    "rational_groups",
    "rational_m",
    "rational_n",
    "kan_grid",
    "kan_order",
    "kan_range",
)

# Any parameter of an FFN block lives under "<layer>.mlp."; everything else is copied.
FFN_MARKER = ".mlp."

# Gain of the RMSNorm that feeds the FFN; --reset-ffn-norm sets these to 1.
FFN_NORM_SUFFIX = ".post_attention_layernorm.weight"

DEFAULT_FIT_TOKENS = 4_000_000
DEFAULT_FIT_STEPS = 1954  # two epochs over 4M tokens at 4 x 1024 tokens per batch
DEFAULT_FIT_LR = 3e-3
DEFAULT_FIT_BATCH_SEQS = 4
FIT_EVAL_BATCHES = 4
DEFAULT_RANGE_TOKENS = 4_000_000

# torch.quantile rejects inputs above 2**24 elements; stay below it to be safe.
TORCH_QUANTILE_LIMIT = 16_000_000


def _capture_ffn_io(model: Student, tokens: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run ``model`` without gradients and return per-layer (FFN input, FFN output)."""
    captured: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _hook(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> None:
        captured.append((args[0].detach(), output.detach()))

    handles = [layer.mlp.register_forward_hook(_hook) for layer in model.layers]
    try:
        with torch.no_grad():
            model(tokens)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(model.layers):
        raise RuntimeError(
            f"captured {len(captured)} FFN outputs for {len(model.layers)} layers"
        )
    return captured


def _rel_mse(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Return (squared-error sum, target squared sum) in float32."""
    pred_f = pred.float()
    target_f = target.float()
    return (
        float((pred_f - target_f).pow(2).sum().item()),
        float(target_f.pow(2).sum().item()),
    )


def _fit_inputs(hidden: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """Apply the per-layer fit input scale ``scale`` on ``hidden``'s device and dtype."""
    if scale is None:
        return hidden
    return hidden * scale.to(device=hidden.device, dtype=hidden.dtype)


def _fit_input_scale(src_ckpt: dict, dst: Student) -> list[torch.Tensor]:
    """Return per-layer ``dst_gain / src_gain`` for the FFN input RMSNorms."""
    src_state = src_ckpt["state_dict"]
    dst_state = dst.state_dict()
    scales: list[torch.Tensor] = []
    for layer in range(dst.cfg.n_layers):
        name = f"layers.{layer}{FFN_NORM_SUFFIX}"
        if name not in src_state or name not in dst_state:
            raise UsageError(f"Checkpoint has no {name!r}, needed to scale the fit inputs")
        src_gain = src_state[name].detach().to(device="cpu", dtype=torch.float32)
        dst_gain = dst_state[name].detach().to(device="cpu", dtype=torch.float32)
        if src_gain.numel() == 0 or float(src_gain.abs().min()) < 1e-6:
            raise UsageError(
                f"|{name}| has a gain below 1e-6; cannot build the fit input scale"
            )
        scales.append((dst_gain / src_gain).cpu())
    return scales


def fit_ffn_layerwise(
    src: Student,
    dst: Student,
    batches: Iterable[torch.Tensor],
    steps: int,
    lr: float,
    input_scale: list[torch.Tensor] | None = None,
) -> list[dict]:
    """Fit every ``dst.layers[l].mlp`` to the source FFN output of ``src``.

    ``batches`` yields int64 token tensors [B, T]. The first ``FIT_EVAL_BATCHES`` batches
    are held out and never trained on: they are only used to measure rel_mse, both before
    and after the fit. Up to ``steps`` further batches are kept and the fit cycles over
    that list, so each layer sees exactly ``steps`` Adam steps on mean squared error. If
    fewer than ``FIT_EVAL_BATCHES + 1`` batches are available there is nothing to hold
    out, so the fit runs on and rel_mse is measured on every available batch. Returns one
    ``{layer, rel_mse_before, rel_mse_after}`` record per layer, with
    rel_mse = MSE / mean(target**2) measured before and after the fit.

    ``input_scale`` is an optional list of ``n_layers`` 1-D tensors of size ``hidden``:
    layer ``l`` is then fed ``hidden * input_scale[l]`` (moved to the right device and
    dtype), both when measuring and when training. The target stays the source FFN
    output on the unscaled captured input.
    """
    if src.cfg.hidden != dst.cfg.hidden or src.cfg.n_layers != dst.cfg.n_layers:
        raise ValueError(
            "source and destination must share hidden and n_layers, got "
            f"{src.cfg.hidden}/{src.cfg.n_layers} and {dst.cfg.hidden}/{dst.cfg.n_layers}"
        )
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")

    iterator = iter(batches)
    eval_batches: list[torch.Tensor] = []
    for batch in iterator:
        eval_batches.append(torch.as_tensor(batch, dtype=torch.long))
        if len(eval_batches) >= FIT_EVAL_BATCHES:
            break

    train_batches: list[torch.Tensor] = []
    for batch in iterator:
        train_batches.append(torch.as_tensor(batch, dtype=torch.long))
        if len(train_batches) >= steps:
            break

    if not train_batches:
        # Fewer than FIT_EVAL_BATCHES + 1 batches: nothing left to hold out.
        train_batches = eval_batches
    if not train_batches:
        raise ValueError("no token batches were given")

    device = next(src.parameters()).device
    n_layers = src.cfg.n_layers
    scales: list[torch.Tensor | None]
    if input_scale is None:
        scales = [None] * n_layers
    else:
        if len(input_scale) != n_layers:
            raise ValueError(
                f"input_scale needs one tensor per layer ({n_layers}), got {len(input_scale)}"
            )
        scales = []
        for layer, scale in enumerate(input_scale):
            tensor = torch.as_tensor(scale, dtype=torch.float32).detach().reshape(-1)
            if tensor.numel() != src.cfg.hidden:
                raise ValueError(
                    f"input_scale[{layer}] must hold {src.cfg.hidden} values, got "
                    f"{tensor.numel()}"
                )
            scales.append(tensor.cpu())
    src.eval()
    dst.eval()

    def measure() -> list[float]:
        sq = [0.0] * n_layers
        sc = [0.0] * n_layers
        for tokens in eval_batches:
            captured = _capture_ffn_io(src, tokens.to(device))
            for layer in range(n_layers):
                hidden, target = captured[layer]
                with torch.no_grad():
                    pred = dst.layers[layer].mlp(_fit_inputs(hidden, scales[layer]))
                layer_sq, layer_sc = _rel_mse(pred, target)
                sq[layer] += layer_sq
                sc[layer] += layer_sc
        return [sq[layer] / max(sc[layer], 1e-12) for layer in range(n_layers)]

    before = measure()

    optimizers = [
        torch.optim.Adam(list(dst.layers[layer].mlp.parameters()), lr=lr)
        for layer in range(n_layers)
    ]
    for step in range(steps):
        tokens = train_batches[step % len(train_batches)].to(device)
        captured = _capture_ffn_io(src, tokens)
        for layer in range(n_layers):
            hidden, target = captured[layer]
            pred = dst.layers[layer].mlp(_fit_inputs(hidden, scales[layer]))
            loss = F.mse_loss(pred.float(), target.float())
            optimizers[layer].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[layer].step()

    after = measure()
    return [
        {"layer": layer, "rel_mse_before": before[layer], "rel_mse_after": after[layer]}
        for layer in range(n_layers)
    ]


def _quantile_abs(values: list[torch.Tensor], q: float) -> float:
    """Return the ``q``-quantile of the absolute values collected for one KAN map."""
    total = sum(int(value.numel()) for value in values)
    if total == 0:
        raise ValueError("no KAN inputs were captured")
    if total <= TORCH_QUANTILE_LIMIT:
        flat = torch.cat([value.reshape(-1) for value in values]).to(torch.float32)
        return float(torch.quantile(flat, q).item())
    import numpy as np

    flat_np = np.concatenate([value.reshape(-1).numpy() for value in values])
    return float(np.quantile(flat_np, q))


def kan_input_quantiles(
    model: Student,
    batches: Iterable[torch.Tensor],
    q: float = 0.99,
    sample_frac: float = 1.0,
    seed: int = 0,
) -> list[float]:
    """Return the ``q``-quantile of ``|input|`` for every KAN map of ``model``.

    ``sample_frac`` < 1 keeps a uniform random fraction of each batch's values (seeded
    by ``seed``), bounding memory: 4M tokens x 512 features would otherwise be about
    8 GB per map. The quantile is then estimated from that sample.

    ``batches`` yields int64 token tensors [B, T], moved to the model's device. The
    inputs of ``layers.{i}.mlp.kan1`` give index ``2*i`` and those of ``kan2`` index
    ``2*i + 1``; the quantile is taken over all positions and features of the map. The
    model runs under ``no_grad`` in eval mode and is restored afterwards; parameters are
    never written. Inputs are accumulated on the CPU in float32: up to
    ``TORCH_QUANTILE_LIMIT`` values the exact quantile comes from ``torch.quantile``,
    above it from ``numpy.quantile``.
    """
    if model.cfg.ffn_type != "bspline_kan":
        raise ValueError(
            "kan_input_quantiles needs ffn_type 'bspline_kan', got "
            f"{model.cfg.ffn_type!r}"
        )
    try:
        quantile = float(q)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"q must be a number in (0, 1], got {q!r}") from exc
    if not math.isfinite(quantile) or not 0.0 < quantile <= 1.0:
        raise ValueError(f"q must be finite and in (0, 1], got {quantile}")
    frac = float(sample_frac)
    if not math.isfinite(frac) or not 0.0 < frac <= 1.0:
        raise ValueError(f"sample_frac must be finite and in (0, 1], got {sample_frac}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    device = next(model.parameters()).device
    n_layers = len(model.layers)
    captured: list[list[torch.Tensor]] = [[] for _ in range(2 * n_layers)]

    def _make_hook(index: int):
        def _hook(module: torch.nn.Module, args: tuple) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            values = args[0].detach().abs().to(device="cpu", dtype=torch.float32).reshape(-1)
            if frac < 1.0:
                keep = max(1, int(round(values.numel() * frac)))
                values = values[torch.randperm(values.numel(), generator=gen)[:keep]]
            captured[index].append(values)

        return _hook

    handles = []
    for layer, block in enumerate(model.layers):
        handles.append(block.mlp.kan1.register_forward_pre_hook(_make_hook(2 * layer)))
        handles.append(block.mlp.kan2.register_forward_pre_hook(_make_hook(2 * layer + 1)))

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                tokens = torch.as_tensor(batch, dtype=torch.long).to(device)
                model(tokens)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return [_quantile_abs(values, quantile) for values in captured]


def _token_batches(
    ckpt: dict,
    data_specs: list[tuple[str, float]],
    batch_seqs: int,
    seed: int,
    token_budget: int,
) -> Iterable[torch.Tensor]:
    """Yield [B, T] token batches from ``data_specs`` until ``token_budget`` is reached."""
    n_vocab_in = int(StudentConfig(**ckpt["config"]).n_vocab_in)
    vmap_np = vprime_map([int(t) for t in ckpt["vprime"]], n_vocab_in)
    batcher = TeacherBatcher(data_specs, vmap_np, batch_seqs=batch_seqs, seed=int(seed))

    def _generate() -> Iterable[torch.Tensor]:
        seen = 0
        for batch in batcher:
            tokens = batch["tokens"]
            seen += int(tokens.shape[0] * tokens.shape[1])
            yield tokens
            if seen >= token_budget:
                return

    return _generate()


def _parse_overrides(raw_json: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise UsageError(f"Invalid --config JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise UsageError("--config must be a JSON object")
    unknown = sorted(set(parsed) - set(ALLOWED_OVERRIDES))
    if unknown:
        raise UsageError(
            f"Unsupported --config keys {unknown}; allowed keys are "
            f"{', '.join(ALLOWED_OVERRIDES)}"
        )
    return parsed


def _load_source(path: Path) -> dict:
    if not path.is_file():
        raise UsageError(f"Source checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - surfaced as a usage error
        raise UsageError(f"Failed to load source checkpoint {path}: {exc}") from exc
    if not isinstance(ckpt, dict) or not {"config", "state_dict", "vprime"} <= set(ckpt):
        raise UsageError(
            f"Malformed source checkpoint {path}: expected 'config', 'state_dict', 'vprime'"
        )
    if not isinstance(ckpt["config"], dict) or not isinstance(ckpt["state_dict"], dict):
        raise UsageError(f"Malformed source checkpoint {path}: config and state_dict must be dicts")
    return ckpt


def build_init_checkpoint(
    src_ckpt: dict,
    overrides: dict[str, object],
    seed: int,
    src_path: str,
    src_sha256: str,
    reset_ffn_norm: bool = False,
) -> tuple[dict, Student]:
    """Return (checkpoint dict, fresh Student with copied non-FFN tensors).

    With ``reset_ffn_norm`` the copied FFN input norm gains are replaced by 1.0 after the
    copy, so the new FFN is trained from unit-gain inputs.
    """
    try:
        src_cfg = StudentConfig(**src_ckpt["config"])
    except (TypeError, ValueError) as exc:
        raise UsageError(f"Source checkpoint config is not a valid StudentConfig: {exc}") from exc
    merged = {**asdict(src_cfg), **overrides}
    if merged.get("ffn_type") != "bspline_kan" and "kan_ranges" not in overrides:
        # Per-map radii only apply to B-spline KANs; do not inherit them into another FFN type.
        merged["kan_ranges"] = None
    new_cfg = StudentConfig(**merged)
    if new_cfg.ffn_type not in FFN_TYPES:
        raise UsageError(
            f"Unknown ffn_type {new_cfg.ffn_type!r}; expected one of {', '.join(FFN_TYPES)}"
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        try:
            dst = Student(new_cfg)
        except ValueError as exc:
            raise UsageError(f"Cannot build the requested Student: {exc}") from exc

    # Student's own init draws from the global RNG; the copy below overwrites every
    # non-FFN tensor, and the FFN keeps exactly this freshly initialized state.
    dst_state = {k: v.detach().clone() for k, v in dst.state_dict().items()}
    src_state = src_ckpt["state_dict"]

    # Check the whole non-FFN tensor set before copying anything, so a source that does
    # not fit the new geometry fails cleanly instead of being partially copied.
    missing = sorted(
        name for name in dst_state if FFN_MARKER not in name and name not in src_state
    )
    if missing:
        raise UsageError(
            "Source checkpoint is missing non-FFN tensors required by the new model: "
            + ", ".join(missing)
        )
    unexpected = sorted(
        name for name in src_state if FFN_MARKER not in name and name not in dst_state
    )
    if unexpected:
        raise UsageError(
            "Source checkpoint has non-FFN tensors with no counterpart in the new model: "
            + ", ".join(unexpected)
        )

    copied = 0
    for name, tensor in src_state.items():
        if FFN_MARKER in name:
            continue
        if tuple(tensor.shape) != tuple(dst_state[name].shape):
            raise UsageError(
                f"Shape mismatch for {name!r}: source {tuple(tensor.shape)} != "
                f"new model {tuple(dst_state[name].shape)}"
            )
        dst_state[name] = tensor.detach().to(torch.float32).cpu().clone()
        copied += 1
    if copied == 0:
        raise UsageError("Source checkpoint has no non-FFN tensors to copy")

    if reset_ffn_norm:
        reset = [name for name in dst_state if name.endswith(FFN_NORM_SUFFIX)]
        if not reset:
            raise UsageError(
                f"--reset-ffn-norm found no '*{FFN_NORM_SUFFIX}' tensors in the new model"
            )
        for name in reset:
            dst_state[name] = torch.ones(
                dst_state[name].shape, dtype=torch.float32, device=dst_state[name].device
            )
    dst.load_state_dict(dst_state, strict=True)

    out = dict(src_ckpt)
    out["config"] = asdict(new_cfg)
    out["state_dict"] = {k: v.detach().to(torch.float32).cpu() for k, v in dst.state_dict().items()}
    out["vprime"] = [int(token) for token in src_ckpt["vprime"]]
    out["step"] = 0
    out["ffn_init"] = {
        "src": src_path,
        "src_sha256": src_sha256,
        "overrides": dict(overrides),
        "seed": int(seed),
        "fit": None,
        "reset_ffn_norm": bool(reset_ffn_norm),
    }
    return out, dst


def _save_checkpoint(obj: dict, out_path: Path) -> None:
    """Write ``obj`` to ``out_path`` atomically: ``--out`` never exists half-written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a b10 FFN-variant init checkpoint from a trained Student checkpoint."
    )
    parser.add_argument("--src", required=True, help="Trained source checkpoint (.pt)")
    parser.add_argument("--config", required=True, help="JSON object of FFN overrides")
    parser.add_argument("--out", required=True, help="Output checkpoint (.pt, must not exist)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the fresh FFN init")
    parser.add_argument("--fit", action="store_true", help="Fit each new FFN to the source FFN")
    parser.add_argument(
        "--reset-ffn-norm",
        action="store_true",
        help="Set every layers.{i}.post_attention_layernorm.weight of the new model to 1.0",
    )
    parser.add_argument(
        "--fit-data",
        default=None,
        help="Teacher shard dirs as DIR:WEIGHT,... (same syntax as train.py --data)",
    )
    parser.add_argument(
        "--fit-tokens",
        type=int,
        default=DEFAULT_FIT_TOKENS,
        help=f"Token budget for the fit data (default {DEFAULT_FIT_TOKENS})",
    )
    parser.add_argument(
        "--fit-steps",
        type=int,
        default=DEFAULT_FIT_STEPS,
        help=f"Adam steps per layer for the fit (default {DEFAULT_FIT_STEPS})",
    )
    parser.add_argument(
        "--fit-lr",
        type=float,
        default=DEFAULT_FIT_LR,
        help=f"Adam learning rate for the fit (default {DEFAULT_FIT_LR})",
    )
    parser.add_argument(
        "--fit-batch-seqs",
        type=int,
        default=DEFAULT_FIT_BATCH_SEQS,
        help=f"Sequences per fit batch (default {DEFAULT_FIT_BATCH_SEQS})",
    )
    parser.add_argument(
        "--kan-range-p99",
        action="store_true",
        help=(
            "Set config.kan_ranges to the per-map q=0.99 quantile of |KAN input| "
            "(requires --fit-data and ffn_type bspline_kan)"
        ),
    )
    parser.add_argument(
        "--range-tokens",
        type=int,
        default=DEFAULT_RANGE_TOKENS,
        help=f"Token budget for --kan-range-p99 (default {DEFAULT_RANGE_TOKENS})",
    )
    parser.add_argument("--device", default="cpu", help="Torch device for the fit (default: cpu)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        src_path = Path(args.src)
        out_path = Path(args.out)
        if out_path.exists():
            raise UsageError(f"Output checkpoint already exists: {out_path}")
        ckpt = _load_source(src_path)
        overrides = _parse_overrides(args.config)
        if args.fit_tokens <= 0:
            raise UsageError(f"--fit-tokens must be positive, got {args.fit_tokens}")
        if args.fit_steps <= 0:
            raise UsageError(f"--fit-steps must be positive, got {args.fit_steps}")
        if not math.isfinite(args.fit_lr) or args.fit_lr <= 0.0:
            raise UsageError(f"--fit-lr must be finite and > 0, got {args.fit_lr}")
        if args.fit_batch_seqs <= 0:
            raise UsageError(f"--fit-batch-seqs must be positive, got {args.fit_batch_seqs}")
        if args.fit and not args.fit_data:
            raise UsageError("--fit requires --fit-data")
        if args.kan_range_p99 and not args.fit_data:
            raise UsageError("--kan-range-p99 requires --fit-data")
        if args.kan_range_p99 and args.range_tokens <= 0:
            raise UsageError(f"--range-tokens must be positive, got {args.range_tokens}")

        out, dst = build_init_checkpoint(
            ckpt,
            overrides,
            args.seed,
            str(src_path),
            _sha256_file(src_path),
            reset_ffn_norm=args.reset_ffn_norm,
        )

        if args.fit or args.kan_range_p99:
            data_specs = _parse_data_spec(args.fit_data)
        else:
            data_specs = []
        device = torch.device(args.device)

        if args.kan_range_p99:
            if out["config"]["ffn_type"] != "bspline_kan":
                raise UsageError(
                    "--kan-range-p99 requires ffn_type 'bspline_kan' in the new config, "
                    f"got {out['config']['ffn_type']!r}"
                )
            dst.to(device)
            ranges = kan_input_quantiles(
                dst,
                _token_batches(
                    ckpt,
                    data_specs,
                    args.fit_batch_seqs,
                    args.seed,
                    args.range_tokens,
                ),
                q=0.99,
                # Keep about 8M values per map (exact below that): 4M tokens x 512 features
                # would be 8 GB per map, 147 GB for all 24 maps.
                sample_frac=min(1.0, 8_000_000 / (args.range_tokens * max(out["config"]["hidden"], out["config"]["ffn"]))),
                seed=int(args.seed),
            )
            new_config = dict(out["config"])
            new_config["kan_ranges"] = list(ranges)
            try:
                dst = Student(StudentConfig(**new_config))
            except ValueError as exc:
                raise UsageError(f"Cannot build the requested Student: {exc}") from exc
            dst.load_state_dict(out["state_dict"], strict=True)
            dst.to(device)
            out["config"] = new_config
            out["state_dict"] = {
                k: v.detach().to(torch.float32).cpu() for k, v in dst.state_dict().items()
            }
            out["ffn_init"]["kan_ranges_p99"] = list(ranges)

        if args.fit:
            input_scale = None
            if args.reset_ffn_norm:
                input_scale = _fit_input_scale(ckpt, dst)
                out["ffn_init"]["fit_input_scale"] = "dst_gain/src_gain"
            src_model = Student(StudentConfig(**ckpt["config"]))
            src_model.load_state_dict(ckpt["state_dict"])
            src_model.to(device)
            dst.to(device)

            report = fit_ffn_layerwise(
                src_model,
                dst,
                _token_batches(
                    ckpt,
                    data_specs,
                    args.fit_batch_seqs,
                    args.seed,
                    args.fit_tokens,
                ),
                args.fit_steps,
                args.fit_lr,
                input_scale=input_scale,
            )
            out["state_dict"] = {
                k: v.detach().to(torch.float32).cpu() for k, v in dst.state_dict().items()
            }
            out["ffn_init"]["fit"] = report

        _save_checkpoint(out, out_path)
        print(
            f"wrote {out_path} (ffn_type={out['config']['ffn_type']}, ffn={out['config']['ffn']}, "
            f"fit={'yes' if args.fit else 'no'}, "
            f"reset_ffn_norm={'yes' if args.reset_ffn_norm else 'no'})"
        )
        return 0
    except UsageError as exc:
        print(f"error: {exc}", file=_sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - mirrors train.py's exit-code contract
        print(f"runtime error: {exc}", file=_sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
