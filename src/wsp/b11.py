"""Glue for experiment b11: KAN grid repair, feedback scoring and the WSP arms.

The module is the only bridge between an editor sandbox and the project.  It reads
and writes student checkpoints, turns a candidate set of FFN tensors into a feedback
score, and produces the two human-readable digests the editor sees (``q1_digest``
for the KAN grid question, ``tensor_digest`` for weight statistics).

Everything that trains a model (``kd_reference``) touches only tensors whose name
contains ``".mlp."``; every other tensor in the checkpoint stays bit-identical.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from train.eval_alpha import DEFAULT_DOMAINS, evaluate
from train.student import Student, StudentConfig
from train.vprime import vprime_map
from wsp import grid

__all__ = [
    "load_ckpt",
    "save_ckpt",
    "build_model",
    "ffn_tensors",
    "with_ffn",
    "feedback_scorer",
    "parse_json_response",
    "parse_radii",
    "parse_q2",
    "answer_queries",
    "tensor_digest",
    "q1_digest",
    "q1_apply",
    "kd_reference",
]

_DIGITS = 4
_KAN_MAPS = ("kan1", "kan2")
_QUANTILES = ((0.50, "p50"), (0.90, "p90"), (0.95, "p95"),
              (0.99, "p99"), (0.999, "p99.9"))
_Q1_MAX_VALUES = 2_000_000
_Q1_SAMPLE_SEED = 0
_FENCE_RE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n?(.*?)```", re.S)


# --------------------------------------------------------------------------- #
# checkpoint io


def load_ckpt(path: str | os.PathLike[str]) -> dict:
    """Load a checkpoint on the CPU (full unpickling, no ``weights_only``)."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def save_ckpt(obj: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
    """Save ``obj`` atomically: write a sibling tmp file, fsync it, then rename."""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(dict(obj), fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


def build_model(ckpt: Mapping[str, Any]) -> Student:
    """Build the student described by ``ckpt`` in float32 eval mode."""
    cfg = StudentConfig(**dict(ckpt["config"]))
    model = Student(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dtype=torch.float32)
    model.eval()
    return model


def ffn_tensors(ckpt: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Clones of every ``state_dict`` entry whose name contains ``".mlp."``."""
    return {
        name: tensor.detach().clone()
        for name, tensor in ckpt["state_dict"].items()
        if ".mlp." in name
    }


def with_ffn(ckpt: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> dict:
    """A new checkpoint with the FFN entries of ``tensors`` in its state_dict.

    The top-level mapping and the state dict are both shallow-copied, so neither
    ``ckpt`` nor its state dict is mutated.  Unknown names raise ``ValueError``.
    """
    state = dict(ckpt["state_dict"])
    unknown = [name for name in tensors if name not in state]
    if unknown:
        raise ValueError(f"unknown state_dict entries: {sorted(unknown)}")
    for name, value in tensors.items():
        if isinstance(value, torch.Tensor):
            state[name] = value.detach().clone()
        else:
            state[name] = value
    out = dict(ckpt)
    out["state_dict"] = state
    return out


# --------------------------------------------------------------------------- #
# feedback scoring


def _agreement(results: Mapping[str, Any], domain: str) -> float:
    """The mean greedy agreement of one domain, whatever shape it is stored in."""
    entry = results.get(domain) or {}
    value = entry.get("greedy_agree", entry.get("agreement", 0.0))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else 0.0
    return float(value)


def feedback_scorer(
    ckpt: Mapping[str, Any],
    feedback_dir: str | os.PathLike[str],
    device: str = "cpu",
):
    """Return ``score(tensors) -> {domain: agreement}`` over the available domains."""
    directory = Path(feedback_dir)
    domains = [d for d in DEFAULT_DOMAINS if (directory / f"eval_{d}.jsonl").is_file()]
    vprime = [int(t) for t in ckpt["vprime"]]

    def score(tensors: Mapping[str, torch.Tensor]) -> dict[str, float]:
        model = build_model(with_ffn(ckpt, tensors)).to(torch.device(device))
        results = evaluate(model, vprime, directory, domains, device)
        return {domain: _agreement(results, domain) for domain in domains}

    return score


# --------------------------------------------------------------------------- #
# parsing


def _decode(text: str) -> Any:
    """The first JSON value that ``json.loads`` accepts in ``text``."""
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        return value
    raise ValueError("no JSON object found in the response")


def parse_json_response(text: str) -> dict:
    """The first JSON object in ``text``.

    Fenced blocks are tried first, in order; then every ``{`` position in the whole
    text is offered to ``json.JSONDecoder().raw_decode``.  ``ValueError`` if the
    response holds no usable object.
    """
    if not isinstance(text, str):
        raise ValueError(f"response must be a string, got {type(text).__name__}")
    for match in _FENCE_RE.finditer(text):
        try:
            obj = _decode(match.group(1))
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object found in the response")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_radii(text: str, n: int) -> list[float]:
    """``{"radii": [...]}`` as exactly ``n`` finite floats greater than zero."""
    obj = parse_json_response(text)
    if "radii" not in obj:
        raise ValueError("response has no 'radii' key")
    radii = obj["radii"]
    if isinstance(radii, (str, bytes)) or not isinstance(radii, (list, tuple)):
        raise ValueError(f"radii must be a list, got {radii!r}")
    if len(radii) != int(n):
        raise ValueError(f"radii needs exactly {int(n)} values, got {len(radii)}")
    out: list[float] = []
    for value in radii:
        if not _is_number(value):
            raise ValueError(f"radii entries must be numbers, got {value!r}")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"radii entries must be finite and > 0, got {value!r}")
        out.append(number)
    return out


def _range(raw: Any, what: str) -> tuple[int, int] | None:
    """A ``[start, end)`` pair of ints with ``start <= end``, or ``None``."""
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise ValueError(f"{what} must be a pair of ints or null, got {raw!r}")
    if len(raw) != 2 or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in raw
    ):
        raise ValueError(f"{what} must be exactly two ints, got {raw!r}")
    lo, hi = int(raw[0]), int(raw[1])
    if lo < 0 or hi < lo:
        raise ValueError(f"{what} must satisfy 0 <= start <= end, got {raw!r}")
    return lo, hi


def _range_size(span: tuple[int, int] | None) -> int:
    return 1 if span is None else int(span[1]) - int(span[0])


def parse_q2(
    text: str,
    max_candidates: int = 5,
    max_query_values: int = 2000,
) -> tuple[list[list[dict]], list[dict]]:
    """Parse candidate edits and optional queries, bounding the query budget.

    The query list is cut to its longest prefix whose cumulative size
    ``(rows[1] - rows[0]) * (cols[1] - cols[0])`` stays within
    ``max_query_values``; a null range counts as size one.
    """
    obj = parse_json_response(text)
    if "candidates" not in obj:
        raise ValueError("response has no 'candidates' key")
    candidates = obj["candidates"]
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, (list, tuple)):
        raise ValueError(f"candidates must be a list, got {candidates!r}")
    if len(candidates) > int(max_candidates):
        raise ValueError(
            f"too many candidates: {len(candidates)} > {int(max_candidates)}"
        )
    out_candidates: list[list[dict]] = []
    for group in candidates:
        if isinstance(group, (str, bytes)) or not isinstance(group, (list, tuple)):
            raise ValueError(f"each candidate must be a list of ops, got {group!r}")
        ops: list[dict] = []
        for op in group:
            if not isinstance(op, Mapping):
                raise ValueError(f"each op must be an object, got {op!r}")
            ops.append(dict(op))
        out_candidates.append(ops)

    raw_queries = obj.get("queries")
    queries: list[dict] = []
    if raw_queries is not None:
        if isinstance(raw_queries, (str, bytes)) or not isinstance(
            raw_queries, (list, tuple)
        ):
            raise ValueError(f"queries must be a list, got {raw_queries!r}")
        used = 0
        for query in raw_queries:
            if not isinstance(query, Mapping):
                raise ValueError(f"each query must be an object, got {query!r}")
            name = query.get("tensor")
            if not isinstance(name, str):
                raise ValueError(f"query tensor must be a string, got {name!r}")
            rows = _range(query.get("rows"), "rows")
            cols = _range(query.get("cols"), "cols")
            size = _range_size(rows) * _range_size(cols)
            if used + size > int(max_query_values):
                break
            used += size
            queries.append(
                {
                    "tensor": name,
                    "rows": None if rows is None else [rows[0], rows[1]],
                    "cols": None if cols is None else [cols[0], cols[1]],
                }
            )
    return out_candidates, queries


# --------------------------------------------------------------------------- #
# digests


def _fmt(value: float) -> str:
    number = float(value)
    if not math.isfinite(number):
        return "nan" if number != number else ("inf" if number > 0 else "-inf")
    return f"{number:.{_DIGITS}g}"


def _round(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        return number
    return float(f"{number:.{_DIGITS}g}")


def _round_nested(value: Any) -> Any:
    if isinstance(value, list):
        return [_round_nested(item) for item in value]
    return _round(value)


def _query_slice(tensor: torch.Tensor, query: Mapping[str, Any]) -> tuple:
    """Index tuple for one query plus the matching ``[rows][cols]`` label."""
    shape = tuple(int(d) for d in tensor.shape)
    if not shape:
        raise ValueError("tensor has no dimensions")
    rows = _range(query.get("rows"), "rows")
    cols = _range(query.get("cols"), "cols")
    r0, r1 = (0, shape[0]) if rows is None else rows
    if r1 > shape[0]:
        raise ValueError(f"rows out of bounds for dimension {shape[0]}")
    if len(shape) == 1:
        if cols is not None:
            raise ValueError("cols is not supported for a 1-D tensor")
        return ((slice(r0, r1),), f"[{r0}:{r1}]")
    c0, c1 = (0, shape[1]) if cols is None else cols
    if c1 > shape[1]:
        raise ValueError(f"cols out of bounds for dimension {shape[1]}")
    return (
        (slice(r0, r1), slice(c0, c1)),
        f"[{r0}:{r1}][{c0}:{c1}]",
    )


def answer_queries(tensors: Mapping[str, torch.Tensor], queries: Iterable[Mapping]) -> str:
    """One compact JSON line per query; unknown tensors and bad ranges are errors."""
    lines: list[str] = []
    for query in queries:
        name = query.get("tensor")
        if not isinstance(name, str) or name not in tensors:
            lines.append(f"{name}: error: unknown tensor {name!r}")
            continue
        tensor = tensors[name]
        if not isinstance(tensor, torch.Tensor):
            lines.append(f"{name}: error: not a tensor")
            continue
        try:
            index, label = _query_slice(tensor, query)
        except ValueError as exc:
            lines.append(f"{name}: error: {exc}")
            continue
        values = _round_nested(tensor[index].detach().cpu().tolist())
        payload = json.dumps(values, separators=(",", ":"))
        lines.append(f"{name}{label} = {payload}")
    return "\n".join(lines)


def _rms(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    return float(tensor.float().pow(2).mean().sqrt().item())


def tensor_digest(
    tensors: Mapping[str, torch.Tensor],
    parent: Mapping[str, torch.Tensor] | None,
) -> str:
    """One line per tensor: shape, rms, mean, min, max, drift from parent, changed frac."""
    lines: list[str] = []
    for name in tensors:
        tensor = tensors[name].detach().float()
        shape = "(" + ",".join(str(int(d)) for d in tensor.shape) + ")"
        if tensor.numel() == 0:
            lines.append(f"{name} shape={shape} empty")
            continue
        rms = _rms(tensor)
        mean = float(tensor.mean().item())
        low = float(tensor.min().item())
        high = float(tensor.max().item())
        base = None if parent is None else parent.get(name)
        if base is None:
            drift, changed = rms, 1.0
        else:
            diff = tensor - base.detach().float()
            drift = _rms(diff)
            changed = float((diff != 0).float().mean().item())
        lines.append(
            f"{name} shape={shape} rms={_fmt(rms)} mean={_fmt(mean)} "
            f"min={_fmt(low)} max={_fmt(high)} drms={_fmt(drift)} "
            f"changed={_fmt(changed)}"
        )
    return "\n".join(lines)


def _map_modules(model: Student):
    for layer, block in enumerate(model.layers):
        for name in _KAN_MAPS:
            yield layer, name, getattr(block.mlp, name)


def _collect_abs_inputs(
    model: Student,
    batches: Sequence[torch.Tensor],
    limit: int = _Q1_MAX_VALUES,
    seed: int = _Q1_SAMPLE_SEED,
) -> list[torch.Tensor]:
    """Per-map uniform subsample (at most ``limit`` values) of ``|KAN input|``."""
    maps = list(_map_modules(model))
    parts: list[list[torch.Tensor]] = [[] for _ in maps]
    totals = [0 for _ in maps]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    handles = []

    def _make_hook(index: int):
        def _hook(_module: torch.nn.Module, args: tuple) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            remaining = int(limit) - totals[index]
            if remaining <= 0:
                return
            flat = args[0].detach().reshape(-1).float().cpu().abs()
            if flat.numel() > remaining:
                order = torch.randperm(flat.numel(), generator=generator)[:remaining]
                order = torch.sort(order).values
                flat = flat[order]
            if flat.numel() == 0:
                return
            parts[index].append(flat)
            totals[index] += int(flat.numel())

        return _hook

    for index, (_layer, _name, module) in enumerate(maps):
        handles.append(module.register_forward_pre_hook(_make_hook(index)))

    device = next(model.parameters()).device
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                model(torch.as_tensor(batch, dtype=torch.long).to(device))
                if all(total >= int(limit) for total in totals):
                    break
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return [
        torch.cat(chunks) if chunks else torch.zeros(0, dtype=torch.float32)
        for chunks in parts
    ]


def _quantile_line(values: torch.Tensor) -> str:
    if values.numel() == 0:
        stats = [0.0 for _ in _QUANTILES] + [0.0]
    else:
        quantiles = torch.quantile(
            values, torch.tensor([q for q, _ in _QUANTILES], dtype=torch.float32)
        )
        stats = [float(x) for x in quantiles.tolist()] + [float(values.max().item())]
    labels = [label for _, label in _QUANTILES] + ["max"]
    return " ".join(f"{label}={_fmt(value)}" for label, value in zip(labels, stats))


def q1_digest(ckpt: Mapping[str, Any], batches: Iterable[torch.Tensor]) -> str:
    """Per-map support, input quantiles, radius, step and basis-weight RMS.

    One line per KAN map in layer order.  The input quantiles come from forward
    pre-hooks on each map with a seeded uniform subsample of at most two million
    values per map; ``sw_rms`` is the RMS of ``spline_weight`` per basis index.
    """
    batch_list = [torch.as_tensor(batch, dtype=torch.long) for batch in batches]
    model = build_model(ckpt)
    supports = grid.support_fractions(model, batch_list)
    samples = _collect_abs_inputs(model, batch_list)

    lines: list[str] = []
    for support, values, (layer, name, module) in zip(
        supports, samples, _map_modules(model)
    ):
        rng = float(module.rng)
        grid_size = int(module.grid)
        order = int(module.order)
        h = 2.0 * rng / float(grid_size)
        weight = module.spline_weight.detach().float().reshape(
            int(module.out_f), int(module.in_f), grid_size + order
        )
        basis_rms = weight.pow(2).mean(dim=(0, 1)).sqrt().tolist()
        lines.append(
            f"L{int(support['layer'])}.{support['map']} rng={_fmt(rng)} "
            f"h={_fmt(h)} full={_fmt(support['full'])} "
            f"partial={_fmt(support['partial'])} zero={_fmt(support['zero'])} "
            f"|x| {_quantile_line(values)} "
            f"sw_rms=[{','.join(_fmt(v) for v in basis_rms)}]"
        )
    return "\n".join(lines)


def q1_apply(
    ckpt: Mapping[str, Any],
    radii: Sequence[float],
    batches: Iterable[torch.Tensor],
    max_samples: int = 200_000,
    extend: str = "none",
    keep_same: bool = False,
) -> tuple[dict, list[dict]]:
    """Refit the KAN splines to ``radii`` and persist the new state and config.

    ``extend`` is passed to ``grid.refit_radii``: b11 Q1 uses ``"clamp"`` (the refit target
    continues each spline with its edge value outside the old grid)."""
    try:
        new_ranges = [float(value) for value in radii]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"radii must be a sequence of numbers, got {radii!r}") from exc
    model = build_model(ckpt)
    new_model, report = grid.refit_radii(model, new_ranges, batches, max_samples, extend, keep_same)
    new_ckpt = dict(ckpt)
    cfg = dict(ckpt.get("config") or {})
    cfg["kan_ranges"] = new_ranges
    new_ckpt["config"] = cfg
    new_ckpt["state_dict"] = {
        name: tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        for name, tensor in new_model.state_dict().items()
    }
    return new_ckpt, report


# --------------------------------------------------------------------------- #
# knowledge distillation reference


def _feedback_rows(feedback_dir: str | os.PathLike[str]) -> list[dict]:
    directory = Path(feedback_dir)
    rows: list[dict] = []
    for domain in DEFAULT_DOMAINS:
        path = directory / f"eval_{domain}.jsonl"
        if not path.is_file():
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row.setdefault("domain", domain)
                rows.append(row)
    return rows


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _lookup(mapping: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Map target ids to V' indices on the CPU, ``-1`` outside the table."""
    out = torch.full_like(ids, -1)
    in_range = (ids >= 0) & (ids < int(mapping.numel()))
    if bool(in_range.any()):
        out[in_range] = mapping[ids[in_range]]
    return out


def _kd_example(
    row: Mapping[str, Any],
    max_seq: int,
    mapping: torch.Tensor,
) -> dict | None:
    """Pre-computed input tokens, teacher V' indices and teacher probabilities."""
    prompt = [int(t) for t in _as_list(row.get("prompt_tokens"))]
    gen = [int(t) for t in _as_list(row.get("gen_tokens"))]
    n_gen = len(gen)
    if n_gen == 0:
        return None
    full = prompt + gen[:-1]
    if not full:
        return None
    input_ids = full[-int(max_seq):]
    kept = min(n_gen, len(input_ids))

    raw_ids = _as_list(row.get("top_ids"))[-kept:]
    raw_logp = _as_list(row.get("top_logp"))[-kept:]
    if len(raw_ids) != kept or len(raw_logp) != kept:
        raise ValueError(
            f"top_ids/top_logp must have one row per generated token: "
            f"{len(raw_ids)}/{len(raw_logp)} != {kept}"
        )
    id_rows = [[int(v) for v in _as_list(entry)] for entry in raw_ids]
    logp_rows = [[float(v) for v in _as_list(entry)] for entry in raw_logp]
    width = max((len(entry) for entry in id_rows), default=0)
    if width == 0:
        return None

    ids = torch.full((kept, width), -1, dtype=torch.long)
    probs = torch.zeros((kept, width), dtype=torch.float32)
    for index, (id_row, logp_row) in enumerate(zip(id_rows, logp_rows)):
        if len(id_row) != len(logp_row):
            raise ValueError(
                f"top_ids and top_logp widths differ at position {index}: "
                f"{len(id_row)} != {len(logp_row)}"
            )
        if not id_row:
            continue
        ids[index, : len(id_row)] = torch.tensor(id_row, dtype=torch.long)
        probs[index, : len(logp_row)] = torch.tensor(
            [math.exp(value) for value in logp_row], dtype=torch.float32
        )

    return {
        "input": torch.tensor(input_ids, dtype=torch.long),
        "kept": kept,
        "vidx": _lookup(mapping, ids),
        "p": probs,
    }


def _kd_loss(
    logits: torch.Tensor, vidx: torch.Tensor, probs: torch.Tensor
) -> torch.Tensor | None:
    """Forward KL from the renormalised teacher top-k to the student over V'."""
    log_s = F.log_softmax(logits.float(), dim=-1)
    valid = vidx >= 0
    gathered = torch.gather(log_s, dim=-1, index=vidx.clamp(min=0))
    p_k = torch.where(valid, probs, torch.zeros_like(probs))
    total = p_k.sum(dim=-1)
    mask = total > 0
    if not bool(mask.any()):
        return None
    p_norm = p_k / total.clamp(min=1e-30).unsqueeze(-1)
    terms = torch.where(valid, p_norm * gathered, torch.zeros_like(gathered))
    return (-terms.sum(dim=-1))[mask].mean()


def kd_reference(
    ckpt: Mapping[str, Any],
    feedback_dir: str | os.PathLike[str],
    seed: int,
    steps: int = 50,
    batch: int = 6,
    lr: float = 1e-4,
    device: str = "cpu",
) -> dict:
    """Train only the FFN parameters on teacher top-k rows and return a new checkpoint.

    The objective is the forward KL of the teacher's renormalised top-k distribution
    against the student's log-softmax over V' (with the full log-normaliser), over
    the generated positions of the feedback rows.  Rows are sampled with
    ``random.Random(seed)`` and torch is seeded with ``seed``, so the result is
    deterministic per seed.  Every tensor whose name lacks ``".mlp."`` stays
    bit-identical to ``ckpt``.
    """
    steps = int(steps)
    batch = int(batch)
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if batch <= 0:
        raise ValueError(f"batch must be positive, got {batch}")

    torch.manual_seed(int(seed))
    dev = torch.device(device)
    model = build_model(ckpt).to(dev)
    cfg = model.cfg
    mapping = torch.from_numpy(
        vprime_map([int(t) for t in ckpt["vprime"]], int(cfg.n_vocab_in))
    ).to(dtype=torch.long)

    examples = []
    for row in _feedback_rows(feedback_dir):
        example = _kd_example(row, int(cfg.max_seq), mapping)
        if example is not None:
            examples.append(example)

    params = []
    for name, param in model.named_parameters():
        trainable = ".mlp." in name
        param.requires_grad_(trainable)
        if trainable:
            params.append(param)

    rng = random.Random(int(seed))
    if examples and params:
        optimizer = torch.optim.Adam(params, lr=float(lr))
        for _step in range(steps):
            if len(examples) >= batch:
                picked = rng.sample(examples, batch)
            else:
                picked = rng.choices(examples, k=batch)
            optimizer.zero_grad(set_to_none=True)
            for example in picked:
                tokens = example["input"].unsqueeze(0).to(dev)
                logits = model(tokens)[0, -int(example["kept"]):, :]
                loss = _kd_loss(
                    logits,
                    example["vidx"].to(dev),
                    example["p"].to(dev),
                )
                if loss is None:
                    continue
                (loss / float(len(picked))).backward()
            optimizer.step()

    trained = {
        name: param.detach().to(device="cpu", dtype=torch.float32).clone()
        for name, param in model.named_parameters()
        if ".mlp." in name
    }
    out = with_ffn(ckpt, trained)
    out["kd_reference"] = {
        "seed": int(seed),
        "steps": steps,
        "batch": batch,
        "lr": float(lr),
        "n_rows": len(examples),
    }
    return out
