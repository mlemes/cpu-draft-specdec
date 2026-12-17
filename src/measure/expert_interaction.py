"""Paired agreement contrast for shared vs routed experts at Q4 and Q8."""

from __future__ import annotations

from decimal import Decimal
from numbers import Real
from collections.abc import Mapping
from typing import Any

from measure.stats import bootstrap_ci


def _validate_fraction_map(name: str, values: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name} must be a mapping of prompt IDs to fractions")
    if not values:
        raise ValueError(f"{name} must not be empty")
    out: dict[str, float] = {}
    for key, raw in values.items():
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be prompt ID strings, got {key!r}")
        if isinstance(raw, bool) or not isinstance(raw, (Real, Decimal)):
            raise ValueError(f"{name}[{key!r}] must be numeric")
        if isinstance(raw, Decimal) and not raw.is_finite():
            raise ValueError(f"{name}[{key!r}] must be finite")
        if not 0 <= raw <= 1:
            raise ValueError(f"{name}[{key!r}] must be in [0, 1]")
        out[key] = float(raw)
    return out


def agreement_contrast(
    q4_shared: Mapping[str, float],
    q4_routed: Mapping[str, float],
    q8_shared: Mapping[str, float],
    q8_routed: Mapping[str, float],
) -> dict[str, tuple[float, float, float]]:
    """Return paired 95% CIs for Q4/Q8 routed-minus-shared gains and interaction.

    All four maps must cover the same non-empty set of prompt IDs. Per-ID
    values are ordered lexicographically by prompt ID; gains are in percentage
    points (100 * (routed - shared)), and the interaction is the Q4 gain minus
    the Q8 gain computed per prompt before bootstrapping.
    """
    q4s = _validate_fraction_map("q4_shared", q4_shared)
    q4r = _validate_fraction_map("q4_routed", q4_routed)
    q8s = _validate_fraction_map("q8_shared", q8_shared)
    q8r = _validate_fraction_map("q8_routed", q8_routed)

    ids = sorted(q4s)
    for name, mapping in (
        ("q4_routed", q4r),
        ("q8_shared", q8s),
        ("q8_routed", q8r),
    ):
        if set(mapping) != set(ids):
            missing = set(ids) - set(mapping)
            extra = set(mapping) - set(ids)
            raise ValueError(
                f"{name} prompt IDs do not match q4_shared "
                f"(missing={sorted(missing)}, extra={sorted(extra)})"
            )

    q4_gain = [100.0 * (q4r[i] - q4s[i]) for i in ids]
    q8_gain = [100.0 * (q8r[i] - q8s[i]) for i in ids]
    interaction = [a - b for a, b in zip(q4_gain, q8_gain)]

    return {
        "q4_gain_pp": bootstrap_ci(q4_gain),
        "q8_gain_pp": bootstrap_ci(q8_gain),
        "interaction_pp": bootstrap_ci(interaction),
    }
