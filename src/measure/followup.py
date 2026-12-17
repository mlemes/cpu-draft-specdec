"""Small standard-library helpers for follow-up coverage and completion scoring."""

from __future__ import annotations

import ast
import json
import re


def coverage(train, validation, k, *, min_train=30, min_validation=5):
    """Validate route counts for k routes (0..k-1); return None or raise ValueError."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if (
        isinstance(min_train, bool)
        or not isinstance(min_train, int)
        or min_train < 0
    ):
        raise ValueError("min_train must be a non-negative integer")
    if (
        isinstance(min_validation, bool)
        or not isinstance(min_validation, int)
        or min_validation < 0
    ):
        raise ValueError("min_validation must be a non-negative integer")

    train_counts = [0] * k
    validation_counts = [0] * k

    for sequence, counts in (
        (train, train_counts),
        (validation, validation_counts),
    ):
        for route in sequence:
            if isinstance(route, bool) or not isinstance(route, int):
                raise ValueError("route IDs must be integers")
            if route < 0 or route >= k:
                raise ValueError("route ID out of range")
            counts[route] += 1

    if any(count < min_train for count in train_counts):
        raise ValueError("train route coverage below min_train")
    if any(count < min_validation for count in validation_counts):
        raise ValueError("validation route coverage below min_validation")
    return None


def _unfence(text: str, tag: str) -> str:
    """Extract code from a single enclosing markdown fence, or reject malformed fences."""
    if not text.lstrip().startswith("```"):
        return text
    lines = text.strip().splitlines()
    if len(lines) < 2:
        raise ValueError("malformed fence")
    opening = re.fullmatch(r"```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*", lines[0].strip())
    if opening is None:
        raise ValueError("malformed fence")
    info = opening.group(1).lower()
    if info not in ("", tag):
        raise ValueError("malformed fence")
    if lines[-1].strip() != "```":
        raise ValueError("malformed fence")
    body = "\n".join(lines[1:-1])
    return body


def completion(domain, text, ended):
    """Score a completion as capped/pass/fail/unscored without executing code."""
    if not ended:
        return "capped"
    if domain not in ("json", "python"):
        return "unscored"
    try:
        body = _unfence(text, domain)
        if domain == "json":
            def _reject_constant(_value):
                raise ValueError("non-standard JSON constant")

            value = json.loads(body, parse_constant=_reject_constant)
            if not isinstance(value, dict):
                return "fail"
            return "pass"
        tree = ast.parse(body)
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "parse_record"
            ):
                return "pass"
        return "fail"
    except Exception:
        return "fail"


def score(domain, material, text, ended):
    """Check JSON values and the Python entry point. Never run model output."""
    status = completion(domain, text, ended)
    if status != 'pass':
        return status
    body = _unfence(text, domain)
    if domain == 'python':
        first = ast.parse(body).body[0]
        if (not isinstance(first, ast.FunctionDef) or first.name != 'parse_record'
                or len(first.args.args) != 1 or first.args.args[0].arg != 'line'
                or first.args.kwonlyargs or first.args.posonlyargs
                or first.args.vararg or first.args.kwarg or first.decorator_list
                or material in body):
            return 'fail'
        return 'signature_only'
    key, time, location, magnitude, depth = material.split(' | ')
    expected = dict(id=key, time_utc=time, location=location,
                    magnitude=float(magnitude.split()[1]), depth_km=float(depth.split()[1]))
    obj = json.loads(body)
    if (obj != expected or any(type(obj[k]) not in (float, int) for k in ('magnitude','depth_km'))
            or len(json.loads(body, object_pairs_hook=list)) != len(expected)):
        return 'fail'
    return 'fields_match'


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None
