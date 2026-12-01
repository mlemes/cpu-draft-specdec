"""ml-referee codec and sealed evaluator.

The evaluator is copied into a sealed store and run as a standalone script, so
it must not import anything from this package.  ``codec`` is used by the
predictor, which runs from the repository.
"""

from __future__ import annotations

__all__: list[str] = []
