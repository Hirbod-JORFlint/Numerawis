"""Parsing utilities for mathematical expressions.

The :mod:`numerawis.parsing` package converts textual mathematical input into
structured, backend-independent representations.

Parsing is intentionally kept below the engine layer:

    text
      │
      ▼
  parsing
      │
      ▼
  models
      │
      ▼
  engines

The package initializer does not import computational engines. This prevents
circular dependencies and keeps parsing usable independently of optional
backend packages.
"""

from __future__ import annotations

from numerawis.parsing import expressions
from numerawis.parsing import latex
from numerawis.parsing import normalization
from numerawis.parsing.expressions import (
    ParsedExpression,
    parse_expression,
)

__all__ = [
    "ParsedExpression",
    "expressions",
    "latex",
    "normalization",
    "parse_expression",
]
