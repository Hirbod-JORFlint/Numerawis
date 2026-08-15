"""Unit tests for the Numerawis LaTeX parsing subsystem."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from numerawis.models.errors import ModelValidationError


antlr4 = pytest.importorskip(
    "antlr4",
    reason="antlr4-python3-runtime is required for LaTeX parsing tests",
)


def _public_callables() -> dict[str, Callable[..., Any]]:
    """Return public callables exported by the LaTeX module."""
    from numerawis.parsing import latex

    return {
        name: value
        for name, value in vars(latex).items()
        if not name.startswith("_")
        and callable(value)
    }


def _find_parser() -> Callable[..., Any]:
    """Locate the conventional public LaTeX parsing callable."""
    candidates = (
        "parse_latex_expression",
        "parse_latex",
        "parse",
        "latex_to_expression",
        "from_latex",
    )

    public = _public_callables()

    for name in candidates:
        parser = public.get(name)

        if parser is not None:
            return parser

    pytest.fail(
        "The LaTeX module does not expose a recognized public parser "
        "callable."
    )


def test_latex_module_is_importable() -> None:
    """The LaTeX parsing module should be importable."""
    from numerawis.parsing import latex

    assert latex is not None


def test_latex_module_has_documentation() -> None:
    """The LaTeX parser should document its module-level purpose."""
    from numerawis.parsing import latex

    assert isinstance(
        latex.__doc__,
        str,
    )
    assert latex.__doc__.strip()


def test_latex_module_exposes_parser() -> None:
    """A public LaTeX parser callable should be available."""
    parser = _find_parser()

    assert callable(
        parser
    )


@pytest.mark.parametrize(
    "source",
    (
        r"x + 1",
        r"x^2 + 2x + 1",
        r"\frac{x^2}{2}",
        r"\sin(x)",
    ),
)
def test_common_latex_expressions_are_accepted(
    source: str,
) -> None:
    """Representative mathematical LaTeX expressions should parse."""
    parser = _find_parser()

    result = parser(
        source
    )

    assert result is not None


def test_latex_parser_is_deterministic() -> None:
    """Repeated parsing of identical LaTeX should be stable."""
    parser = _find_parser()

    source = r"\frac{x^2 + 1}{2}"

    first = parser(
        source
    )

    second = parser(
        source
    )

    assert first == second


@pytest.mark.parametrize(
    "source",
    (
        "",
        "   ",
    ),
)
def test_empty_latex_is_rejected(
    source: str,
) -> None:
    """Empty LaTeX input should not produce a mathematical expression."""
    parser = _find_parser()

    with pytest.raises(
        ModelValidationError,
    ):
        parser(
            source
        )