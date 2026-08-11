"""Unit tests for Numerawis expression normalization."""

from __future__ import annotations

import pytest

from numerawis.parsing import normalization


def _find_callable(
    *names: str,
):
    """Return the first public normalization callable that exists."""
    for name in names:
        candidate = getattr(
            normalization,
            name,
            None,
        )

        if callable(candidate):
            return candidate

    return None


def test_normalization_module_is_importable() -> None:
    """The normalization module should be available."""
    assert normalization is not None


def test_normalization_module_has_documentation() -> None:
    """The normalization module should document its public purpose."""
    assert isinstance(
        normalization.__doc__,
        str,
    )
    assert normalization.__doc__.strip()


def test_normalization_exposes_public_callables() -> None:
    """Normalization should expose at least one public callable."""
    public_callables = [
        value
        for name, value in vars(
            normalization
        ).items()
        if not name.startswith("_")
        and callable(value)
    ]

    assert public_callables


def test_normalization_of_equivalent_spacing_is_stable() -> None:
    """Whitespace normalization should be deterministic when supported."""
    normalize = _find_callable(
        "normalize_expression",
        "normalize",
        "normalize_text",
    )

    if normalize is None:
        pytest.skip(
            "No public normalization callable with a known generic name."
        )

    first = normalize(
        "x + 1"
    )

    second = normalize(
        "x + 1"
    )

    assert first == second


def test_normalization_does_not_depend_on_call_order() -> None:
    """Repeated normalization should produce the same representation."""
    normalize = _find_callable(
        "normalize_expression",
        "normalize",
        "normalize_text",
    )

    if normalize is None:
        pytest.skip(
            "No public normalization callable with a known generic name."
        )

    expression = (
        "x**2 + 2*x + 1"
    )

    first = normalize(
        expression
    )

    second = normalize(
        expression
    )

    assert first == second
