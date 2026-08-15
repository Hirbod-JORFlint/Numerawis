"""Reusable validation utilities for Numerawis.

The validation layer centralizes common argument checks used by mathematical
tools, engines, verification components, and server-facing interfaces.

Validation failures use the canonical :class:`ValidationError` from the
Numerawis model layer so that callers receive consistent error information
regardless of which subsystem rejected an input.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from typing import Any, TypeVar

from numerawis.models.errors import ValidationError

T = TypeVar("T")


def require(
    condition: bool,
    message: str,
    *,
    operation: str = "validation",
    parameter: str | None = None,
    cause: str | None = None,
) -> None:
    """Require a condition to be true.

    Parameters
    ----------
    condition:
        Boolean validation condition.
    message:
        Human-readable validation error.
    operation:
        Name of the operation performing validation.
    parameter:
        Parameter associated with the failure.
    cause:
        Optional underlying cause.
    """
    if condition:
        return

    raise ValidationError(
        message,
        operation=operation,
        parameter=parameter,
        cause=cause,
    )


def require_not_none(
    value: T | None,
    *,
    name: str,
    operation: str = "validation",
) -> T:
    """Require a value to be non-``None``.

    Parameters
    ----------
    value:
        Value to check.
    name:
        Parameter name.
    operation:
        Operation performing validation.

    Returns
    -------
    T
        The original value.
    """
    if value is None:
        raise ValidationError(
            f"{name} must not be None.",
            operation=operation,
            parameter=name,
        )

    return value


def require_string(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    allow_empty: bool = False,
    strip: bool = False,
) -> str:
    """Validate and return a string.

    Parameters
    ----------
    value:
        Value to validate.
    name:
        Parameter name.
    operation:
        Operation performing validation.
    allow_empty:
        Whether an empty string is valid.
    strip:
        Whether leading and trailing whitespace should be removed before
        returning the value.

    Returns
    -------
    str
        Validated string.
    """
    if not isinstance(
        value,
        str,
    ):
        raise ValidationError(
            f"{name} must be a string.",
            operation=operation,
            parameter=name,
        )

    result = (
        value.strip()
        if strip
        else value
    )

    if (
        not allow_empty
        and not result
    ):
        raise ValidationError(
            f"{name} must not be empty.",
            operation=operation,
            parameter=name,
        )

    return result


def require_non_empty_string(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
) -> str:
    """Validate a non-empty string after whitespace normalization."""
    return require_string(
        value,
        name=name,
        operation=operation,
        allow_empty=False,
        strip=True,
    )


def require_number(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    finite: bool = False,
) -> Real:
    """Validate a real numeric value.

    Boolean values are deliberately rejected even though Python considers
    ``bool`` a subclass of ``int``.

    Parameters
    ----------
    value:
        Value to validate.
    name:
        Parameter name.
    operation:
        Operation performing validation.
    finite:
        Whether the value must be finite.

    Returns
    -------
    numbers.Real
        Validated numeric value.
    """
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            Real,
        )
    ):
        raise ValidationError(
            f"{name} must be a real number.",
            operation=operation,
            parameter=name,
        )

    if (
        finite
        and not isfinite(
            float(value)
        )
    ):
        raise ValidationError(
            f"{name} must be finite.",
            operation=operation,
            parameter=name,
        )

    return value


def require_finite_number(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
) -> Real:
    """Validate a finite real number."""
    return require_number(
        value,
        name=name,
        operation=operation,
        finite=True,
    )


def require_integer(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
) -> int:
    """Validate an integer value.

    Parameters
    ----------
    value:
        Value to validate.
    name:
        Parameter name.
    operation:
        Operation performing validation.

    Returns
    -------
    int
        Validated integer.
    """
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            Integral,
        )
    ):
        raise ValidationError(
            f"{name} must be an integer.",
            operation=operation,
            parameter=name,
        )

    return int(
        value
    )


def require_positive_integer(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
) -> int:
    """Validate a strictly positive integer."""
    integer = require_integer(
        value,
        name=name,
        operation=operation,
    )

    if integer <= 0:
        raise ValidationError(
            f"{name} must be greater than zero.",
            operation=operation,
            parameter=name,
        )

    return integer


def require_non_negative_integer(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
) -> int:
    """Validate a non-negative integer."""
    integer = require_integer(
        value,
        name=name,
        operation=operation,
    )

    if integer < 0:
        raise ValidationError(
            f"{name} must be non-negative.",
            operation=operation,
            parameter=name,
        )

    return integer


def require_positive_number(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    finite: bool = True,
) -> Real:
    """Validate a strictly positive real number."""
    number = require_number(
        value,
        name=name,
        operation=operation,
        finite=finite,
    )

    if number <= 0:
        raise ValidationError(
            f"{name} must be greater than zero.",
            operation=operation,
            parameter=name,
        )

    return number


def require_non_negative_number(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    finite: bool = True,
) -> Real:
    """Validate a non-negative real number."""
    number = require_number(
        value,
        name=name,
        operation=operation,
        finite=finite,
    )

    if number < 0:
        raise ValidationError(
            f"{name} must be non-negative.",
            operation=operation,
            parameter=name,
        )

    return number


def require_sequence(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    allow_empty: bool = True,
) -> Sequence[Any]:
    """Validate a sequence.

    Strings and bytes are rejected because treating them as mathematical
    sequences is usually an accidental API misuse.

    Parameters
    ----------
    value:
        Value to validate.
    name:
        Parameter name.
    operation:
        Operation performing validation.
    allow_empty:
        Whether an empty sequence is valid.

    Returns
    -------
    collections.abc.Sequence
        Validated sequence.
    """
    if (
        isinstance(
            value,
            str,
        )
        or isinstance(
            value,
            bytes,
        )
        or not isinstance(
            value,
            Sequence,
        )
    ):
        raise ValidationError(
            f"{name} must be a sequence.",
            operation=operation,
            parameter=name,
        )

    if (
        not allow_empty
        and len(value) == 0
    ):
        raise ValidationError(
            f"{name} must not be empty.",
            operation=operation,
            parameter=name,
        )

    return value


def require_collection(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    allow_empty: bool = True,
) -> Collection[Any]:
    """Validate a general collection."""
    if not isinstance(
        value,
        Collection,
    ):
        raise ValidationError(
            f"{name} must be a collection.",
            operation=operation,
            parameter=name,
        )

    if (
        not allow_empty
        and len(value) == 0
    ):
        raise ValidationError(
            f"{name} must not be empty.",
            operation=operation,
            parameter=name,
        )

    return value


def require_mapping(
    value: Any,
    *,
    name: str,
    operation: str = "validation",
    allow_empty: bool = True,
) -> Mapping[Any, Any]:
    """Validate a mapping."""
    if not isinstance(
        value,
        Mapping,
    ):
        raise ValidationError(
            f"{name} must be a mapping.",
            operation=operation,
            parameter=name,
        )

    if (
        not allow_empty
        and not value
    ):
        raise ValidationError(
            f"{name} must not be empty.",
            operation=operation,
            parameter=name,
        )

    return value


def require_choice(
    value: T,
    choices: Collection[T],
    *,
    name: str,
    operation: str = "validation",
) -> T:
    """Require that a value belongs to a finite set of choices.

    Parameters
    ----------
    value:
        Candidate value.
    choices:
        Accepted values.
    name:
        Parameter name.
    operation:
        Operation performing validation.

    Returns
    -------
    T
        The validated value.
    """
    if value not in choices:
        raise ValidationError(
            f"{name} must be one of {tuple(choices)!r}; "
            f"received {value!r}.",
            operation=operation,
            parameter=name,
        )

    return value


def require_range(
    value: Any,
    *,
    name: str,
    minimum: Real | None = None,
    maximum: Real | None = None,
    inclusive_minimum: bool = True,
    inclusive_maximum: bool = True,
    operation: str = "validation",
) -> Real:
    """Validate that a number lies within a specified interval.

    Parameters
    ----------
    value:
        Numeric value.
    name:
        Parameter name.
    minimum:
        Optional lower bound.
    maximum:
        Optional upper bound.
    inclusive_minimum:
        Whether the lower bound is inclusive.
    inclusive_maximum:
        Whether the upper bound is inclusive.
    operation:
        Operation performing validation.

    Returns
    -------
    numbers.Real
        Validated value.
    """
    number = require_finite_number(
        value,
        name=name,
        operation=operation,
    )

    if (
        minimum is not None
        and maximum is not None
        and minimum > maximum
    ):
        raise ValidationError(
            "minimum cannot be greater than maximum.",
            operation=operation,
            parameter=name,
        )

    if minimum is not None:
        lower_valid = (
            number >= minimum
            if inclusive_minimum
            else number > minimum
        )

        if not lower_valid:
            relation = (
                ">="
                if inclusive_minimum
                else ">"
            )

            raise ValidationError(
                f"{name} must be {relation} {minimum}.",
                operation=operation,
                parameter=name,
            )

    if maximum is not None:
        upper_valid = (
            number <= maximum
            if inclusive_maximum
            else number < maximum
        )

        if not upper_valid:
            relation = (
                "<="
                if inclusive_maximum
                else "<"
            )

            raise ValidationError(
                f"{name} must be {relation} {maximum}.",
                operation=operation,
                parameter=name,
            )

    return number


def validate_same_length(
    *values: Sequence[Any],
    names: Sequence[str] | None = None,
    operation: str = "validation",
) -> None:
    """Require multiple sequences to have identical lengths.

    Parameters
    ----------
    values:
        Sequences to compare.
    names:
        Optional sequence names used in the error message.
    operation:
        Operation performing validation.
    """
    if len(values) < 2:
        return

    if (
        names is not None
        and len(names) != len(values)
    ):
        raise ValidationError(
            "names must have the same length as values.",
            operation=operation,
            parameter="names",
        )

    lengths = [
        len(value)
        for value in values
    ]

    if len(set(lengths)) == 1:
        return

    if names is None:
        labels = [
            f"value_{index}"
            for index in range(
                len(values)
            )
        ]
    else:
        labels = list(
            names
        )

    details = ", ".join(
        f"{label}={length}"
        for label, length in zip(
            labels,
            lengths,
            strict=True,
        )
    )

    raise ValidationError(
        f"Sequences must have equal lengths; {details}.",
        operation=operation,
    )


def validate_dimension(
    shape: Sequence[int],
    *,
    expected: int,
    name: str = "shape",
    operation: str = "validation",
) -> tuple[int, ...]:
    """Validate that a shape has a specified number of dimensions.

    Parameters
    ----------
    shape:
        Shape sequence.
    expected:
        Required number of dimensions.
    name:
        Parameter name.
    operation:
        Operation performing validation.

    Returns
    -------
    tuple[int, ...]
        Validated shape.
    """
    require_non_negative_integer(
        expected,
        name="expected",
        operation=operation,
    )

    normalized = tuple(
        require_non_negative_integer(
            dimension,
            name=f"{name}[{index}]",
            operation=operation,
        )
        for index, dimension in enumerate(
            shape
        )
    )

    if len(normalized) != expected:
        raise ValidationError(
            f"{name} must have {expected} dimensions; "
            f"received {len(normalized)}.",
            operation=operation,
            parameter=name,
        )

    return normalized


__all__ = [
    "require",
    "require_choice",
    "require_collection",
    "require_finite_number",
    "require_integer",
    "require_mapping",
    "require_non_empty_string",
    "require_non_negative_integer",
    "require_non_negative_number",
    "require_not_none",
    "require_number",
    "require_positive_integer",
    "require_positive_number",
    "require_range",
    "require_sequence",
    "require_string",
    "validate_dimension",
    "validate_same_length",
]
