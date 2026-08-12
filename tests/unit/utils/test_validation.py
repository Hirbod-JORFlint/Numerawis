"""Unit tests for the Numerawis validation utilities."""

from __future__ import annotations

import math

import pytest

from numerawis.models.errors import ValidationError
from numerawis.utils.validation import (
    require,
    require_choice,
    require_collection,
    require_finite_number,
    require_integer,
    require_mapping,
    require_non_empty_string,
    require_non_negative_integer,
    require_non_negative_number,
    require_not_none,
    require_number,
    require_positive_integer,
    require_positive_number,
    require_range,
    require_sequence,
    require_string,
    validate_dimension,
    validate_same_length,
)


def test_require_accepts_true_condition() -> None:
    """A true condition should not raise."""
    require(
        True,
        "should not fail",
    )


def test_require_rejects_false_condition() -> None:
    """A false condition should raise the canonical validation error."""
    with pytest.raises(
        ValidationError,
        match="invalid",
    ):
        require(
            False,
            "invalid",
            operation="test",
            parameter="value",
        )


def test_require_not_none_returns_original_value() -> None:
    """Non-None values should pass through unchanged."""
    value = object()

    assert require_not_none(
        value,
        name="value",
    ) is value


def test_require_not_none_rejects_none() -> None:
    """None should be rejected."""
    with pytest.raises(
        ValidationError,
        match="must not be None",
    ):
        require_not_none(
            None,
            name="value",
        )


def test_require_string_returns_string() -> None:
    """Valid strings should be returned."""
    assert require_string(
        "hello",
        name="value",
    ) == "hello"


def test_require_string_can_strip_whitespace() -> None:
    """Optional stripping should normalize surrounding whitespace."""
    assert require_string(
        "  hello  ",
        name="value",
        strip=True,
    ) == "hello"


def test_require_string_rejects_non_string() -> None:
    """Non-string values should be rejected."""
    with pytest.raises(
        ValidationError,
        match="must be a string",
    ):
        require_string(
            42,
            name="value",
        )


def test_require_non_empty_string_strips_and_validates() -> None:
    """Non-empty strings should be normalized."""
    assert require_non_empty_string(
        "  Numerawis  ",
        name="value",
    ) == "Numerawis"


def test_require_non_empty_string_rejects_empty_string() -> None:
    """An empty string should be rejected."""
    with pytest.raises(
        ValidationError,
        match="must not be empty",
    ):
        require_non_empty_string(
            "   ",
            name="value",
        )


@pytest.mark.parametrize(
    "value",
    (
        0,
        1,
        -1,
        1.5,
    ),
)
def test_require_number_accepts_real_numbers(
    value: float,
) -> None:
    """Real numeric values should be accepted."""
    assert require_number(
        value,
        name="value",
    ) == value


def test_require_number_rejects_boolean() -> None:
    """Boolean values must not be treated as integers."""
    with pytest.raises(
        ValidationError,
        match="real number",
    ):
        require_number(
            True,
            name="value",
        )


def test_require_number_rejects_non_numeric_value() -> None:
    """Non-numeric values should be rejected."""
    with pytest.raises(
        ValidationError,
        match="real number",
    ):
        require_number(
            "3.14",
            name="value",
        )


@pytest.mark.parametrize(
    "value",
    (
        math.inf,
        -math.inf,
        math.nan,
    ),
)
def test_require_finite_number_rejects_non_finite_values(
    value: float,
) -> None:
    """Infinite and NaN values should be rejected."""
    with pytest.raises(
        ValidationError,
        match="must be finite",
    ):
        require_finite_number(
            value,
            name="value",
        )


def test_require_integer_accepts_integer() -> None:
    """Integer values should be returned as ints."""
    assert require_integer(
        7,
        name="value",
    ) == 7


def test_require_integer_rejects_boolean() -> None:
    """Boolean values must not pass integer validation."""
    with pytest.raises(
        ValidationError,
        match="must be an integer",
    ):
        require_integer(
            True,
            name="value",
        )


def test_require_integer_rejects_float() -> None:
    """Floating-point values should not pass integer validation."""
    with pytest.raises(
        ValidationError,
        match="must be an integer",
    ):
        require_integer(
            3.0,
            name="value",
        )


def test_require_positive_integer_accepts_positive_value() -> None:
    """Positive integers should be accepted."""
    assert require_positive_integer(
        5,
        name="value",
    ) == 5


@pytest.mark.parametrize(
    "value",
    (
        0,
        -1,
    ),
)
def test_require_positive_integer_rejects_non_positive(
    value: int,
) -> None:
    """Zero and negative integers should be rejected."""
    with pytest.raises(
        ValidationError,
        match="greater than zero",
    ):
        require_positive_integer(
            value,
            name="value",
        )


def test_require_non_negative_integer_accepts_zero() -> None:
    """Zero is a valid non-negative integer."""
    assert require_non_negative_integer(
        0,
        name="value",
    ) == 0


def test_require_non_negative_integer_rejects_negative() -> None:
    """Negative integers should be rejected."""
    with pytest.raises(
        ValidationError,
        match="non-negative",
    ):
        require_non_negative_integer(
            -1,
            name="value",
        )


def test_require_positive_number_accepts_positive_value() -> None:
    """Positive real values should be accepted."""
    assert require_positive_number(
        0.5,
        name="value",
    ) == 0.5


def test_require_positive_number_rejects_zero() -> None:
    """Zero should fail positive-number validation."""
    with pytest.raises(
        ValidationError,
        match="greater than zero",
    ):
        require_positive_number(
            0,
            name="value",
        )


def test_require_non_negative_number_accepts_zero() -> None:
    """Zero should be accepted as non-negative."""
    assert require_non_negative_number(
        0,
        name="value",
    ) == 0


def test_require_non_negative_number_rejects_negative() -> None:
    """Negative values should be rejected."""
    with pytest.raises(
        ValidationError,
        match="non-negative",
    ):
        require_non_negative_number(
            -0.1,
            name="value",
        )


def test_require_sequence_accepts_list() -> None:
    """Lists should pass sequence validation."""
    value = [1, 2, 3]

    assert require_sequence(
        value,
        name="value",
    ) is value


def test_require_sequence_rejects_string() -> None:
    """Strings should not be treated as mathematical sequences."""
    with pytest.raises(
        ValidationError,
        match="sequence",
    ):
        require_sequence(
            "abc",
            name="value",
        )


def test_require_sequence_rejects_empty_when_disallowed() -> None:
    """Empty sequences should be rejected when requested."""
    with pytest.raises(
        ValidationError,
    ):
        require_sequence(
            [],
            name="value",
            allow_empty=False,
        )


def test_require_collection_accepts_set() -> None:
    """Collections should be accepted."""
    value = {
        "a",
        "b",
    }

    assert require_collection(
        value,
        name="value",
    ) is value


def test_require_mapping_accepts_dictionary() -> None:
    """Mappings should be accepted."""
    value = {
        "x": 1,
    }

    assert require_mapping(
        value,
        name="value",
    ) is value


def test_require_mapping_rejects_sequence() -> None:
    """Non-mapping values should be rejected."""
    with pytest.raises(
        ValidationError,
        match="mapping",
    ):
        require_mapping(
            [("x", 1)],
            name="value",
        )


def test_require_choice_accepts_member() -> None:
    """Values contained in the choice set should pass."""
    assert require_choice(
        "sympy",
        (
            "sympy",
            "numpy",
        ),
        name="backend",
    ) == "sympy"


def test_require_choice_rejects_unknown_value() -> None:
    """Values outside the choice set should fail."""
    with pytest.raises(
        ValidationError,
        match="must be one of",
    ):
        require_choice(
            "unknown",
            (
                "sympy",
                "numpy",
            ),
            name="backend",
        )


def test_require_range_accepts_value_inside_interval() -> None:
    """Values inside a closed interval should pass."""
    assert require_range(
        0.5,
        name="value",
        minimum=0.0,
        maximum=1.0,
    ) == 0.5


def test_require_range_accepts_closed_boundaries() -> None:
    """Inclusive boundaries should be accepted by default."""
    assert require_range(
        0,
        name="value",
        minimum=0,
        maximum=1,
    ) == 0

    assert require_range(
        1,
        name="value",
        minimum=0,
        maximum=1,
    ) == 1


def test_require_range_supports_exclusive_boundaries() -> None:
    """Exclusive bounds should reject boundary values."""
    with pytest.raises(
        ValidationError,
    ):
        require_range(
            0,
            name="value",
            minimum=0,
            maximum=1,
            inclusive_minimum=False,
        )

    with pytest.raises(
        ValidationError,
    ):
        require_range(
            1,
            name="value",
            minimum=0,
            maximum=1,
            inclusive_maximum=False,
        )


def test_require_range_rejects_invalid_interval() -> None:
    """Minimum values greater than maximum values are invalid."""
    with pytest.raises(
        ValidationError,
        match="minimum cannot be greater than maximum",
    ):
        require_range(
            0,
            name="value",
            minimum=2,
            maximum=1,
        )


def test_validate_same_length_accepts_equal_lengths() -> None:
    """Sequences with equal lengths should pass."""
    validate_same_length(
        [1, 2],
        ("a", "b"),
    )


def test_validate_same_length_rejects_different_lengths() -> None:
    """Sequences with different lengths should fail."""
    with pytest.raises(
        ValidationError,
        match="equal lengths",
    ):
        validate_same_length(
            [1, 2],
            [3],
        )


def test_validate_same_length_validates_names_length() -> None:
    """The optional names collection must match the values count."""
    with pytest.raises(
        ValidationError,
        match="same length as values",
    ):
        validate_same_length(
            [1],
            [2],
            names=("only_one_name",),
        )


def test_validate_dimension_accepts_expected_shape() -> None:
    """A shape with the expected number of dimensions should pass."""
    assert validate_dimension(
        (2, 3),
        expected=2,
    ) == (
        2,
        3,
    )


def test_validate_dimension_rejects_wrong_rank() -> None:
    """A shape with the wrong rank should fail."""
    with pytest.raises(
        ValidationError,
        match="2 dimensions",
    ):
        validate_dimension(
            (2, 3, 4),
            expected=2,
        )


def test_validate_dimension_rejects_negative_dimension() -> None:
    """Negative dimensions should fail."""
    with pytest.raises(
        ValidationError,
        match="non-negative",
    ):
        validate_dimension(
            (2, -1),
            expected=2,
        )
