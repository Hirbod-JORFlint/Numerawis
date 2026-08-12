"""Unit tests for Numerawis reproducible random utilities."""

from __future__ import annotations

import numpy as np

from numerawis.utils.random import (
    DEFAULT_SEED,
    create_rng,
    normalize_seed,
    random_seed_sequence,
    temporary_seed,
)


def test_default_seed_is_integer() -> None:
    """The default seed should be a valid integer seed."""
    assert isinstance(
        DEFAULT_SEED,
        int,
    )


def test_normalize_seed_returns_deterministic_integer() -> None:
    """An explicit integer seed should remain deterministic."""
    assert normalize_seed(
        12345
    ) == 12345


def test_normalize_seed_is_stable_for_same_input() -> None:
    """Equivalent seed inputs should normalize consistently."""
    first = normalize_seed(
        42
    )

    second = normalize_seed(
        42
    )

    assert first == second


def test_create_rng_is_reproducible() -> None:
    """Identical seeds should produce identical random sequences."""
    first = create_rng(
        1234
    ).random(
        16
    )

    second = create_rng(
        1234
    ).random(
        16
    )

    assert np.array_equal(
        first,
        second,
    )


def test_create_rng_different_seeds_produce_different_sequences() -> None:
    """Different seeds should normally produce different sequences."""
    first = create_rng(
        1
    ).random(
        16
    )

    second = create_rng(
        2
    ).random(
        16
    )

    assert not np.array_equal(
        first,
        second,
    )


def test_create_rng_returns_numpy_generator() -> None:
    """The RNG factory should return NumPy's Generator API."""
    rng = create_rng(
        42
    )

    assert isinstance(
        rng,
        np.random.Generator,
    )


def test_random_seed_sequence_has_requested_length() -> None:
    """Seed-sequence generation should honor the requested count."""
    seeds = random_seed_sequence(
        8,
        seed=42,
    )

    assert len(
        seeds
    ) == 8


def test_random_seed_sequence_is_reproducible() -> None:
    """Seed sequences should be deterministic for identical inputs."""
    first = random_seed_sequence(
        8,
        seed=42,
    )

    second = random_seed_sequence(
        8,
        seed=42,
    )

    assert first == second


def test_random_seed_sequence_contains_integers() -> None:
    """Generated seed values should be valid integers."""
    seeds = random_seed_sequence(
        16,
        seed=123,
    )

    assert all(
        isinstance(
            value,
            int,
        )
        for value in seeds
    )


def test_temporary_seed_restores_random_state() -> None:
    """Temporary seeding should not permanently alter the global state."""
    np.random.seed(
        98765
    )

    expected = np.random.random(
        4
    )

    np.random.seed(
        98765
    )

    with temporary_seed(
        123,
    ):
        temporary_values = np.random.random(
            4
        )

    restored_values = np.random.random(
        4
    )

    assert not np.array_equal(
        expected,
        temporary_values,
    )

    np.random.seed(
        98765
    )

    np.random.random(
        4
    )

    expected_after = np.random.random(
        4
    )

    assert np.array_equal(
        restored_values,
        expected_after,
    )
