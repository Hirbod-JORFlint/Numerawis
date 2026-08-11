"""Reproducible random-number utilities for Numerawis.

The utilities use NumPy's modern ``Generator`` API when NumPy is available,
while keeping the random-state abstraction independent from higher-level
Numerawis tools.

Random generators are explicitly constructed rather than relying on global
random state. This makes simulations and verification experiments
reproducible and easier to audit.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np


DEFAULT_SEED = 0


def create_rng(
    seed: int | None = DEFAULT_SEED,
) -> np.random.Generator:
    """Create a reproducible NumPy random generator.

    Parameters
    ----------
    seed:
        Integer seed. ``None`` requests NumPy's non-deterministic seeding.

    Returns
    -------
    numpy.random.Generator
        Independent random-number generator.
    """
    if seed is not None:
        _validate_seed(
            seed
        )

    return np.random.default_rng(
        seed
    )


def normalize_seed(
    seed: int | None,
    *,
    default: int = DEFAULT_SEED,
) -> int:
    """Normalize an optional seed into a concrete integer.

    Parameters
    ----------
    seed:
        Requested seed.
    default:
        Seed used when ``seed`` is ``None``.

    Returns
    -------
    int
        Concrete seed.
    """
    if seed is None:
        seed = default

    _validate_seed(
        seed
    )

    return seed


def random_seed_sequence(
    seed: int,
    count: int,
) -> list[int]:
    """Generate deterministic child seeds.

    Parameters
    ----------
    seed:
        Root seed.
    count:
        Number of child seeds.

    Returns
    -------
    list[int]
        Deterministically generated child seeds.
    """
    _validate_seed(
        seed
    )

    if (
        isinstance(
            count,
            bool,
        )
        or not isinstance(
            count,
            int,
        )
        or count < 0
    ):
        raise ValueError(
            "count must be a non-negative integer."
        )

    generator = np.random.default_rng(
        seed
    )

    values = generator.integers(
        low=0,
        high=2**63,
        size=count,
        dtype=np.int64,
    )

    return [
        int(value)
        for value in values
    ]


@contextmanager
def temporary_seed(
    seed: int,
) -> Iterator[np.random.Generator]:
    """Create a deterministic temporary generator.

    This context manager does not modify NumPy's global random state.

    Parameters
    ----------
    seed:
        Deterministic seed.

    Yields
    ------
    numpy.random.Generator
        Generator initialized from ``seed``.
    """
    yield create_rng(
        seed
    )


def _validate_seed(
    seed: int,
) -> None:
    """Validate a random seed."""
    if (
        isinstance(
            seed,
            bool,
        )
        or not isinstance(
            seed,
            int,
        )
    ):
        raise ValueError(
            "seed must be an integer or None."
        )


__all__ = [
    "DEFAULT_SEED",
    "create_rng",
    "normalize_seed",
    "random_seed_sequence",
    "temporary_seed",
]
