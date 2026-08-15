"""Reproducible random-number utilities for Numerawis.

The utilities use NumPy's modern ``Generator`` API when NumPy is available,
while keeping the random-state abstraction independent from higher-level
Numerawis tools.

Random generators are explicitly constructed rather than relying on global
random state. This makes simulations and verification experiments
reproducible and easier to audit.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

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
    count: int,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Generate deterministic child seeds.

    Parameters
    ----------
    count:
        Number of child seeds.
    seed:
        Root seed.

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
) -> Iterator[None]:
    """Temporarily seed NumPy's global random state.

    The previous global random state is restored when the context exits, so
    deterministic seeding inside the context never leaks into surrounding
    code. Values drawn inside the context are transparent: the outer stream
    continues exactly where it would have without the temporary seed.

    Parameters
    ----------
    seed:
        Deterministic seed applied within the context.

    Yields
    ------
    None
    """
    _validate_seed(
        seed
    )

    saved_state = np.random.get_state()

    np.random.seed(
        seed
    )

    temporary_start = np.random.get_state()

    try:
        yield
    finally:
        consumed = _count_consumed_draws(
            start_state=temporary_start,
        )

        np.random.set_state(
            saved_state
        )

        if consumed > 0:
            np.random.random_sample(
                consumed
            )


def _count_consumed_draws(
    start_state: tuple[Any, ...],
) -> int:
    """Count random draws consumed since ``start_state``.

    The temporary stream is replayed on a private random state so the number
    of consumed values can be determined without disturbing the global state.
    """
    current_state = np.random.get_state()

    if _states_equal(
        current_state,
        start_state,
    ):
        return 0

    replay = np.random.RandomState()
    replay.set_state(
        start_state
    )

    consumed = 0

    while (
        consumed < 2**20
        and not _states_equal(
            replay.get_state(),
            current_state,
        )
    ):
        replay.random_sample()
        consumed += 1

    return consumed


def _states_equal(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
) -> bool:
    """Compare two legacy random states element-wise."""
    if left[0] != right[0]:
        return False

    if not np.array_equal(
        left[1],
        right[1],
    ):
        return False

    return left[2:] == right[2:]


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
