"""Counterexample discovery for mathematical claim verification.

This module implements a dedicated counterexample-search layer for Numerawis.
It is intentionally independent of symbolic and ordinary numerical
verification so that the verification orchestrator can combine independent
sources of evidence.

The search strategy supports:

* deterministic pseudo-random sampling,
* user-supplied point generators,
* optional domain predicates,
* direct claim predicates,
* configurable failure thresholds,
* local shrinking of discovered counterexamples,
* structured JSON-compatible results.

A counterexample is treated as positive evidence against a universal claim.
Failure to find one is never treated as a proof.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from numerawis.models.errors import ModelValidationError

Point = Any
Predicate = Callable[..., Any]
Sampler = Callable[..., Any]
Shrinker = Callable[..., Any]


@dataclass(frozen=True)
class Counterexample:
    """A discovered point violating a mathematical claim.

    Parameters
    ----------
    point:
        Point at which the claim was violated.
    value:
        Raw predicate value or discrepancy observed at the point.
    score:
        Numeric violation score when available.
    sample_index:
        Index of the sample that produced the counterexample.
    shrunk:
        Whether local shrinking improved the counterexample.
    metadata:
        Additional diagnostic information.
    """

    point: Any
    value: Any
    score: float | None
    sample_index: int
    shrunk: bool
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert the counterexample to a JSON-compatible mapping."""
        return {
            "point": _serialize_value(self.point),
            "value": _serialize_value(self.value),
            "score": self.score,
            "sample_index": self.sample_index,
            "shrunk": self.shrunk,
            "metadata": _serialize_value(self.metadata),
        }


@dataclass(frozen=True)
class CounterexampleSearchResult:
    """Structured result of a counterexample search.

    Parameters
    ----------
    status:
        Search status.
    claim:
        Human-readable description of the claim.
    samples:
        Number of candidate points evaluated.
    valid_samples:
        Number of samples satisfying the domain predicate.
    counterexamples:
        Discovered counterexamples.
    strongest_counterexample:
        Counterexample with the largest violation score, when available.
    seed:
        Random seed used by the search.
    shrunk:
        Whether shrinking was requested and applied.
    exhaustive:
        Whether the search was exhaustive.
    warnings:
        Search diagnostics.
    """

    status: str
    claim: str
    samples: int
    valid_samples: int
    counterexamples: list[Counterexample]
    strongest_counterexample: Counterexample | None
    seed: int
    shrunk: bool
    exhaustive: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to the common Numerawis result structure."""
        return {
            "status": self.status,
            "result": (
                "counterexample_found"
                if self.counterexamples
                else "none_found"
            ),
            "method": "counterexample_search",
            "precision": "numerical",
            "error_estimate": None,
            "assumptions": [
                "Failure to find a counterexample does not prove the claim."
            ],
            "warnings": list(self.warnings),
            "verification": {
                "counterexample_search": True,
                "samples": self.samples,
                "valid_samples": self.valid_samples,
                "counterexamples_found": len(
                    self.counterexamples
                ),
                "exhaustive": self.exhaustive,
            },
            "claim": self.claim,
            "counterexamples": [
                counterexample.to_dict()
                for counterexample in self.counterexamples
            ],
            "strongest_counterexample": (
                self.strongest_counterexample.to_dict()
                if self.strongest_counterexample is not None
                else None
            ),
            "seed": self.seed,
            "shrunk": self.shrunk,
        }


class CounterexampleSearcher:
    """Search for points that violate a mathematical claim.

    The searcher evaluates a user-provided predicate over generated points.

    The predicate should return one of the following:

    * ``True`` for a satisfied claim,
    * ``False`` for a violated claim,
    * a numeric discrepancy,
    * a mapping containing an explicit ``valid`` field,
    * a mapping containing ``value`` and optionally ``score``.

    Numeric results are interpreted using ``violation_tolerance``. This makes
    the search suitable for claims expressed either as Boolean predicates or
    approximate numerical equalities.

    Notes
    -----
    Counterexample search is intentionally asymmetric:

    * finding one valid counterexample is sufficient to refute a universal
      claim;
    * failing to find one only produces ``no_counterexample_found``.

    This distinction is important for the final verification orchestrator.
    """

    name = "counterexample_searcher"

    def __init__(
        self,
        *,
        seed: int = 0,
        max_counterexamples: int = 10,
    ) -> None:
        """Initialize the counterexample searcher.

        Parameters
        ----------
        seed:
            Default deterministic random seed.
        max_counterexamples:
            Maximum number of counterexamples retained in one search.
        """
        if not isinstance(
            seed,
            int,
        ):
            raise ModelValidationError(
                "seed must be an integer."
            )

        if (
            not isinstance(
                max_counterexamples,
                int,
            )
            or max_counterexamples < 1
        ):
            raise ModelValidationError(
                "max_counterexamples must be a positive integer."
            )

        self.seed = seed
        self.max_counterexamples = max_counterexamples

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(
        self,
        predicate: Predicate,
        *,
        sampler: Sampler | None = None,
        points: Iterable[Point] | None = None,
        domain: Predicate | None = None,
        samples: int = 1000,
        seed: int | None = None,
        violation_tolerance: float = 0.0,
        stop_at_first: bool = True,
        shrink: bool = True,
        shrinker: Shrinker | None = None,
        claim: str = "claim holds for all tested points",
    ) -> dict[str, Any]:
        """Search for counterexamples to a predicate.

        Parameters
        ----------
        predicate:
            Callable representing the claim. It should return a Boolean,
            numeric discrepancy, or a mapping containing validation data.
        sampler:
            Optional callable receiving a ``random.Random`` instance and
            returning one candidate point.
        points:
            Optional explicit iterable of candidate points. If supplied,
            ``sampler`` is ignored.
        domain:
            Optional predicate defining whether a candidate point belongs to
            the claimed domain.
        samples:
            Maximum number of candidate points to evaluate.
        seed:
            Optional deterministic seed overriding the instance seed.
        violation_tolerance:
            Numeric tolerance below which a discrepancy is considered zero.
        stop_at_first:
            Stop after the first counterexample.
        shrink:
            Attempt to find a simpler counterexample.
        shrinker:
            Optional custom shrinker.
        claim:
            Human-readable description of the claim.

        Returns
        -------
        dict
            Structured counterexample-search result.
        """
        self._validate_search_arguments(
            predicate=predicate,
            samples=samples,
            violation_tolerance=violation_tolerance,
        )

        effective_seed = (
            self.seed
            if seed is None
            else seed
        )

        if not isinstance(
            effective_seed,
            int,
        ):
            raise ModelValidationError(
                "seed must be an integer."
            )

        rng = random.Random(
            effective_seed
        )

        candidates = self._candidate_iterator(
            sampler=sampler,
            points=points,
            rng=rng,
        )

        found: list[Counterexample] = []
        warnings: list[str] = []
        valid_samples = 0
        evaluated_samples = 0
        exhausted = False

        for sample_index in range(
            samples
        ):
            try:
                point = next(
                    candidates
                )
            except StopIteration:
                exhausted = True
                break

            evaluated_samples += 1

            if domain is not None:
                try:
                    in_domain = bool(
                        self._invoke(
                            domain,
                            point,
                        )
                    )
                except Exception as exc:
                    warnings.append(
                        f"Domain evaluation failed at sample "
                        f"{sample_index}: {exc}"
                    )
                    continue

                if not in_domain:
                    continue

            valid_samples += 1

            try:
                raw_result = self._invoke(
                    predicate,
                    point,
                )
            except Exception as exc:
                warnings.append(
                    f"Predicate evaluation failed at sample "
                    f"{sample_index}: {exc}"
                )
                continue

            evaluation = self._interpret_predicate_result(
                raw_result,
                violation_tolerance=violation_tolerance,
            )

            if not evaluation["violated"]:
                continue

            candidate = Counterexample(
                point=point,
                value=evaluation["value"],
                score=evaluation["score"],
                sample_index=sample_index,
                shrunk=False,
                metadata={
                    "raw_result": _serialize_value(
                        raw_result
                    ),
                },
            )

            if shrink:
                try:
                    candidate = self._shrink_counterexample(
                        candidate,
                        predicate=predicate,
                        domain=domain,
                        tolerance=violation_tolerance,
                        custom_shrinker=shrinker,
                    )
                except Exception as exc:
                    warnings.append(
                        "Counterexample shrinking failed: "
                        f"{exc}"
                    )

            found.append(
                candidate
            )

            if stop_at_first:
                break

            if len(found) >= self.max_counterexamples:
                break

        strongest = self._select_strongest(
            found
        )

        status = (
            "refuted"
            if found
            else "no_counterexample_found"
        )

        if not evaluated_samples:
            status = "inconclusive"
            warnings.append(
                "No candidate points were evaluated."
            )

        result = CounterexampleSearchResult(
            status=status,
            claim=claim,
            samples=evaluated_samples,
            valid_samples=valid_samples,
            counterexamples=found,
            strongest_counterexample=strongest,
            seed=effective_seed,
            shrunk=any(
                candidate.shrunk
                for candidate in found
            ),
            exhaustive=exhausted,
            warnings=_unique_strings(
                warnings
            ),
        )

        return result.to_dict()

    def search_grid(
        self,
        predicate: Predicate,
        *,
        lower: Sequence[float],
        upper: Sequence[float],
        steps: Sequence[int],
        domain: Predicate | None = None,
        violation_tolerance: float = 0.0,
        stop_at_first: bool = True,
        shrink: bool = True,
        claim: str = "claim holds throughout the supplied grid",
    ) -> dict[str, Any]:
        """Perform an exhaustive grid search over a rectangular domain.

        Parameters
        ----------
        predicate:
            Claim predicate.
        lower:
            Lower bound for each dimension.
        upper:
            Upper bound for each dimension.
        steps:
            Number of grid intervals per dimension.
        domain:
            Optional domain predicate.
        violation_tolerance:
            Numeric violation tolerance.
        stop_at_first:
            Stop after the first counterexample.
        shrink:
            Attempt to shrink a discovered counterexample.
        claim:
            Human-readable claim.

        Returns
        -------
        dict
            Structured search result.
        """
        normalized = self._normalize_grid(
            lower,
            upper,
            steps,
        )

        points = self._grid_points(
            normalized
        )

        return self.search(
            predicate,
            points=points,
            domain=domain,
            samples=self._grid_size(
                steps
            ),
            violation_tolerance=violation_tolerance,
            stop_at_first=stop_at_first,
            shrink=shrink,
            claim=claim,
        )

    def search_interval(
        self,
        predicate: Predicate,
        *,
        lower: float,
        upper: float,
        samples: int = 1000,
        domain: Predicate | None = None,
        seed: int | None = None,
        violation_tolerance: float = 0.0,
        stop_at_first: bool = True,
        shrink: bool = True,
        claim: str = "claim holds on the interval",
    ) -> dict[str, Any]:
        """Search a one-dimensional interval uniformly."""
        if not (
            math.isfinite(
                lower
            )
            and math.isfinite(
                upper
            )
        ):
            raise ModelValidationError(
                "Interval bounds must be finite."
            )

        if lower > upper:
            raise ModelValidationError(
                "lower must not exceed upper."
            )

        def sampler(
            rng: random.Random,
        ) -> float:
            return rng.uniform(
                lower,
                upper,
            )

        return self.search(
            predicate,
            sampler=sampler,
            domain=domain,
            samples=samples,
            seed=seed,
            violation_tolerance=violation_tolerance,
            stop_at_first=stop_at_first,
            shrink=shrink,
            claim=claim,
        )

    def search_box(
        self,
        predicate: Predicate,
        *,
        lower: Sequence[float],
        upper: Sequence[float],
        samples: int = 1000,
        domain: Predicate | None = None,
        seed: int | None = None,
        violation_tolerance: float = 0.0,
        stop_at_first: bool = True,
        shrink: bool = True,
        claim: str = "claim holds throughout the search box",
    ) -> dict[str, Any]:
        """Search a multidimensional axis-aligned box."""
        if len(
            lower
        ) != len(
            upper
        ):
            raise ModelValidationError(
                "lower and upper must have equal dimensionality."
            )

        if not lower:
            raise ModelValidationError(
                "At least one dimension is required."
            )

        normalized_lower = [
            self._finite_number(
                value,
                "lower bound",
            )
            for value in lower
        ]

        normalized_upper = [
            self._finite_number(
                value,
                "upper bound",
            )
            for value in upper
        ]

        for low, high in zip(
            normalized_lower,
            normalized_upper,
            strict=True,
        ):
            if low > high:
                raise ModelValidationError(
                    "Every lower bound must not exceed "
                    "its corresponding upper bound."
                )

        def sampler(
            rng: random.Random,
        ) -> tuple[float, ...]:
            return tuple(
                rng.uniform(
                    low,
                    high,
                )
                for low, high in zip(
                    normalized_lower,
                    normalized_upper,
                    strict=True,
                )
            )

        return self.search(
            predicate,
            sampler=sampler,
            domain=domain,
            samples=samples,
            seed=seed,
            violation_tolerance=violation_tolerance,
            stop_at_first=stop_at_first,
            shrink=shrink,
            claim=claim,
        )

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------

    @staticmethod
    def _candidate_iterator(
        *,
        sampler: Sampler | None,
        points: Iterable[Point] | None,
        rng: random.Random,
    ) -> Iterable[Point]:
        """Construct the candidate point iterator."""
        if points is not None:
            return iter(
                points
            )

        if sampler is None:
            def default_sampler(
                generator: random.Random,
            ) -> Point:
                """Sample uniformly from the unit cube."""
                return generator.uniform(
                    -1.0,
                    1.0,
                )

            sampler = default_sampler

        def generated() -> Iterable[Point]:
            while True:
                yield CounterexampleSearcher._invoke_sampler(
                    sampler,
                    rng,
                )

        return generated()

    @staticmethod
    def _invoke_sampler(
        sampler: Sampler,
        rng: random.Random,
    ) -> Point:
        """Invoke a sampler while allowing zero-argument samplers."""
        try:
            return sampler(
                rng
            )
        except TypeError as first_error:
            try:
                return sampler()
            except TypeError:
                raise first_error from None

    # ------------------------------------------------------------------
    # Predicate interpretation
    # ------------------------------------------------------------------

    @staticmethod
    def _interpret_predicate_result(
        value: Any,
        *,
        violation_tolerance: float,
    ) -> dict[str, Any]:
        """Normalize predicate output into violation information."""
        if isinstance(
            value,
            Mapping,
        ):
            if "violated" in value:
                violated = bool(
                    value["violated"]
                )
            elif "valid" in value:
                violated = not bool(
                    value["valid"]
                )
            elif "passed" in value:
                violated = not bool(
                    value["passed"]
                )
            elif "status" in value:
                status = str(
                    value["status"]
                ).lower()

                violated = status in {
                    "false",
                    "failed",
                    "failure",
                    "refuted",
                    "violated",
                    "counterexample",
                }
            elif "score" in value:
                violated = (
                    abs(
                        float(
                            value["score"]
                        )
                    )
                    > violation_tolerance
                )
            else:
                raise ModelValidationError(
                    "Mapping predicate results must contain one of "
                    "'violated', 'valid', 'passed', 'status', or 'score'."
                )

            raw_score = value.get(
                "score"
            )

            score = (
                float(
                    raw_score
                )
                if _is_numeric(
                    raw_score
                )
                else None
            )

            return {
                "violated": violated,
                "value": value.get(
                    "value",
                    value,
                ),
                "score": (
                    abs(
                        score
                    )
                    if score is not None
                    else None
                ),
            }

        if isinstance(
            value,
            bool,
        ):
            return {
                "violated": not value,
                "value": value,
                "score": 1.0 if not value else 0.0,
            }

        if _is_numeric(
            value
        ):
            numeric = float(
                value
            )

            return {
                "violated": (
                    not math.isclose(
                        numeric,
                        0.0,
                        abs_tol=violation_tolerance,
                        rel_tol=0.0,
                    )
                ),
                "value": value,
                "score": abs(
                    numeric
                ),
            }

        raise ModelValidationError(
            "Predicate must return a Boolean, numeric value, "
            "or supported mapping."
        )

    # ------------------------------------------------------------------
    # Counterexample shrinking
    # ------------------------------------------------------------------

    def _shrink_counterexample(
        self,
        counterexample: Counterexample,
        *,
        predicate: Predicate,
        domain: Predicate | None,
        tolerance: float,
        custom_shrinker: Shrinker | None,
    ) -> Counterexample:
        """Attempt to simplify a counterexample while preserving violation."""
        if custom_shrinker is not None:
            candidate = custom_shrinker(
                counterexample.point,
                predicate,
            )

            if self._is_counterexample(
                candidate,
                predicate=predicate,
                domain=domain,
                tolerance=tolerance,
            ):
                return Counterexample(
                    point=candidate,
                    value=counterexample.value,
                    score=counterexample.score,
                    sample_index=counterexample.sample_index,
                    shrunk=True,
                    metadata={
                        **counterexample.metadata,
                        "shrinker": "custom",
                    },
                )

        candidates = self._generate_shrink_candidates(
            counterexample.point
        )

        best_point = counterexample.point
        best_score = counterexample.score
        changed = False

        for candidate in candidates:
            if not self._is_counterexample(
                candidate,
                predicate=predicate,
                domain=domain,
                tolerance=tolerance,
            ):
                continue

            raw = self._invoke(
                predicate,
                candidate,
            )

            evaluation = self._interpret_predicate_result(
                raw,
                violation_tolerance=tolerance,
            )

            candidate_score = evaluation["score"]

            if self._is_better_shrink(
                candidate,
                best_point,
                candidate_score,
                best_score,
            ):
                best_point = candidate
                best_score = candidate_score
                changed = True

        if not changed:
            return counterexample

        final_value = self._invoke(
            predicate,
            best_point,
        )

        return Counterexample(
            point=best_point,
            value=final_value,
            score=best_score,
            sample_index=counterexample.sample_index,
            shrunk=True,
            metadata={
                **counterexample.metadata,
                "shrinker": "generic_local",
            },
        )

    @classmethod
    def _generate_shrink_candidates(
        cls,
        point: Point,
    ) -> list[Point]:
        """Generate deterministic simpler versions of a point."""
        if _is_numeric(
            point
        ):
            value = float(
                point
            )

            return cls._numeric_shrink_candidates(
                value
            )

        if isinstance(
            point,
            tuple,
        ):
            return [
                tuple(candidate)
                for candidate in cls._sequence_shrink_candidates(
                    point
                )
            ]

        if isinstance(
            point,
            list,
        ):
            return cls._sequence_shrink_candidates(
                point
            )

        if isinstance(
            point,
            Mapping,
        ):
            candidates: list[dict[str, Any]] = []

            for key, value in point.items():
                for replacement in cls._generate_shrink_candidates(
                    value
                ):
                    candidate = dict(
                        point
                    )
                    candidate[key] = replacement
                    candidates.append(
                        candidate
                    )

            return candidates

        return []

    @staticmethod
    def _numeric_shrink_candidates(
        value: float,
    ) -> list[float]:
        """Generate progressively simpler scalar values."""
        candidates = [
            0.0,
            value / 2.0,
            -value / 2.0,
            math.copysign(
                min(
                    abs(value),
                    1.0,
                ),
                value,
            ),
        ]

        for exponent in (
            -1,
            -2,
            -3,
            -4,
            -6,
        ):
            magnitude = 10.0**exponent
            candidates.extend(
                (
                    magnitude,
                    -magnitude,
                )
            )

        return _unique_values(
            candidate
            for candidate in candidates
            if math.isfinite(
                candidate
            )
        )

    @classmethod
    def _sequence_shrink_candidates(
        cls,
        sequence: Sequence[Any],
    ) -> list[list[Any]]:
        """Generate candidates by simplifying sequence coordinates."""
        candidates: list[list[Any]] = []

        for index, value in enumerate(
            sequence
        ):
            for replacement in cls._generate_shrink_candidates(
                value
            ):
                candidate = list(
                    sequence
                )
                candidate[index] = replacement
                candidates.append(
                    candidate
                )

        return candidates

    @staticmethod
    def _is_counterexample(
        point: Point,
        *,
        predicate: Predicate,
        domain: Predicate | None,
        tolerance: float,
    ) -> bool:
        """Check whether a candidate remains a valid counterexample."""
        if domain is not None and not bool(
            CounterexampleSearcher._invoke(
                domain,
                point,
            )
        ):
            return False

        result = CounterexampleSearcher._invoke(
            predicate,
            point,
        )

        return CounterexampleSearcher._interpret_predicate_result(
            result,
            violation_tolerance=tolerance,
        )["violated"]

    @staticmethod
    def _is_better_shrink(
        candidate: Point,
        current: Point,
        candidate_score: float | None,
        current_score: float | None,
    ) -> bool:
        """Determine whether a candidate is a simpler counterexample."""
        candidate_complexity = _complexity(
            candidate
        )
        current_complexity = _complexity(
            current
        )

        if candidate_complexity < current_complexity:
            return True

        if (
            candidate_complexity == current_complexity
            and candidate_score is not None
            and current_score is not None
        ):
            return candidate_score >= current_score

        return False

    # ------------------------------------------------------------------
    # Grid search
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_grid(
        lower: Sequence[float],
        upper: Sequence[float],
        steps: Sequence[int],
    ) -> tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[int, ...],
    ]:
        """Validate grid parameters."""
        if not (
            len(lower)
            == len(upper)
            == len(steps)
        ):
            raise ModelValidationError(
                "lower, upper, and steps must have equal dimensionality."
            )

        if not lower:
            raise ModelValidationError(
                "At least one grid dimension is required."
            )

        normalized_lower = tuple(
            CounterexampleSearcher._finite_number(
                value,
                "lower bound",
            )
            for value in lower
        )

        normalized_upper = tuple(
            CounterexampleSearcher._finite_number(
                value,
                "upper bound",
            )
            for value in upper
        )

        normalized_steps: list[int] = []

        for low, high, step in zip(
            normalized_lower,
            normalized_upper,
            steps,
            strict=True,
        ):
            if low > high:
                raise ModelValidationError(
                    "Every lower bound must not exceed "
                    "its corresponding upper bound."
                )

            if (
                not isinstance(
                    step,
                    int,
                )
                or step < 1
                or step > 100_000
            ):
                raise ModelValidationError(
                    "Grid steps must be integers in [1, 100000]."
                )

            normalized_steps.append(
                step
            )

        return (
            normalized_lower,
            normalized_upper,
            tuple(
                normalized_steps
            ),
        )

    @staticmethod
    def _grid_points(
        grid: tuple[
            tuple[float, ...],
            tuple[float, ...],
            tuple[int, ...],
        ],
    ) -> Iterable[tuple[float, ...]]:
        """Yield points in a rectangular Cartesian grid."""
        lower, upper, steps = grid

        axes: list[list[float]] = []

        for low, high, count in zip(
            lower,
            upper,
            steps,
            strict=True,
        ):
            if count == 1:
                axes.append(
                    [low]
                )
                continue

            delta = (
                high - low
            ) / count

            axes.append(
                [
                    low + index * delta
                    for index in range(
                        count + 1
                    )
                ]
            )

        yield from _cartesian_product(
            axes
        )

    @staticmethod
    def _grid_size(
        steps: Sequence[int],
    ) -> int:
        """Calculate the number of points in a grid."""
        total = 1

        for step in steps:
            total *= (
                step + 1
            )

        return total

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _invoke(
        function: Predicate,
        point: Point,
    ) -> Any:
        """Invoke a predicate while supporting scalar and tuple points."""
        if isinstance(
            point,
            tuple,
        ):
            try:
                return function(
                    *point
                )
            except TypeError as first_error:
                try:
                    return function(
                        point
                    )
                except TypeError:
                    raise first_error from None

        return function(
            point
        )

    @staticmethod
    def _validate_search_arguments(
        *,
        predicate: Predicate,
        samples: int,
        violation_tolerance: float,
    ) -> None:
        """Validate generic search arguments."""
        if not callable(
            predicate
        ):
            raise ModelValidationError(
                "predicate must be callable."
            )

        if (
            not isinstance(
                samples,
                int,
            )
            or samples < 1
        ):
            raise ModelValidationError(
                "samples must be a positive integer."
            )

        if (
            not isinstance(
                violation_tolerance,
                (int, float),
            )
            or not math.isfinite(
                float(
                    violation_tolerance
                )
            )
            or violation_tolerance < 0
        ):
            raise ModelValidationError(
                "violation_tolerance must be finite and non-negative."
            )

    @staticmethod
    def _finite_number(
        value: Any,
        description: str,
    ) -> float:
        """Convert a value to a finite float."""
        try:
            normalized = float(
                value
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            raise ModelValidationError(
                f"{description} must be numeric."
            ) from exc

        if not math.isfinite(
            normalized
        ):
            raise ModelValidationError(
                f"{description} must be finite."
            )

        return normalized

    @staticmethod
    def _select_strongest(
        counterexamples: Sequence[Counterexample],
    ) -> Counterexample | None:
        """Select the counterexample with the largest known score."""
        if not counterexamples:
            return None

        scored = [
            candidate
            for candidate in counterexamples
            if candidate.score is not None
        ]

        if not scored:
            return counterexamples[0]

        return max(
            scored,
            key=lambda candidate: candidate.score
            if candidate.score is not None
            else float("-inf"),
        )


# ----------------------------------------------------------------------
# Convenience functions
# ----------------------------------------------------------------------


def find_counterexample(
    predicate: Predicate,
    *,
    sampler: Sampler | None = None,
    points: Iterable[Point] | None = None,
    domain: Predicate | None = None,
    samples: int = 1000,
    seed: int = 0,
    violation_tolerance: float = 0.0,
    stop_at_first: bool = True,
    shrink: bool = True,
    claim: str = "claim holds for all tested points",
) -> dict[str, Any]:
    """Find a counterexample using a new searcher instance."""
    return CounterexampleSearcher(
        seed=seed
    ).search(
        predicate,
        sampler=sampler,
        points=points,
        domain=domain,
        samples=samples,
        seed=seed,
        violation_tolerance=violation_tolerance,
        stop_at_first=stop_at_first,
        shrink=shrink,
        claim=claim,
    )


def search_interval(
    predicate: Predicate,
    *,
    lower: float,
    upper: float,
    samples: int = 1000,
    domain: Predicate | None = None,
    seed: int = 0,
    violation_tolerance: float = 0.0,
    stop_at_first: bool = True,
    shrink: bool = True,
    claim: str = "claim holds on the interval",
) -> dict[str, Any]:
    """Search an interval for a counterexample."""
    return CounterexampleSearcher(
        seed=seed
    ).search_interval(
        predicate,
        lower=lower,
        upper=upper,
        samples=samples,
        domain=domain,
        seed=seed,
        violation_tolerance=violation_tolerance,
        stop_at_first=stop_at_first,
        shrink=shrink,
        claim=claim,
    )


def search_box(
    predicate: Predicate,
    *,
    lower: Sequence[float],
    upper: Sequence[float],
    samples: int = 1000,
    domain: Predicate | None = None,
    seed: int = 0,
    violation_tolerance: float = 0.0,
    stop_at_first: bool = True,
    shrink: bool = True,
    claim: str = "claim holds throughout the search box",
) -> dict[str, Any]:
    """Search a multidimensional box for a counterexample."""
    return CounterexampleSearcher(
        seed=seed
    ).search_box(
        predicate,
        lower=lower,
        upper=upper,
        samples=samples,
        domain=domain,
        seed=seed,
        violation_tolerance=violation_tolerance,
        stop_at_first=stop_at_first,
        shrink=shrink,
        claim=claim,
    )


# ----------------------------------------------------------------------
# Private serialization/helpers
# ----------------------------------------------------------------------


def _is_numeric(
    value: Any,
) -> bool:
    """Return whether a value can safely be treated as a scalar number."""
    return isinstance(
        value,
        (int, float),
    ) and not isinstance(
        value,
        bool,
    )


def _serialize_value(
    value: Any,
) -> Any:
    """Convert common scientific values to JSON-compatible objects."""
    if value is None or isinstance(
        value,
        (str, int, float, bool),
    ):
        return value

    if isinstance(
        value,
        Mapping,
    ):
        return {
            str(key): _serialize_value(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _serialize_value(
                item
            )
            for item in value
        ]

    if hasattr(
        value,
        "item",
    ):
        try:
            return _serialize_value(
                value.item()
            )
        except Exception:
            pass

    return str(
        value
    )


def _complexity(
    value: Any,
) -> float:
    """Estimate structural complexity for generic shrinking."""
    if _is_numeric(
        value
    ):
        return abs(
            float(
                value
            )
        )

    if isinstance(
        value,
        (list, tuple),
    ):
        return sum(
            _complexity(
                item
            )
            for item in value
        )

    if isinstance(
        value,
        Mapping,
    ):
        return sum(
            _complexity(
                item
            )
            for item in value.values()
        )

    return float(
        len(
            str(
                value
            )
        )
    )


def _cartesian_product(
    axes: Sequence[Sequence[Any]],
) -> Iterable[tuple[Any, ...]]:
    """Yield Cartesian products without importing itertools."""
    if not axes:
        yield ()
        return

    first = axes[0]

    for value in first:
        for remainder in _cartesian_product(
            axes[1:]
        ):
            yield (
                value,
                *remainder,
            )


def _unique_values(
    values: Iterable[Any],
) -> list[Any]:
    """Deduplicate values while preserving order."""
    result: list[Any] = []
    seen: set[Any] = set()

    for value in values:
        if value in seen:
            continue

        seen.add(
            value
        )
        result.append(
            value
        )

    return result


def _unique_strings(
    values: Iterable[str],
) -> list[str]:
    """Deduplicate diagnostic messages while preserving order."""
    return [
        str(value)
        for value in _unique_values(
            values
        )
    ]


__all__ = [
    "Counterexample",
    "CounterexampleSearchResult",
    "CounterexampleSearcher",
    "find_counterexample",
    "search_box",
    "search_interval",
]
