"""Scientific simulation and Monte Carlo operations for Numerawis.

This module provides reasoning-oriented simulation primitives without
requiring a specific numerical backend. High-throughput numerical execution
can later be delegated to the NumPy/SciPy engine layer without changing the
public tool-level interface.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import exp, isfinite, sqrt
from random import Random
from statistics import fmean, pvariance
from typing import Any


class SimulationTool:
    """High-level interface for stochastic and numerical simulation.

    The methods in this class are intentionally expressed in terms of
    mathematical simulation tasks rather than exposing a random-number
    library directly.

    Randomized operations accept explicit seeds whenever reproducibility is
    relevant. Returned results contain simulation diagnostics in addition to
    the primary numerical result.
    """

    name = "simulation"

    def monte_carlo_mean(
        self,
        function: Callable[[Random], float],
        samples: int,
        *,
        seed: int | None = 0,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Estimate an expectation using Monte Carlo sampling.

        Given independent samples $X_1,\\ldots,X_N$ of a random variable,

        $$\\hat{\\mu}
        =
        \\frac{1}{N}
        \\sum_{i=1}^{N} X_i.$$

        The standard error is estimated from the sample variance,

        $$\\operatorname{SE}(\\hat{\\mu})
        =
        \\sqrt{\\frac{s^2}{N}}.$$

        Parameters
        ----------
        function:
            Callable receiving a seeded ``random.Random`` instance and
            returning one simulated observation.
        samples:
            Number of independent observations.
        seed:
            Random seed used for reproducibility.
        confidence:
            Confidence level used for the normal-approximation interval.

        Returns
        -------
        dict[str, Any]
            Structured Monte Carlo estimate and diagnostics.
        """
        self._validate_positive_integer(
            samples,
            "samples",
        )
        self._validate_confidence(
            confidence,
        )

        rng = Random(seed)
        observations = [
            self._finite_result(
                function(rng),
                f"function output at sample {index}",
            )
            for index in range(samples)
        ]

        estimate = fmean(observations)

        if samples > 1:
            variance = pvariance(observations) * (
                samples / (samples - 1)
            )
            standard_error = sqrt(
                variance / samples
            )
        else:
            variance = 0.0
            standard_error = 0.0

        critical_value = self._normal_critical_value(
            confidence,
        )

        margin = (
            critical_value * standard_error
            if samples > 1
            else 0.0
        )

        return self._result(
            result={
                "estimate": estimate,
                "confidence_interval": [
                    estimate - margin,
                    estimate + margin,
                ],
                "sample_variance": variance,
                "standard_error": standard_error,
            },
            method="monte_carlo_sample_mean",
            precision="numerical",
            assumptions=[
                "Samples are treated as independent.",
                "The confidence interval uses a normal approximation.",
            ],
            warnings=(
                [
                    "Only one sample was used; uncertainty cannot "
                    "be estimated empirically."
                ]
                if samples == 1
                else []
            ),
            verification={
                "samples": samples,
                "seed": seed,
                "confidence": confidence,
                "finite_observations": True,
            },
        )

    def monte_carlo_integral(
        self,
        function: Callable[[float], float],
        lower: float,
        upper: float,
        samples: int,
        *,
        seed: int | None = 0,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Estimate a one-dimensional definite integral by Monte Carlo.

        For $U\\sim\\operatorname{Uniform}(a,b)$,

        $$\\int_a^b f(x)\\,dx
        =
        (b-a)\\mathbb{E}[f(U)].$$
        """
        lower = self._finite_scalar(
            lower,
            "lower",
        )
        upper = self._finite_scalar(
            upper,
            "upper",
        )

        if upper <= lower:
            raise ValueError(
                "upper must be greater than lower."
            )

        self._validate_positive_integer(
            samples,
            "samples",
        )
        self._validate_confidence(
            confidence,
        )

        rng = Random(seed)
        width = upper - lower

        observations = []

        for index in range(samples):
            x = lower + width * rng.random()
            value = self._finite_result(
                function(x),
                f"function output at sample {index}",
            )
            observations.append(value)

        expectation = fmean(observations)
        integral = width * expectation

        if samples > 1:
            variance = pvariance(observations) * (
                samples / (samples - 1)
            )
            standard_error = width * sqrt(
                variance / samples
            )
        else:
            variance = 0.0
            standard_error = 0.0

        critical_value = self._normal_critical_value(
            confidence,
        )
        margin = critical_value * standard_error

        return self._result(
            result={
                "estimate": integral,
                "confidence_interval": [
                    integral - margin,
                    integral + margin,
                ],
                "standard_error": standard_error,
                "sample_variance": variance,
            },
            method="monte_carlo_integration",
            precision="numerical",
            assumptions=[
                "Uniform sampling over the integration interval.",
                "The integrand is integrable over the requested interval.",
                "The confidence interval uses a normal approximation.",
            ],
            verification={
                "samples": samples,
                "interval": [lower, upper],
                "seed": seed,
            },
        )

    def random_walk(
        self,
        steps: int,
        *,
        dimensions: int = 1,
        step_size: float = 1.0,
        seed: int | None = 0,
        drift: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Simulate a symmetric lattice random walk.

        At each step, exactly one coordinate changes by

        $$\\Delta X_t \\in \\{-h,+h\\}.$$

        A deterministic drift vector may optionally be added to each step.

        The implementation uses a discrete coordinate update so that the
        simulation remains reproducible without requiring a numerical array
        backend.
        """
        self._validate_positive_integer(
            steps,
            "steps",
        )
        self._validate_positive_integer(
            dimensions,
            "dimensions",
        )

        step_size = self._finite_scalar(
            step_size,
            "step_size",
        )

        if step_size < 0.0:
            raise ValueError(
                "step_size must be non-negative."
            )

        if drift is None:
            drift_vector = [0.0] * dimensions
        else:
            drift_vector = self._finite_sequence(
                drift,
                "drift",
            )

            if len(drift_vector) != dimensions:
                raise ValueError(
                    "drift must have exactly one component per dimension."
                )

        rng = Random(seed)

        position = [0.0] * dimensions
        trajectory = [[0.0] * dimensions]

        for _ in range(steps):
            coordinate = rng.randrange(dimensions)
            direction = (
                1.0
                if rng.random() < 0.5
                else -1.0
            )

            position[coordinate] += (
                direction * step_size
            )

            for index in range(dimensions):
                position[index] += drift_vector[index]

            trajectory.append(position.copy())

        squared_distance = sum(
            coordinate**2
            for coordinate in position
        )

        return self._result(
            result={
                "final_position": position,
                "trajectory": trajectory,
                "squared_distance_from_origin": squared_distance,
            },
            method="discrete_symmetric_random_walk",
            precision="numerical",
            assumptions=[
                "Each coordinate is selected uniformly.",
                "Positive and negative lattice steps have equal probability.",
            ],
            verification={
                "steps": steps,
                "dimensions": dimensions,
                "seed": seed,
                "trajectory_length": len(trajectory),
            },
        )

    def random_walk_ensemble(
        self,
        walks: int,
        steps: int,
        *,
        dimensions: int = 1,
        step_size: float = 1.0,
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simulate an ensemble of independent random walks.

        The ensemble is used to estimate quantities such as

        $$\\mathbb{E}[X_T]$$

        and

        $$\\mathbb{E}[\\|X_T\\|^2].$$
        """
        self._validate_positive_integer(
            walks,
            "walks",
        )
        self._validate_positive_integer(
            steps,
            "steps",
        )
        self._validate_positive_integer(
            dimensions,
            "dimensions",
        )

        step_size = self._finite_scalar(
            step_size,
            "step_size",
        )

        if step_size < 0.0:
            raise ValueError(
                "step_size must be non-negative."
            )

        rng = Random(seed)

        final_positions: list[list[float]] = []

        for _ in range(walks):
            position = [0.0] * dimensions

            for _ in range(steps):
                coordinate = rng.randrange(dimensions)
                direction = (
                    1.0
                    if rng.random() < 0.5
                    else -1.0
                )
                position[coordinate] += (
                    direction * step_size
                )

            final_positions.append(position)

        mean_position = [
            fmean(
                position[index]
                for position in final_positions
            )
            for index in range(dimensions)
        ]

        squared_distances = [
            sum(component**2 for component in position)
            for position in final_positions
        ]

        empirical_mean_squared_distance = fmean(
            squared_distances
        )

        theoretical_mean_squared_distance = (
            steps * step_size**2
        )

        return self._result(
            result={
                "mean_final_position": mean_position,
                "mean_squared_distance": (
                    empirical_mean_squared_distance
                ),
                "theoretical_mean_squared_distance": (
                    theoretical_mean_squared_distance
                ),
                "absolute_squared_distance_error": abs(
                    empirical_mean_squared_distance
                    - theoretical_mean_squared_distance
                ),
            },
            method="random_walk_ensemble",
            precision="numerical",
            assumptions=[
                "Walks are independent.",
                "Each coordinate is selected uniformly.",
                "Step signs are independent and symmetric.",
            ],
            verification={
                "walks": walks,
                "steps": steps,
                "dimensions": dimensions,
                "seed": seed,
            },
        )

    def bootstrap_mean(
        self,
        observations: Sequence[float],
        resamples: int,
        *,
        seed: int | None = 0,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Estimate uncertainty of a sample mean using bootstrap resampling.

        Given observations $x_1,\\ldots,x_n$, bootstrap samples are formed
        by sampling $n$ observations with replacement.

        The bootstrap standard error is the empirical standard deviation
        of the resulting statistic estimates.
        """
        values = self._finite_sequence(
            observations,
            "observations",
        )

        if not values:
            raise ValueError(
                "observations cannot be empty."
            )

        self._validate_positive_integer(
            resamples,
            "resamples",
        )
        self._validate_confidence(
            confidence,
        )

        rng = Random(seed)
        sample_size = len(values)

        bootstrap_means = []

        for _ in range(resamples):
            total = 0.0

            for _ in range(sample_size):
                total += values[
                    rng.randrange(sample_size)
                ]

            bootstrap_means.append(
                total / sample_size
            )

        estimate = fmean(values)

        if resamples > 1:
            standard_error = sqrt(
                pvariance(bootstrap_means)
                * resamples
                / (resamples - 1)
            )
        else:
            standard_error = 0.0

        lower_probability = (
            1.0 - confidence
        ) / 2.0

        lower_index = int(
            lower_probability * resamples
        )
        upper_index = int(
            (1.0 - lower_probability)
            * resamples
        ) - 1

        ordered = sorted(
            bootstrap_means
        )

        lower_index = max(
            0,
            min(lower_index, resamples - 1),
        )
        upper_index = max(
            0,
            min(upper_index, resamples - 1),
        )

        return self._result(
            result={
                "estimate": estimate,
                "bootstrap_standard_error": standard_error,
                "confidence_interval": [
                    ordered[lower_index],
                    ordered[upper_index],
                ],
            },
            method="nonparametric_bootstrap_mean",
            precision="numerical",
            assumptions=[
                "The observed sample is representative of the population.",
                "Bootstrap resampling approximates the sampling distribution.",
            ],
            warnings=(
                [
                    "Only one bootstrap resample was requested; "
                    "uncertainty estimation is degenerate."
                ]
                if resamples == 1
                else []
            ),
            verification={
                "observations": sample_size,
                "resamples": resamples,
                "seed": seed,
                "confidence": confidence,
            },
        )

    def markov_chain(
        self,
        transition_matrix: Sequence[Sequence[float]],
        initial_state: int,
        steps: int,
        *,
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simulate a finite-state discrete-time Markov chain.

        For transition matrix $P$,

        $$P_{ij}
        =
        \\Pr(X_{t+1}=j\\mid X_t=i).$$

        Each row must define a probability distribution.
        """
        matrix = self._validate_transition_matrix(
            transition_matrix,
        )

        states = len(matrix)

        if not 0 <= initial_state < states:
            raise ValueError(
                "initial_state must be a valid state index."
            )

        self._validate_nonnegative_integer(
            steps,
            "steps",
        )

        rng = Random(seed)

        state = initial_state
        trajectory = [state]

        for _ in range(steps):
            probabilities = matrix[state]
            draw = rng.random()

            cumulative = 0.0

            for next_state, probability in enumerate(
                probabilities
            ):
                cumulative += probability

                if draw <= cumulative:
                    state = next_state
                    break

            trajectory.append(state)

        counts = [
            trajectory.count(state_index)
            for state_index in range(states)
        ]

        frequencies = [
            count / len(trajectory)
            for count in counts
        ]

        return self._result(
            result={
                "final_state": state,
                "trajectory": trajectory,
                "state_counts": counts,
                "empirical_state_frequencies": frequencies,
            },
            method="finite_markov_chain_simulation",
            precision="numerical",
            assumptions=[
                "The supplied matrix is row-stochastic.",
                "Transitions depend only on the current state.",
            ],
            verification={
                "states": states,
                "steps": steps,
                "seed": seed,
                "row_sums": [
                    sum(row)
                    for row in matrix
                ],
            },
        )

    def branching_process(
        self,
        offspring_probabilities: Sequence[float],
        generations: int,
        *,
        initial_population: int = 1,
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simulate a Galton-Watson branching process.

        ``offspring_probabilities[k]`` is the probability that one individual
        produces exactly $k$ offspring.

        If $Z_t$ denotes the population at generation $t$,

        $$Z_{t+1}
        =
        \\sum_{i=1}^{Z_t} X_{t,i}.$$
        """
        probabilities = self._validate_probability_vector(
            offspring_probabilities,
            "offspring_probabilities",
        )

        self._validate_nonnegative_integer(
            generations,
            "generations",
        )
        self._validate_nonnegative_integer(
            initial_population,
            "initial_population",
        )

        rng = Random(seed)
        population = initial_population
        trajectory = [population]

        extinct = population == 0

        for _ in range(generations):
            if population == 0:
                trajectory.append(0)
                extinct = True
                continue

            next_population = 0

            for _ in range(population):
                draw = rng.random()
                cumulative = 0.0

                for offspring, probability in enumerate(
                    probabilities
                ):
                    cumulative += probability

                    if draw <= cumulative:
                        next_population += offspring
                        break

            population = next_population
            trajectory.append(population)

            if population == 0:
                extinct = True

        return self._result(
            result={
                "final_population": population,
                "population_trajectory": trajectory,
                "extinct": extinct,
                "maximum_population": max(trajectory),
            },
            method="galton_watson_branching_process",
            precision="numerical",
            assumptions=[
                "Individuals reproduce independently.",
                "Offspring distributions are identical across individuals.",
                "The supplied offspring probabilities sum to one.",
            ],
            verification={
                "generations": generations,
                "initial_population": initial_population,
                "seed": seed,
                "probability_sum": sum(probabilities),
            },
        )

    def simulate_ode_euler(
        self,
        derivative: Callable[[float, float], float],
        initial_time: float,
        initial_value: float,
        final_time: float,
        steps: int,
    ) -> dict[str, Any]:
        """Simulate a scalar ODE with explicit Euler integration.

        For

        $$y'(t)=f(t,y),$$

        explicit Euler uses

        $$y_{n+1}
        =
        y_n+h f(t_n,y_n).$$
        """
        initial_time = self._finite_scalar(
            initial_time,
            "initial_time",
        )
        initial_value = self._finite_scalar(
            initial_value,
            "initial_value",
        )
        final_time = self._finite_scalar(
            final_time,
            "final_time",
        )

        self._validate_positive_integer(
            steps,
            "steps",
        )

        if final_time <= initial_time:
            raise ValueError(
                "final_time must be greater than initial_time."
            )

        step = (
            final_time - initial_time
        ) / steps

        times = [initial_time]
        values = [initial_value]

        time = initial_time
        value = initial_value

        for _ in range(steps):
            derivative_value = self._finite_result(
                derivative(time, value),
                "ODE derivative",
            )

            value += step * derivative_value
            time += step

            times.append(time)
            values.append(value)

        return self._result(
            result={
                "times": times,
                "values": values,
                "final_value": value,
                "step_size": step,
            },
            method="explicit_euler",
            precision="numerical",
            assumptions=[
                "The derivative function is sufficiently regular.",
                "The explicit Euler method is stable for the chosen step size.",
            ],
            warnings=[
                "Euler discretization error is not independently estimated."
            ],
            verification={
                "steps": steps,
                "time_interval": [
                    initial_time,
                    final_time,
                ],
            },
        )

    def simulate_ode_rk4(
        self,
        derivative: Callable[[float, float], float],
        initial_time: float,
        initial_value: float,
        final_time: float,
        steps: int,
    ) -> dict[str, Any]:
        """Simulate a scalar ODE with classical fourth-order Runge-Kutta.

        The RK4 update is

        $$y_{n+1}
        =
        y_n
        +
        \\frac{h}{6}
        (k_1+2k_2+2k_3+k_4),$$

        where

        $$k_1=f(t_n,y_n),$$
        $$k_2=f(t_n+h/2,y_n+hk_1/2),$$
        $$k_3=f(t_n+h/2,y_n+hk_2/2),$$
        $$k_4=f(t_n+h,y_n+hk_3).$$
        """
        initial_time = self._finite_scalar(
            initial_time,
            "initial_time",
        )
        initial_value = self._finite_scalar(
            initial_value,
            "initial_value",
        )
        final_time = self._finite_scalar(
            final_time,
            "final_time",
        )

        self._validate_positive_integer(
            steps,
            "steps",
        )

        if final_time <= initial_time:
            raise ValueError(
                "final_time must be greater than initial_time."
            )

        step = (
            final_time - initial_time
        ) / steps

        times = [initial_time]
        values = [initial_value]

        time = initial_time
        value = initial_value

        for _ in range(steps):
            k1 = self._finite_result(
                derivative(time, value),
                "RK4 k1",
            )

            k2 = self._finite_result(
                derivative(
                    time + step / 2.0,
                    value + step * k1 / 2.0,
                ),
                "RK4 k2",
            )

            k3 = self._finite_result(
                derivative(
                    time + step / 2.0,
                    value + step * k2 / 2.0,
                ),
                "RK4 k3",
            )

            k4 = self._finite_result(
                derivative(
                    time + step,
                    value + step * k3,
                ),
                "RK4 k4",
            )

            value += (
                step
                * (
                    k1
                    + 2.0 * k2
                    + 2.0 * k3
                    + k4
                )
                / 6.0
            )
            time += step

            value = self._finite_result(
                value,
                "RK4 state",
            )

            times.append(time)
            values.append(value)

        return self._result(
            result={
                "times": times,
                "values": values,
                "final_value": value,
                "step_size": step,
            },
            method="classical_runge_kutta_fourth_order",
            precision="numerical",
            assumptions=[
                "The derivative function is sufficiently smooth.",
            ],
            warnings=[
                "Adaptive error control is not enabled."
            ],
            verification={
                "steps": steps,
                "time_interval": [
                    initial_time,
                    final_time,
                ],
                "formal_order": 4,
            },
        )

    def compare_ode_methods(
        self,
        derivative: Callable[[float, float], float],
        initial_time: float,
        initial_value: float,
        final_time: float,
        steps: int,
    ) -> dict[str, Any]:
        """Compare explicit Euler and RK4 on the same scalar ODE."""
        euler = self.simulate_ode_euler(
            derivative,
            initial_time,
            initial_value,
            final_time,
            steps,
        )

        rk4 = self.simulate_ode_rk4(
            derivative,
            initial_time,
            initial_value,
            final_time,
            steps,
        )

        euler_value = euler["result"]["final_value"]
        rk4_value = rk4["result"]["final_value"]

        return self._result(
            result={
                "euler": euler["result"],
                "rk4": rk4["result"],
                "final_value_difference": abs(
                    euler_value - rk4_value
                ),
            },
            method="euler_vs_rk4_comparison",
            precision="numerical",
            assumptions=[
                "Both methods use the same initial-value problem.",
                "The difference between methods is used only as a diagnostic.",
            ],
            warnings=[
                "Agreement between numerical methods is evidence of "
                "consistency, not a proof of correctness."
            ],
            verification={
                "steps": steps,
                "higher_order_method": "rk4",
            },
        )

    def geometric_brownian_motion(
        self,
        initial_value: float,
        drift: float,
        volatility: float,
        final_time: float,
        steps: int,
        *,
        paths: int = 1,
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Simulate geometric Brownian motion with Euler-Maruyama.

        For

        $$dX_t
        =
        \\mu X_t\\,dt
        +
        \\sigma X_t\\,dW_t,$$

        the Euler-Maruyama update is

        $$X_{n+1}
        =
        X_n
        +
        \\mu X_n h
        +
        \\sigma X_n\\sqrt{h}Z_n,$$

        where $Z_n\\sim\\mathcal{N}(0,1)$.

        This implementation uses the Box-Muller transform to generate
        standard normal variates using only the standard library.
        """
        initial_value = self._finite_scalar(
            initial_value,
            "initial_value",
        )
        drift = self._finite_scalar(
            drift,
            "drift",
        )
        volatility = self._finite_scalar(
            volatility,
            "volatility",
        )
        final_time = self._finite_scalar(
            final_time,
            "final_time",
        )

        if initial_value < 0.0:
            raise ValueError(
                "initial_value must be non-negative."
            )

        if volatility < 0.0:
            raise ValueError(
                "volatility must be non-negative."
            )

        if final_time <= 0.0:
            raise ValueError(
                "final_time must be positive."
            )

        self._validate_positive_integer(
            steps,
            "steps",
        )
        self._validate_positive_integer(
            paths,
            "paths",
        )

        rng = Random(seed)
        step = final_time / steps
        sqrt_step = sqrt(step)

        final_values = []

        for _ in range(paths):
            value = initial_value

            for _ in range(steps):
                normal = self._standard_normal(
                    rng,
                )

                value += (
                    drift * value * step
                    + volatility
                    * value
                    * sqrt_step
                    * normal
                )

                value = max(
                    0.0,
                    value,
                )

            final_values.append(value)

        empirical_mean = fmean(
            final_values,
        )

        theoretical_mean = (
            initial_value
            * exp(drift * final_time)
        )

        return self._result(
            result={
                "final_values": final_values,
                "empirical_mean": empirical_mean,
                "theoretical_mean": theoretical_mean,
                "absolute_mean_error": abs(
                    empirical_mean - theoretical_mean
                ),
                "time_step": step,
            },
            method="euler_maruyama_geometric_brownian_motion",
            precision="numerical",
            assumptions=[
                "Brownian increments are independent Gaussian variables.",
                "Euler-Maruyama discretization is used.",
                "Theoretical mean assumes the continuous GBM model.",
            ],
            warnings=[
                "The implementation clips negative numerical states to zero."
            ],
            verification={
                "paths": paths,
                "steps": steps,
                "seed": seed,
                "drift": drift,
                "volatility": volatility,
            },
        )

    def estimate_probability(
        self,
        event: Callable[[Random], bool],
        samples: int,
        *,
        seed: int | None = 0,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Estimate the probability of a simulated event.

        If $I_i$ is the indicator of event occurrence,

        $$\\hat{p}
        =
        \\frac{1}{N}
        \\sum_{i=1}^{N} I_i.$$

        The Bernoulli variance estimator is

        $$\\widehat{\\operatorname{Var}}(\\hat p)
        =
        \\frac{\\hat p(1-\\hat p)}{N}.$$
        """
        self._validate_positive_integer(
            samples,
            "samples",
        )
        self._validate_confidence(
            confidence,
        )

        rng = Random(seed)

        successes = 0

        for _ in range(samples):
            outcome = event(rng)

            if not isinstance(outcome, bool):
                raise TypeError(
                    "event must return a boolean."
                )

            successes += int(outcome)

        probability = successes / samples

        standard_error = sqrt(
            probability
            * (1.0 - probability)
            / samples
        )

        critical_value = self._normal_critical_value(
            confidence,
        )
        margin = critical_value * standard_error

        lower = max(
            0.0,
            probability - margin,
        )
        upper = min(
            1.0,
            probability + margin,
        )

        return self._result(
            result={
                "probability": probability,
                "successes": successes,
                "failures": samples - successes,
                "confidence_interval": [
                    lower,
                    upper,
                ],
                "standard_error": standard_error,
            },
            method="bernoulli_monte_carlo_probability",
            precision="numerical",
            assumptions=[
                "Event trials are independent.",
                "The confidence interval uses a normal approximation.",
            ],
            verification={
                "samples": samples,
                "seed": seed,
                "confidence": confidence,
                "probability_range_valid": (
                    0.0 <= probability <= 1.0
                ),
            },
        )

    @staticmethod
    def _standard_normal(
        rng: Random,
    ) -> float:
        """Generate one standard normal variate using Box-Muller."""
        u1 = rng.random()
        u2 = rng.random()

        while u1 <= 0.0:
            u1 = rng.random()

        return sqrt(
            -2.0 * __import__("math").log(u1)
        ) * __import__("math").cos(
            2.0 * __import__("math").pi * u2
        )

    @staticmethod
    def _normal_critical_value(
        confidence: float,
    ) -> float:
        """Approximate the standard-normal critical value.

        The approximation is sufficient for simulation diagnostics and
        avoids introducing a statistics dependency before the dedicated
        statistical engine is implemented.
        """
        if confidence == 0.90:
            return 1.6448536269514722

        if confidence == 0.95:
            return 1.959963984540054

        if confidence == 0.99:
            return 2.5758293035489004

        # Abramowitz-Stegun-style approximation of Phi^{-1}(p).
        probability = (
            0.5 + confidence / 2.0
        )

        if probability <= 0.5 or probability >= 1.0:
            raise ValueError(
                "confidence must lie strictly between 0 and 1."
            )

        # Rational approximation coefficients.
        a1 = -39.6968302866538
        a2 = 220.946098424521
        a3 = -275.928510446969
        a4 = 138.357751867269
        a5 = -30.6647980661472
        a6 = 2.50662827745924

        b1 = -54.4760987982241
        b2 = 161.585836858041
        b3 = -155.698979859887
        b4 = 66.8013118877197
        b5 = -13.2806815528857

        c1 = -0.00778489400243029
        c2 = -0.322396458041136
        c3 = -2.40075827716184
        c4 = -2.54973253934373
        c5 = 4.37466414146497
        c6 = 2.93816398269878

        d1 = 0.00778469570904146
        d2 = 0.32246712907004
        d3 = 2.445134137143
        d4 = 3.75440866190742

        if probability < 0.02425:
            q = sqrt(
                -2.0
                * __import__("math").log(probability)
            )

            return (
                (
                    (
                        (
                            (
                                c1 * q
                                + c2
                            )
                            * q
                            + c3
                        )
                        * q
                        + c4
                    )
                    * q
                    + c5
                )
                * q
                + c6
                / (
                    (
                        (
                            (
                                d1 * q
                                + d2
                            )
                            * q
                            + d3
                        )
                        * q
                        + d4
                    )
                    * q
                    + 1.0
                )
            )

        if probability > 1.0 - 0.02425:
            q = sqrt(
                -2.0
                * __import__("math").log(
                    1.0 - probability
                )
            )

            return -(
                (
                    (
                        (
                            (
                                c1 * q
                                + c2
                            )
                            * q
                            + c3
                        )
                        * q
                        + c4
                    )
                    * q
                    + c5
                )
                * q
                + c6
                / (
                    (
                        (
                            (
                                d1 * q
                                + d2
                            )
                            * q
                            + d3
                        )
                        * q
                        + d4
                    )
                    * q
                    + 1.0
                )
            )

        q = probability - 0.5
        r = q * q

        return (
            (
                (
                    (
                        (
                            a1 * r
                            + a2
                        )
                        * r
                        + a3
                    )
                    * r
                    + a4
                )
                * r
                + a5
            )
            * r
            + a6
        ) * q / (
            (
                (
                    (
                        b1 * r
                        + b2
                    )
                    * r
                    + b3
                )
                * r
                + b4
            )
            * r
            + b5
        ) * r + 1.0

    @staticmethod
    def _validate_transition_matrix(
        matrix: Sequence[Sequence[float]],
    ) -> list[list[float]]:
        """Validate a row-stochastic transition matrix."""
        if isinstance(matrix, (str, bytes)):
            raise TypeError(
                "transition_matrix must be a sequence of rows."
            )

        rows = [
            SimulationTool._finite_sequence(
                row,
                f"transition_matrix[{index}]",
            )
            for index, row in enumerate(matrix)
        ]

        if not rows:
            raise ValueError(
                "transition_matrix cannot be empty."
            )

        dimension = len(rows)

        if any(len(row) != dimension for row in rows):
            raise ValueError(
                "transition_matrix must be square."
            )

        for index, row in enumerate(rows):
            if any(
                probability < 0.0 or probability > 1.0
                for probability in row
            ):
                raise ValueError(
                    f"transition_matrix row {index} "
                    "contains an invalid probability."
                )

            if abs(sum(row) - 1.0) > 1e-12:
                raise ValueError(
                    f"transition_matrix row {index} "
                    "must sum to one."
                )

        return rows

    @staticmethod
    def _validate_probability_vector(
        probabilities: Sequence[float],
        name: str,
    ) -> list[float]:
        """Validate a discrete probability vector."""
        values = SimulationTool._finite_sequence(
            probabilities,
            name,
        )

        if not values:
            raise ValueError(
                f"{name} cannot be empty."
            )

        if any(
            probability < 0.0 or probability > 1.0
            for probability in values
        ):
            raise ValueError(
                f"{name} contains an invalid probability."
            )

        if abs(sum(values) - 1.0) > 1e-12:
            raise ValueError(
                f"{name} must sum to one."
            )

        return values

    @staticmethod
    def _finite_scalar(
        value: float,
        name: str,
    ) -> float:
        """Validate and normalize a finite scalar."""
        if isinstance(value, bool):
            raise TypeError(
                f"{name} must be a real scalar."
            )

        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{name} must be a real scalar."
            ) from exc

        if not isfinite(numeric):
            raise ValueError(
                f"{name} must be finite."
            )

        return numeric

    @classmethod
    def _finite_result(
        cls,
        value: float,
        name: str,
    ) -> float:
        """Validate a computed scalar result."""
        return cls._finite_scalar(
            value,
            name,
        )

    @classmethod
    def _finite_sequence(
        cls,
        values: Sequence[float],
        name: str,
    ) -> list[float]:
        """Validate a finite numerical sequence."""
        if isinstance(values, (str, bytes)):
            raise TypeError(
                f"{name} must be a numerical sequence."
            )

        try:
            sequence = list(values)
        except TypeError as exc:
            raise TypeError(
                f"{name} must be a numerical sequence."
            ) from exc

        return [
            cls._finite_scalar(
                value,
                f"{name}[{index}]",
            )
            for index, value in enumerate(sequence)
        ]

    @staticmethod
    def _validate_positive_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate a strictly positive integer."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{name} must be an integer."
            )

        if value <= 0:
            raise ValueError(
                f"{name} must be positive."
            )

    @staticmethod
    def _validate_nonnegative_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate a non-negative integer."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{name} must be an integer."
            )

        if value < 0:
            raise ValueError(
                f"{name} must be non-negative."
            )

    @staticmethod
    def _validate_confidence(
        confidence: float,
    ) -> None:
        """Validate a confidence level."""
        if not 0.0 < confidence < 1.0:
            raise ValueError(
                "confidence must lie strictly between 0 and 1."
            )

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: SimulationTool | None = None


def get_simulation_tool() -> SimulationTool:
    """Return the lazily initialized default simulation tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = SimulationTool()

    return _default_tool


def monte_carlo_mean(
    function: Callable[[Random], float],
    samples: int,
    *,
    seed: int | None = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate an expectation using Monte Carlo sampling."""
    return get_simulation_tool().monte_carlo_mean(
        function,
        samples,
        seed=seed,
        confidence=confidence,
    )


def monte_carlo_integral(
    function: Callable[[float], float],
    lower: float,
    upper: float,
    samples: int,
    *,
    seed: int | None = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate a definite integral by Monte Carlo."""
    return get_simulation_tool().monte_carlo_integral(
        function,
        lower,
        upper,
        samples,
        seed=seed,
        confidence=confidence,
    )


def bootstrap_mean(
    observations: Sequence[float],
    resamples: int,
    *,
    seed: int | None = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate uncertainty of a sample mean using bootstrap resampling."""
    return get_simulation_tool().bootstrap_mean(
        observations,
        resamples,
        seed=seed,
        confidence=confidence,
    )


def random_walk(
    steps: int,
    *,
    dimensions: int = 1,
    step_size: float = 1.0,
    seed: int | None = 0,
    drift: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Simulate a symmetric lattice random walk."""
    return get_simulation_tool().random_walk(
        steps,
        dimensions=dimensions,
        step_size=step_size,
        seed=seed,
        drift=drift,
    )


def random_walk_ensemble(
    walks: int,
    steps: int,
    *,
    dimensions: int = 1,
    step_size: float = 1.0,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Simulate an ensemble of independent random walks."""
    return get_simulation_tool().random_walk_ensemble(
        walks,
        steps,
        dimensions=dimensions,
        step_size=step_size,
        seed=seed,
    )


def markov_chain(
    transition_matrix: Sequence[Sequence[float]],
    initial_state: int,
    steps: int,
    *,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Simulate a finite-state discrete-time Markov chain."""
    return get_simulation_tool().markov_chain(
        transition_matrix,
        initial_state,
        steps,
        seed=seed,
    )


def branching_process(
    offspring_probabilities: Sequence[float],
    generations: int,
    *,
    initial_population: int = 1,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Simulate a Galton-Watson branching process."""
    return get_simulation_tool().branching_process(
        offspring_probabilities,
        generations,
        initial_population=initial_population,
        seed=seed,
    )


def simulate_ode_euler(
    derivative: Callable[[float, float], float],
    initial_time: float,
    initial_value: float,
    final_time: float,
    steps: int,
) -> dict[str, Any]:
    """Simulate a scalar ODE with explicit Euler integration."""
    return get_simulation_tool().simulate_ode_euler(
        derivative,
        initial_time,
        initial_value,
        final_time,
        steps,
    )


def simulate_ode_rk4(
    derivative: Callable[[float, float], float],
    initial_time: float,
    initial_value: float,
    final_time: float,
    steps: int,
) -> dict[str, Any]:
    """Simulate a scalar ODE with classical fourth-order Runge-Kutta."""
    return get_simulation_tool().simulate_ode_rk4(
        derivative,
        initial_time,
        initial_value,
        final_time,
        steps,
    )


def compare_ode_methods(
    derivative: Callable[[float, float], float],
    initial_time: float,
    initial_value: float,
    final_time: float,
    steps: int,
) -> dict[str, Any]:
    """Compare explicit Euler and RK4 on the same scalar ODE."""
    return get_simulation_tool().compare_ode_methods(
        derivative,
        initial_time,
        initial_value,
        final_time,
        steps,
    )


def geometric_brownian_motion(
    initial_value: float,
    drift: float,
    volatility: float,
    final_time: float,
    steps: int,
    *,
    paths: int = 1,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Simulate geometric Brownian motion with Euler-Maruyama."""
    return get_simulation_tool().geometric_brownian_motion(
        initial_value,
        drift,
        volatility,
        final_time,
        steps,
        paths=paths,
        seed=seed,
    )


def estimate_probability(
    event: Callable[[Random], bool],
    samples: int,
    *,
    seed: int | None = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate the probability of a simulated event."""
    return get_simulation_tool().estimate_probability(
        event,
        samples,
        seed=seed,
        confidence=confidence,
    )


__all__ = [
    "SimulationTool",
    "bootstrap_mean",
    "branching_process",
    "compare_ode_methods",
    "estimate_probability",
    "geometric_brownian_motion",
    "get_simulation_tool",
    "markov_chain",
    "monte_carlo_integral",
    "monte_carlo_mean",
    "random_walk",
    "random_walk_ensemble",
    "simulate_ode_euler",
    "simulate_ode_rk4",
]
