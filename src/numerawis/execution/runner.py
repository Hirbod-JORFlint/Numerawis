"""High-level execution runner for Numerawis.

The runner coordinates source validation, sandbox execution, exception
classification, and conversion into the structured result representation used
throughout Numerawis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from numerawis.execution.limits import ExecutionLimits
from numerawis.execution.sandbox import Sandbox, SandboxResult


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Structured result of a Python execution."""

    status: str
    result: Any
    stdout: str
    stderr: str
    return_code: int | None
    duration_seconds: float
    timed_out: bool
    output_truncated: bool
    method: str = "python_subprocess"
    precision: str = "runtime"
    error_estimate: None = None
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    verification: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into a JSON-compatible dictionary."""
        return {
            "status": self.status,
            "result": self.result,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "return_code": self.return_code,
            "duration_seconds": self.duration_seconds,
            "timed_out": self.timed_out,
            "output_truncated": self.output_truncated,
            "method": self.method,
            "precision": self.precision,
            "error_estimate": self.error_estimate,
            "assumptions": list(
                self.assumptions
            ),
            "warnings": list(
                self.warnings
            ),
            "verification": self.verification,
        }


class ExecutionRunner:
    """High-level Python execution service."""

    def __init__(
        self,
        *,
        limits: ExecutionLimits | None = None,
        sandbox: Sandbox | None = None,
        allow_execution: bool = True,
    ) -> None:
        """Initialize the execution runner."""
        self._sandbox = (
            sandbox
            if sandbox is not None
            else Sandbox(
                limits=limits
            )
        )

        self._allow_execution = bool(
            allow_execution
        )

    @property
    def limits(self) -> ExecutionLimits:
        """Return the active execution limits."""
        return self._sandbox.limits

    @property
    def allow_execution(self) -> bool:
        """Return whether execution is enabled."""
        return self._allow_execution

    def run(
        self,
        source: str,
        *,
        stdin: str | None = None,
        argv: tuple[str, ...] = (),
        environment: dict[str, str] | None = None,
    ) -> ExecutionResult:
        """Execute Python source under the configured policy.

        Parameters
        ----------
        source:
            Python source code.
        stdin:
            Optional standard input.
        argv:
            Optional script arguments.
        environment:
            Optional additional environment variables.

        Returns
        -------
        ExecutionResult
            Structured execution result.
        """
        if not self._allow_execution:
            return ExecutionResult(
                status="disabled",
                result=None,
                stdout="",
                stderr="",
                return_code=None,
                duration_seconds=0.0,
                timed_out=False,
                output_truncated=False,
                warnings=(
                    "Code execution is disabled by configuration.",
                ),
            )

        try:
            self._validate_source(
                source
            )

            raw = self._sandbox.execute(
                source,
                stdin=stdin,
                argv=argv,
                environment=environment,
            )

            return self._classify(
                raw
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            return ExecutionResult(
                status="invalid_request",
                result=None,
                stdout="",
                stderr=str(exc),
                return_code=None,
                duration_seconds=0.0,
                timed_out=False,
                output_truncated=False,
                warnings=(
                    str(exc),
                ),
            )
        except Exception as exc:
            return ExecutionResult(
                status="execution_error",
                result=None,
                stdout="",
                stderr=str(exc),
                return_code=None,
                duration_seconds=0.0,
                timed_out=False,
                output_truncated=False,
                warnings=(
                    "The execution subsystem failed before or during "
                    "subprocess creation.",
                ),
            )

    def run_expression(
        self,
        expression: str,
    ) -> ExecutionResult:
        """Execute a small Python expression and capture its representation.

        The expression is passed through ``repr`` by the generated script
        rather than interpolated into a shell command, preventing shell
        parsing from becoming part of the execution path.
        """
        if not isinstance(
            expression,
            str,
        ):
            return ExecutionResult(
                status="invalid_request",
                result=None,
                stdout="",
                stderr="expression must be a string.",
                return_code=None,
                duration_seconds=0.0,
                timed_out=False,
                output_truncated=False,
            )

        source = (
            "result = ("
            + expression
            + ")\n"
            "print(repr(result))\n"
        )

        return self.run(
            source
        )

    @staticmethod
    def _validate_source(
        source: str,
    ) -> None:
        """Validate source before passing it to the sandbox."""
        if not isinstance(
            source,
            str,
        ):
            raise TypeError(
                "source must be a string."
            )

        if not source.strip():
            raise ValueError(
                "source must not be empty."
            )

        if "\x00" in source:
            raise ValueError(
                "source contains a null byte."
            )

    @staticmethod
    def _classify(
        result: SandboxResult,
    ) -> ExecutionResult:
        """Convert a sandbox result into a structured execution result."""
        warnings: list[str] = []

        if result.timed_out:
            status = "timeout"
            warnings.append(
                "Execution exceeded the configured wall-clock limit."
            )
        elif result.return_code == 0:
            status = "success"
        else:
            status = "runtime_error"

        if result.output_truncated:
            warnings.append(
                "Combined stdout/stderr exceeded the configured "
                "output limit and was truncated."
            )

        return ExecutionResult(
            status=status,
            result=None,
            stdout=result.stdout,
            stderr=result.stderr,
            return_code=result.return_code,
            duration_seconds=result.duration_seconds,
            timed_out=result.timed_out,
            output_truncated=result.output_truncated,
            warnings=tuple(
                warnings
            ),
            verification={
                "process_isolated": True,
                "execution_succeeded": (
                    result.return_code == 0
                    and not result.timed_out
                ),
            },
        )


__all__ = [
    "ExecutionResult",
    "ExecutionRunner",
]
