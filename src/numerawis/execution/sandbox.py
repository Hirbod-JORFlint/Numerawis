"""Subprocess isolation and resource-control primitives.

The sandbox layer creates a short-lived Python subprocess with a sanitized
environment and, where supported, operating-system resource limits.

This is intentionally a process-isolation layer rather than a claim of
security-grade sandboxing. Arbitrary Python code should only be executed in a
container, VM, or similarly hardened environment when the source of the code
is untrusted.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from numerawis.execution.limits import ExecutionLimits


@dataclass(frozen=True, slots=True)
class SandboxResult:
    """Raw result produced by the subprocess layer.

    Parameters
    ----------
    return_code:
        Process exit status, or ``None`` if the process was terminated before
        an exit status became available.
    stdout:
        Captured standard output.
    stderr:
        Captured standard error.
    timed_out:
        Whether the process exceeded the wall-clock timeout.
    output_truncated:
        Whether captured output exceeded the configured retention limit.
    duration_seconds:
        Wall-clock execution duration.
    """

    return_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    output_truncated: bool
    duration_seconds: float


class Sandbox:
    """Execute Python source in a short-lived subprocess."""

    def __init__(
        self,
        limits: ExecutionLimits | None = None,
        *,
        python_executable: str | None = None,
        working_directory: str | Path | None = None,
    ) -> None:
        """Initialize a sandbox.

        Parameters
        ----------
        limits:
            Resource policy for executions.
        python_executable:
            Python interpreter to invoke.
        working_directory:
            Optional directory used as the subprocess working directory.
            When omitted, a temporary directory is created for each run.
        """
        self._limits = (
            limits
            if limits is not None
            else ExecutionLimits.conservative()
        )

        self._python_executable = (
            python_executable
            if python_executable is not None
            else sys.executable
        )

        self._working_directory = (
            Path(working_directory)
            if working_directory is not None
            else None
        )

    @property
    def limits(self) -> ExecutionLimits:
        """Return the configured resource policy."""
        return self._limits

    def execute(
        self,
        source: str,
        *,
        argv: Sequence[str] = (),
        stdin: str | None = None,
        environment: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Execute Python source in an isolated subprocess.

        Parameters
        ----------
        source:
            Python source code.
        argv:
            Additional arguments passed to the generated Python script.
        stdin:
            Optional standard-input payload.
        environment:
            Optional additional environment variables.

        Returns
        -------
        SandboxResult
            Raw process execution information.
        """
        if not isinstance(
            source,
            str,
        ):
            raise TypeError(
                "source must be a string."
            )

        source_bytes = source.encode(
            "utf-8"
        )

        if len(source_bytes) > self._limits.max_input_bytes:
            raise ValueError(
                "Source exceeds the configured maximum input size."
            )

        if self._working_directory is not None:
            self._working_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

        with TemporaryDirectory(
            prefix="numerawis-"
        ) as temporary_directory:
            working_directory = (
                self._working_directory
                if self._working_directory is not None
                else Path(
                    temporary_directory
                )
            )

            script_path = (
                working_directory
                / "__numerawis_script__.py"
            )

            script_path.write_bytes(
                source_bytes
            )

            command = [
                self._python_executable,
                "-I",
                "-B",
                str(script_path),
                *[
                    str(argument)
                    for argument in argv
                ],
            ]

            env = self._build_environment(
                environment
            )

            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(
                    working_directory
                ),
                env=env,
                start_new_session=True,
                preexec_fn=(
                    self._build_posix_preexec()
                    if os.name == "posix"
                    else None
                ),
            )

            return self._communicate(
                process,
                stdin=stdin,
            )

    def _communicate(
        self,
        process: subprocess.Popen[bytes],
        *,
        stdin: str | None,
    ) -> SandboxResult:
        """Communicate with a running process and enforce the timeout."""
        import time

        start = time.monotonic()
        timed_out = False

        encoded_stdin = (
            None
            if stdin is None
            else stdin.encode(
                "utf-8"
            )
        )

        try:
            stdout, stderr = process.communicate(
                input=encoded_stdin,
                timeout=self._limits.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            self._terminate_process_group(
                process
            )

            stdout, stderr = process.communicate()

            stdout = (
                exc.stdout
                if exc.stdout is not None
                else stdout
            )
            stderr = (
                exc.stderr
                if exc.stderr is not None
                else stderr
            )

        duration = (
            time.monotonic()
            - start
        )

        stdout_text = self._decode_output(
            stdout
        )
        stderr_text = self._decode_output(
            stderr
        )

        stdout_text, stderr_text, truncated = (
            self._truncate_output(
                stdout_text,
                stderr_text,
            )
        )

        return SandboxResult(
            return_code=process.returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            output_truncated=truncated,
            duration_seconds=duration,
        )

    def _build_environment(
        self,
        additional: dict[str, str] | None,
    ) -> dict[str, str]:
        """Construct a minimal sanitized subprocess environment."""
        inherited = os.environ

        allowed_keys = {
            "PATH",
            "PYTHONPATH",
            "PYTHONHOME",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "HOME",
            "USERPROFILE",
        }

        environment = {
            key: value
            for key, value in inherited.items()
            if key in allowed_keys
        }

        environment["PYTHONNOUSERSITE"] = "1"

        if additional is not None:
            for key, value in additional.items():
                environment[str(key)] = str(value)

        return environment

    def _build_posix_preexec(self):
        """Build a POSIX resource-limit callback when supported."""
        limits = self._limits

        def apply_limits() -> None:
            """Apply process limits immediately before ``exec``."""
            import resource

            if limits.cpu_seconds is not None:
                cpu_limit = max(
                    1,
                    int(
                        limits.cpu_seconds
                    ),
                )

                resource.setrlimit(
                    resource.RLIMIT_CPU,
                    (
                        cpu_limit,
                        cpu_limit + 1,
                    ),
                )

            if limits.memory_bytes is not None:
                resource.setrlimit(
                    resource.RLIMIT_AS,
                    (
                        limits.memory_bytes,
                        limits.memory_bytes,
                    ),
                )

            if limits.max_processes is not None:
                resource.setrlimit(
                    resource.RLIMIT_NPROC,
                    (
                        limits.max_processes,
                        limits.max_processes,
                    ),
                )

            if limits.max_open_files is not None:
                resource.setrlimit(
                    resource.RLIMIT_NOFILE,
                    (
                        limits.max_open_files,
                        limits.max_open_files,
                    ),
                )

        return apply_limits

    @staticmethod
    def _terminate_process_group(
        process: subprocess.Popen[bytes],
    ) -> None:
        """Terminate a process and its descendants."""
        if process.poll() is not None:
            return

        if os.name == "posix":
            try:
                os.killpg(
                    process.pid,
                    signal.SIGTERM,
                )
            except ProcessLookupError:
                return

            try:
                process.wait(
                    timeout=1.0
                )
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(
                        process.pid,
                        signal.SIGKILL,
                    )
                except ProcessLookupError:
                    pass
        else:
            process.terminate()

            try:
                process.wait(
                    timeout=1.0
                )
            except subprocess.TimeoutExpired:
                process.kill()

    @staticmethod
    def _decode_output(
        payload: bytes | str | None,
    ) -> str:
        """Decode subprocess output robustly."""
        if payload is None:
            return ""

        if isinstance(
            payload,
            str,
        ):
            return payload

        return payload.decode(
            "utf-8",
            errors="replace",
        )

    def _truncate_output(
        self,
        stdout: str,
        stderr: str,
    ) -> tuple[str, str, bool]:
        """Truncate combined output to the configured byte limit."""
        limit = self._limits.max_output_bytes

        stdout_bytes = stdout.encode(
            "utf-8"
        )
        stderr_bytes = stderr.encode(
            "utf-8"
        )

        if (
            len(stdout_bytes)
            + len(stderr_bytes)
            <= limit
        ):
            return (
                stdout,
                stderr,
                False,
            )

        remaining = limit

        stdout_bytes = stdout_bytes[
            :remaining
        ]
        remaining -= len(
            stdout_bytes
        )

        stderr_bytes = stderr_bytes[
            :max(
                remaining,
                0,
            )
        ]

        return (
            stdout_bytes.decode(
                "utf-8",
                errors="replace",
            ),
            stderr_bytes.decode(
                "utf-8",
                errors="replace",
            ),
            True,
        )


__all__ = [
    "Sandbox",
    "SandboxResult",
]
