"""Execution subsystem for Numerawis.

The execution package provides controlled subprocess execution for numerical
experiments and computational workloads.

It exposes:
- :class:`ExecutionLimits` for resource policy;
- :class:`Sandbox` for subprocess isolation;
- :class:`ExecutionRunner` for high-level structured execution.
"""

from __future__ import annotations

from numerawis.execution.limits import (
    ExecutionLimits,
    LimitValidationError,
)
from numerawis.execution.runner import (
    ExecutionResult,
    ExecutionRunner,
)
from numerawis.execution.sandbox import (
    Sandbox,
    SandboxResult,
)

__all__ = [
    "ExecutionLimits",
    "ExecutionResult",
    "ExecutionRunner",
    "LimitValidationError",
    "Sandbox",
    "SandboxResult",
]
