"""Public mathematical operations exposed by Numerawis.

The tools package exposes reasoning-oriented operations rather than raw
third-party library functions.

Verification is exposed through ``verify_claim`` as the canonical
high-level operation. Internal callers may additionally use
``VerificationTool`` when dependency injection is required.
"""

from __future__ import annotations

from numerawis.tools.arithmetic import (
    add,
    calculate,
    divide,
    multiply,
    subtract,
)
from numerawis.tools.verification import (
    VerificationTool,
    get_verification_tool,
    verify_claim,
)

__all__ = [
    "VerificationTool",
    "add",
    "calculate",
    "divide",
    "get_verification_tool",
    "multiply",
    "subtract",
    "verify_claim",
]
