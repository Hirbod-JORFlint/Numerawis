"""Public mathematical tools exposed by Numerawis.

The tools package provides reasoning-oriented mathematical operations.
Low-level numerical and symbolic backends remain behind the public tool
interfaces.

Imports in this module intentionally expose functions rather than backend
classes so the MCP registry can register stable callable operations.
"""

from __future__ import annotations

from numerawis.tools.arithmetic import (
    add,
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
    "divide",
    "get_verification_tool",
    "multiply",
    "subtract",
    "verify_claim",
]
