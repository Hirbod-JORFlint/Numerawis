"""Exceptions raised by Numerawis mathematical data models."""

from __future__ import annotations


class ModelError(ValueError):
    """Base exception for invalid Numerawis model data."""


class ModelValidationError(ModelError):
    """Raised when model data fails validation."""


class UnsupportedModelValueError(ModelError):
    """Raised when a model receives an unsupported value or representation."""