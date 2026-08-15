"""Serialization utilities for Numerawis.

Numerawis tools may produce values originating from standard Python,
NumPy, SymPy, mpmath, dataclasses, mappings, and other computational
backends. This module converts those values into deterministic JSON-safe
representations without forcing higher-level tools to know about every
backend-specific type.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
from collections.abc import Mapping, Sequence, Set
from enum import Enum
from pathlib import Path
from typing import Any


class SerializationError(TypeError):
    """Raised when an object cannot be serialized safely."""


def to_jsonable(
    value: Any,
    *,
    preserve_special_floats: bool = True,
) -> Any:
    """Convert a Python value into a JSON-compatible representation.

    Parameters
    ----------
    value:
        Value to convert.
    preserve_special_floats:
        If ``True``, non-finite floating-point values are represented by
        explicit strings such as ``"NaN"`` and ``"Infinity"``. This avoids
        emitting non-standard JSON numeric tokens.

    Returns
    -------
    Any
        JSON-compatible value.

    Raises
    ------
    SerializationError
        If the object cannot be converted safely.
    """
    if value is None:
        return None

    if isinstance(
        value,
        bool,
    ):
        return value

    if isinstance(
        value,
        int,
    ):
        return value

    if isinstance(
        value,
        float,
    ):
        return _serialize_float(
            value,
            preserve_special_floats=preserve_special_floats,
        )

    if isinstance(
        value,
        str,
    ):
        return value

    if isinstance(
        value,
        bytes,
    ):
        return value.decode(
            "utf-8",
            errors="replace",
        )

    if isinstance(
        value,
        Enum,
    ):
        return to_jsonable(
            value.value,
            preserve_special_floats=preserve_special_floats,
        )

    if isinstance(
        value,
        Path,
    ):
        return str(value)

    if isinstance(
        value,
        (datetime.datetime, datetime.date),
    ):
        return value.isoformat()

    if dataclasses.is_dataclass(
        value
    ) and not isinstance(
        value,
        type,
    ):
        return to_jsonable(
            dataclasses.asdict(
                value
            ),
            preserve_special_floats=preserve_special_floats,
        )

    if isinstance(
        value,
        Mapping,
    ):
        return _serialize_mapping(
            value,
            preserve_special_floats=preserve_special_floats,
        )

    if isinstance(
        value,
        Set,
    ):
        serialized = [
            to_jsonable(
                item,
                preserve_special_floats=preserve_special_floats,
            )
            for item in value
        ]

        return sorted(
            serialized,
            key=_stable_sort_key,
        )

    if isinstance(
        value,
        Sequence,
    ):
        return [
            to_jsonable(
                item,
                preserve_special_floats=preserve_special_floats,
            )
            for item in value
        ]

    converted = _try_backend_conversion(
        value
    )

    if converted is not None:
        return to_jsonable(
            converted,
            preserve_special_floats=preserve_special_floats,
        )

    if hasattr(
        value,
        "to_dict",
    ) and callable(
        value.to_dict
    ):
        try:
            return to_jsonable(
                value.to_dict(),
                preserve_special_floats=preserve_special_floats,
            )
        except Exception as exc:
            raise SerializationError(
                f"Unable to serialize {type(value).__name__} via to_dict()."
            ) from exc

    raise SerializationError(
        "Object of type "
        f"{type(value).__name__!r} is not JSON serializable."
    )


def dumps(
    value: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
) -> str:
    """Serialize a value into deterministic JSON.

    Parameters
    ----------
    value:
        Value to serialize.
    indent:
        Optional JSON indentation.
    sort_keys:
        Whether mapping keys should be sorted.
    ensure_ascii:
        Whether non-ASCII characters should be escaped.

    Returns
    -------
    str
        JSON representation.
    """
    jsonable = to_jsonable(
        value
    )

    try:
        return json.dumps(
            jsonable,
            indent=indent,
            sort_keys=sort_keys,
            ensure_ascii=ensure_ascii,
            allow_nan=False,
        )
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise SerializationError(
            "Unable to encode value as JSON."
        ) from exc


def loads(
    payload: str | bytes | bytearray,
) -> Any:
    """Deserialize a JSON document.

    Parameters
    ----------
    payload:
        JSON text.

    Returns
    -------
    Any
        Deserialized Python value.

    Raises
    ------
    SerializationError
        If the input is not valid JSON.
    """
    try:
        return json.loads(
            payload
        )
    except (
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        raise SerializationError(
            "Invalid JSON payload."
        ) from exc


def _serialize_float(
    value: float,
    *,
    preserve_special_floats: bool,
) -> float | str | None:
    """Serialize a floating-point value."""
    if math.isfinite(
        value
    ):
        return value

    if not preserve_special_floats:
        return None

    if math.isnan(
        value
    ):
        return "NaN"

    if value > 0:
        return "Infinity"

    return "-Infinity"


def _serialize_mapping(
    value: Mapping[Any, Any],
    *,
    preserve_special_floats: bool,
) -> dict[str, Any]:
    """Serialize a mapping using JSON-compatible string keys."""
    result: dict[str, Any] = {}

    for key, item in value.items():
        if isinstance(
            key,
            str,
        ):
            normalized_key = key
        else:
            normalized_key = str(
                to_jsonable(
                    key,
                    preserve_special_floats=preserve_special_floats,
                )
            )

        result[normalized_key] = to_jsonable(
            item,
            preserve_special_floats=preserve_special_floats,
        )

    return result


def _try_backend_conversion(
    value: Any,
) -> Any | None:
    """Try optional backend conversion without importing backends eagerly."""
    tolist = getattr(
        value,
        "tolist",
        None,
    )

    if callable(
        tolist
    ):
        try:
            return tolist()
        except Exception:
            pass

    item = getattr(
        value,
        "item",
        None,
    )

    if callable(
        item
    ):
        try:
            return item()
        except Exception:
            pass

    if hasattr(
        value,
        "as_expr",
    ):
        try:
            return str(
                value
            )
        except Exception:
            pass

    return None


def _stable_sort_key(
    value: Any,
) -> str:
    """Build a deterministic sorting key for serialized set elements."""
    try:
        return dumps(
            value
        )
    except SerializationError:
        return repr(
            value
        )


__all__ = [
    "SerializationError",
    "dumps",
    "loads",
    "to_jsonable",
]
