"""Unit tests for Numerawis JSON serialization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path

import numpy as np
import pytest

from numerawis.utils.serialization import (
    SerializationError,
    dumps,
    loads,
    to_jsonable,
)


class ExampleStatus(Enum):
    """Enumeration used to test enum serialization."""

    READY = "ready"
    COMPLETE = "complete"


@dataclass(frozen=True)
class ExampleRecord:
    """Dataclass used to test structured serialization."""

    name: str
    value: int


def test_to_jsonable_preserves_json_primitives() -> None:
    """JSON-compatible primitive values should remain unchanged."""
    values = (
        None,
        True,
        False,
        0,
        3.5,
        "text",
    )

    for value in values:
        assert to_jsonable(
            value
        ) == value


def test_to_jsonable_converts_tuple_to_list() -> None:
    """Tuples should become JSON-compatible lists."""
    result = to_jsonable(
        (
            1,
            2,
            3,
        )
    )

    assert result == [
        1,
        2,
        3,
    ]


def test_to_jsonable_recursively_converts_nested_values() -> None:
    """Nested containers should be converted recursively."""
    value = {
        "values": (
            1,
            {
                "nested": 2,
            },
        ),
    }

    result = to_jsonable(
        value
    )

    assert result == {
        "values": [
            1,
            {
                "nested": 2,
            },
        ],
    }


def test_to_jsonable_converts_set_to_jsonable_collection() -> None:
    """Sets should be converted to a JSON-compatible collection."""
    result = to_jsonable(
        {
            1,
            2,
            3,
        }
    )

    assert set(
        result
    ) == {
        1,
        2,
        3,
    }


def test_to_jsonable_converts_dataclass() -> None:
    """Dataclass instances should become JSON-compatible mappings."""
    record = ExampleRecord(
        name="example",
        value=42,
    )

    result = to_jsonable(
        record
    )

    assert result == {
        "name": "example",
        "value": 42,
    }


def test_to_jsonable_converts_enum_to_value() -> None:
    """Enum values should serialize through their underlying value."""
    result = to_jsonable(
        ExampleStatus.READY
    )

    assert result == "ready"


def test_to_jsonable_converts_path() -> None:
    """Path objects should become strings."""
    path = Path(
        "results/output.json"
    )

    result = to_jsonable(
        path
    )

    assert result == str(
        path
    )


def test_to_jsonable_converts_date() -> None:
    """Date values should become ISO-compatible strings."""
    value = date(
        2026,
        8,
        12,
    )

    result = to_jsonable(
        value
    )

    assert result == "2026-08-12"


def test_to_jsonable_converts_datetime() -> None:
    """Datetime values should become ISO-compatible strings."""
    value = datetime(
        2026,
        8,
        12,
        12,
        30,
        45,
        tzinfo=timezone.utc,
    )

    result = to_jsonable(
        value
    )

    assert result == (
        "2026-08-12T12:30:45+00:00"
    )


def test_to_jsonable_converts_numpy_scalar() -> None:
    """NumPy scalar values should become native Python values."""
    integer = to_jsonable(
        np.int64(7)
    )

    floating = to_jsonable(
        np.float64(2.5)
    )

    assert integer == 7
    assert isinstance(
        integer,
        int,
    )

    assert floating == 2.5
    assert isinstance(
        floating,
        float,
    )


def test_to_jsonable_converts_numpy_array() -> None:
    """NumPy arrays should become nested Python lists."""
    value = np.array(
        [
            [1, 2],
            [3, 4],
        ],
        dtype=np.int64,
    )

    result = to_jsonable(
        value
    )

    assert result == [
        [1, 2],
        [3, 4],
    ]


def test_dumps_returns_json_string() -> None:
    """The dumps helper should produce a JSON string."""
    result = dumps(
        {
            "status": "success",
            "value": 42,
        }
    )

    assert isinstance(
        result,
        str,
    )

    assert '"status"' in result
    assert '"success"' in result


def test_dumps_and_loads_round_trip_mapping() -> None:
    """Serializable mappings should survive a dumps/loads round trip."""
    value = {
        "status": "success",
        "result": 42,
        "warnings": [],
        "verification": {
            "symbolic": True,
        },
    }

    encoded = dumps(
        value
    )

    decoded = loads(
        encoded
    )

    assert decoded == value


def test_dumps_and_loads_round_trip_nested_data() -> None:
    """Nested JSON-compatible data should round-trip without alteration."""
    value = {
        "values": [
            1,
            2,
            {
                "name": "nested",
                "active": True,
            },
        ],
        "metadata": {
            "precision": "exact",
        },
    }

    assert loads(
        dumps(
            value
        )
    ) == value


def test_dumps_accepts_numpy_values() -> None:
    """NumPy values should be accepted through JSON normalization."""
    value = {
        "array": np.array(
            [1, 2, 3],
            dtype=np.int64,
        ),
        "scalar": np.float64(
            1.25
        ),
    }

    encoded = dumps(
        value
    )

    decoded = loads(
        encoded
    )

    assert decoded == {
        "array": [
            1,
            2,
            3,
        ],
        "scalar": 1.25,
    }


def test_dumps_accepts_dataclasses() -> None:
    """Dataclass results should be serializable."""
    record = ExampleRecord(
        name="test",
        value=10,
    )

    decoded = loads(
        dumps(
            record
        )
    )

    assert decoded == {
        "name": "test",
        "value": 10,
    }


def test_loads_decodes_json_object() -> None:
    """loads should decode a JSON object into a Python mapping."""
    result = loads(
        '{"status": "success", "result": 10}'
    )

    assert result == {
        "status": "success",
        "result": 10,
    }


def test_loads_decodes_json_array() -> None:
    """loads should decode JSON arrays into Python lists."""
    result = loads(
        "[1, 2, 3]"
    )

    assert result == [
        1,
        2,
        3,
    ]


def test_loads_rejects_invalid_json() -> None:
    """Malformed JSON should produce the serialization error type."""
    with pytest.raises(
        SerializationError,
    ):
        loads(
            '{"invalid":'
        )


def test_dumps_rejects_unserializable_object() -> None:
    """Unsupported objects should produce a useful serialization failure."""

    class Unsupported:
        """Object intentionally lacking a serialization representation."""

    with pytest.raises(
        SerializationError,
    ):
        dumps(
            Unsupported()
        )


def test_to_jsonable_rejects_unsupported_object() -> None:
    """Unsupported objects should not silently become arbitrary strings."""

    class Unsupported:
        """Object intentionally lacking a serialization representation."""

    with pytest.raises(
        SerializationError,
    ):
        to_jsonable(
            Unsupported()
        )
