"""General-purpose utility functions for Numerawis.

The utilities package provides infrastructure shared across Numerawis without
depending on higher-level mathematical tools, engines, verification, or the
MCP server.

Public functionality includes:

- deterministic JSON serialization;
- reproducible random-number generators;
- centralized logging;
- reusable argument validation.
"""

from __future__ import annotations

from numerawis.utils.logging import (
    DEFAULT_DATE_FORMAT,
    DEFAULT_LOG_FORMAT,
    LOGGER_NAME,
    configure_logging,
    get_logger,
    set_level,
)
from numerawis.utils.random import (
    DEFAULT_SEED,
    create_rng,
    normalize_seed,
    random_seed_sequence,
    temporary_seed,
)
from numerawis.utils.serialization import (
    SerializationError,
    dumps,
    loads,
    to_jsonable,
)
from numerawis.utils.validation import (
    require,
    require_choice,
    require_collection,
    require_finite_number,
    require_integer,
    require_mapping,
    require_non_empty_string,
    require_non_negative_integer,
    require_non_negative_number,
    require_not_none,
    require_number,
    require_positive_integer,
    require_positive_number,
    require_range,
    require_sequence,
    require_string,
    validate_dimension,
    validate_same_length,
)

__all__ = [
    "DEFAULT_DATE_FORMAT",
    "DEFAULT_LOG_FORMAT",
    "DEFAULT_SEED",
    "LOGGER_NAME",
    "SerializationError",
    "configure_logging",
    "create_rng",
    "dumps",
    "get_logger",
    "loads",
    "normalize_seed",
    "random_seed_sequence",
    "require",
    "require_choice",
    "require_collection",
    "require_finite_number",
    "require_integer",
    "require_mapping",
    "require_non_empty_string",
    "require_non_negative_integer",
    "require_non_negative_number",
    "require_not_none",
    "require_number",
    "require_positive_integer",
    "require_positive_number",
    "require_range",
    "require_sequence",
    "require_string",
    "set_level",
    "temporary_seed",
    "to_jsonable",
    "validate_dimension",
    "validate_same_length",
]
