"""Tool registry for the Numerawis MCP server.

The registry provides the server layer with a stable abstraction for
discovering and invoking public Numerawis tools.

Tools are registered as callable objects with metadata. The registry does
not know about individual mathematical engines and does not implement
transport-specific MCP behavior. This separation allows the same registry
to be used by the MCP server, tests, local callers, and future interfaces.

A registered tool may optionally expose a ``schema()`` method. When present,
that schema is used for MCP-facing metadata. Otherwise, the registry derives
a conservative schema from the callable signature.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from numerawis.models.errors import ModelValidationError
from numerawis.server.errors import ToolRegistrationError


class ToolRegistryError(Exception):
    """Base exception for tool-registry failures."""


class ToolAlreadyRegisteredError(ToolRegistryError):
    """Raised when a tool name is registered more than once."""


class ToolNotFoundError(ToolRegistryError):
    """Raised when a requested tool does not exist."""


@dataclass(frozen=True)
class ToolDefinition:
    """Immutable metadata describing a registered tool.

    Parameters
    ----------
    name:
        Unique public tool name.
    callable:
        Callable implementation.
    description:
        Human-readable tool description.
    schema:
        Input schema exposed to MCP clients.
    metadata:
        Additional registry metadata.
    """

    name: str
    callable: Callable[..., Any]
    description: str
    schema: dict[str, Any]
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def invoke(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Invoke the underlying tool callable."""
        return self.callable(
            *args,
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the definition to a serializable representation."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": dict(
                self.schema
            ),
            "metadata": dict(
                self.metadata
            ),
        }


class ToolRegistry:
    """Registry of public Numerawis mathematical tools.

    The registry owns tool discovery and invocation but intentionally does not
    own the lifecycle of the underlying mathematical engines.

    Examples
    --------
    A simple callable can be registered directly::

        registry = ToolRegistry()
        registry.register(
            "add",
            lambda a, b: a + b,
            description="Add two numbers.",
        )

        result = registry.invoke(
            "add",
            a=2,
            b=3,
        )

    A richer tool object can expose ``name``, ``description``, and
    ``schema()`` attributes::

        tool = VerificationTool()
        registry.register_object(tool)
    """

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, ToolDefinition] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        tool: Callable[..., Any],
        *,
        description: str | None = None,
        schema: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        replace: bool = False,
    ) -> ToolDefinition:
        """Register a callable tool.

        Parameters
        ----------
        name:
            Unique public name.
        tool:
            Callable implementation.
        description:
            Optional human-readable description.
        schema:
            Optional explicit input schema.
        metadata:
            Optional additional metadata.
        replace:
            Replace an existing definition with the same name.

        Returns
        -------
        ToolDefinition
            The registered definition.

        Raises
        ------
        ModelValidationError
            If the registration arguments are invalid.
        ToolAlreadyRegisteredError
            If the name already exists and ``replace`` is false.
        """
        normalized_name = self._normalize_name(
            name
        )

        if not callable(
            tool
        ):
            raise ModelValidationError(
                f"Tool '{normalized_name}' must be callable."
            )

        if (
            normalized_name in self._tools
            and not replace
        ):
            raise ToolAlreadyRegisteredError(
                f"Tool '{normalized_name}' is already registered."
            )

        resolved_description = (
            description
            if description is not None
            else getattr(
                tool,
                "description",
                "",
            )
        )

        if not isinstance(
            resolved_description,
            str,
        ):
            raise ModelValidationError(
                f"Description for '{normalized_name}' "
                "must be a string."
            )

        resolved_schema = (
            dict(
                schema
            )
            if schema is not None
            else self._resolve_schema(
                tool
            )
        )

        definition = ToolDefinition(
            name=normalized_name,
            callable=tool,
            description=resolved_description,
            schema=resolved_schema,
            metadata=dict(
                metadata
                if metadata is not None
                else {}
            ),
        )

        self._tools[
            normalized_name
        ] = definition

        return definition

    def register_object(
        self,
        tool: Any,
        *,
        name: str | None = None,
        replace: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> ToolDefinition:
        """Register a tool object exposing its own metadata.

        Parameters
        ----------
        tool:
            Callable object or object with a callable ``execute``/``verify``
            method.
        name:
            Optional explicit public name.
        replace:
            Replace an existing registration.
        metadata:
            Additional registry metadata.

        Returns
        -------
        ToolDefinition
            The registered definition.
        """
        if callable(
            tool
        ):
            callable_tool = tool
        else:
            callable_tool = self._resolve_object_callable(
                tool
            )

        resolved_name = (
            name
            if name is not None
            else getattr(
                tool,
                "name",
                None,
            )
        )

        if not isinstance(
            resolved_name,
            str,
        ) or not resolved_name.strip():
            raise ModelValidationError(
                "A tool object must provide a non-empty "
                "'name' attribute or an explicit name."
            )

        return self.register(
            resolved_name,
            callable_tool,
            description=getattr(
                tool,
                "description",
                None,
            ),
            schema=(
                tool.schema()
                if callable(
                    getattr(
                        tool,
                        "schema",
                        None,
                    )
                )
                else None
            ),
            metadata=metadata,
            replace=replace,
        )

    def unregister(
        self,
        name: str,
    ) -> ToolDefinition:
        """Remove and return a registered tool.

        Parameters
        ----------
        name:
            Public tool name.

        Returns
        -------
        ToolDefinition
            Removed definition.

        Raises
        ------
        ToolNotFoundError
            If the tool is not registered.
        """
        normalized_name = self._normalize_name(
            name
        )

        try:
            return self._tools.pop(
                normalized_name
            )
        except KeyError as exc:
            raise ToolNotFoundError(
                f"Tool '{normalized_name}' is not registered."
            ) from exc

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def get(
        self,
        name: str,
    ) -> ToolDefinition:
        """Return a registered tool definition.

        Parameters
        ----------
        name:
            Public tool name.

        Raises
        ------
        ToolNotFoundError
            If the tool does not exist.
        """
        normalized_name = self._normalize_name(
            name
        )

        try:
            return self._tools[
                normalized_name
            ]
        except KeyError as exc:
            raise ToolNotFoundError(
                f"Tool '{normalized_name}' is not registered."
            ) from exc

    def get_callable(
        self,
        name: str,
    ) -> Callable[..., Any]:
        """Return the callable implementation for a tool."""
        return self.get(
            name
        ).callable

    def contains(
        self,
        name: str,
    ) -> bool:
        """Return whether a tool is registered."""
        normalized_name = self._normalize_name(
            name
        )

        return normalized_name in self._tools

    def list_names(self) -> list[str]:
        """Return registered tool names in registration order."""
        return list(
            self._tools
        )

    def list_tools(self) -> list[ToolDefinition]:
        """Return registered tool definitions in registration order."""
        return list(
            self._tools.values()
        )

    def list_schemas(self) -> list[dict[str, Any]]:
        """Return MCP-facing schemas for all registered tools."""
        return [
            definition.to_dict()
            for definition in self._tools.values()
        ]

    def __contains__(
        self,
        name: str,
    ) -> bool:
        """Support ``name in registry`` syntax."""
        return self.contains(
            name
        )

    def __len__(
        self,
    ) -> int:
        """Return the number of registered tools."""
        return len(
            self._tools
        )

    # ------------------------------------------------------------------
    # Invocation
    # ------------------------------------------------------------------

    def invoke(
        self,
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Invoke a registered tool by name.

        Parameters
        ----------
        name:
            Public tool name.
        *args:
            Positional arguments forwarded to the tool.
        **kwargs:
            Keyword arguments forwarded to the tool.

        Returns
        -------
        Any
            Tool result.
        """
        definition = self.get(
            name
        )

        try:
            return definition.invoke(
                *args,
                **kwargs,
            )
        except TypeError as exc:
            raise ModelValidationError(
                f"Invalid arguments for tool '{definition.name}': "
                f"{exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Validation and diagnostics
    # ------------------------------------------------------------------

    def validate(
        self,
    ) -> list[str]:
        """Validate all registered definitions.

        Returns
        -------
        list[str]
            Validation errors. An empty list indicates a valid registry.
        """
        errors: list[str] = []

        for name, definition in self._tools.items():
            if not name:
                errors.append(
                    "A registered tool has an empty name."
                )

            if not callable(
                definition.callable
            ):
                errors.append(
                    f"Tool '{name}' is not callable."
                )

            if not isinstance(
                definition.description,
                str,
            ):
                errors.append(
                    f"Tool '{name}' has an invalid description."
                )

            if not isinstance(
                definition.schema,
                dict,
            ):
                errors.append(
                    f"Tool '{name}' has an invalid schema."
                )

        return errors

    def clear(self) -> None:
        """Remove all registered tools."""
        self._tools.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        """Validate and normalize a public tool name."""
        if not isinstance(
            name,
            str,
        ):
            raise ModelValidationError(
                "Tool name must be a string."
            )

        normalized = name.strip()

        if not normalized:
            raise ModelValidationError(
                "Tool name must not be empty."
            )

        if any(
            character.isspace()
            for character in normalized
        ):
            raise ModelValidationError(
                "Tool names must not contain whitespace."
            )

        return normalized

    @staticmethod
    def _resolve_object_callable(
        tool: Any,
    ) -> Callable[..., Any]:
        """Resolve the public callable of a tool object."""
        for attribute in (
            "execute",
            "verify",
            "run",
        ):
            candidate = getattr(
                tool,
                attribute,
                None,
            )

            if callable(
                candidate
            ):
                return candidate

        raise ModelValidationError(
            "Tool object must be callable or expose a callable "
            "'execute', 'verify', or 'run' method."
        )

    @staticmethod
    def _resolve_schema(
        tool: Callable[..., Any],
    ) -> dict[str, Any]:
        """Resolve a tool input schema."""
        explicit_schema = getattr(
            tool,
            "schema",
            None,
        )

        if callable(
            explicit_schema
        ):
            resolved = explicit_schema()

            if not isinstance(
                resolved,
                Mapping,
            ):
                raise ModelValidationError(
                    "Tool schema() must return a mapping."
                )

            return dict(
                resolved
            )

        return _schema_from_signature(
            tool
        )


def _schema_from_signature(
    tool: Callable[..., Any],
) -> dict[str, Any]:
    """Build a conservative JSON-style schema from a callable signature."""
    try:
        signature = inspect.signature(
            tool
        )
    except (
        TypeError,
        ValueError,
    ):
        return {
            "type": "object",
            "properties": {},
        }

    properties: dict[str, Any] = {}
    required: list[str] = []

    for parameter in signature.parameters.values():
        if parameter.name in {
            "self",
            "cls",
        }:
            continue

        if parameter.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            continue

        annotation = parameter.annotation

        properties[
            parameter.name
        ] = {
            "type": _annotation_to_json_type(
                annotation
            )
        }

        if (
            parameter.default
            is inspect.Parameter.empty
        ):
            required.append(
                parameter.name
            )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }

    if required:
        schema[
            "required"
        ] = required

    return schema


def _annotation_to_json_type(
    annotation: Any,
) -> str:
    """Map common Python annotations to JSON schema types."""
    if annotation is inspect.Parameter.empty:
        return "object"

    if annotation in {
        str,
    }:
        return "string"

    if annotation in {
        int,
    }:
        return "integer"

    if annotation in {
        float,
    }:
        return "number"

    if annotation in {
        bool,
    }:
        return "boolean"

    if annotation in {
        list,
        tuple,
        set,
    }:
        return "array"

    if annotation in {
        dict,
        Mapping,
    }:
        return "object"

    origin = getattr(
        annotation,
        "__origin__",
        None,
    )

    if origin in {
        list,
        tuple,
        set,
    }:
        return "array"

    if origin in {
        dict,
        Mapping,
    }:
        return "object"

    return "object"


__all__ = [
    "ToolAlreadyRegisteredError",
    "ToolDefinition",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolRegistryError",
]
