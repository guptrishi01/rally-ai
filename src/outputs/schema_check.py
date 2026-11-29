"""A small JSON Schema checker for the subset the raw export's schema uses.

The project does not depend on `jsonschema`, and the export schema only needs
`type`, `required`, `properties`, `additionalProperties: false`, `enum`,
`const`, `items`, `allOf` and local `$ref`s. This checks exactly those and
refuses (rather than silently passes) any other keyword, so a schema edit that
outgrows it fails loudly instead of being half-validated.
"""

from __future__ import annotations

from collections.abc import Mapping

_SUPPORTED = {
    "$schema",
    "$id",
    "$defs",
    "$ref",
    "title",
    "description",
    "type",
    "required",
    "properties",
    "additionalProperties",
    "enum",
    "const",
    "items",
    "allOf",
}

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(instance: object, schema: Mapping, root: Mapping | None = None) -> list[str]:
    """Checks a value against a schema.

    Args:
        instance: The value.
        schema: The (sub)schema.
        root: The whole schema, for `$ref`s; `schema` itself when omitted.

    Returns:
        One message per problem, each naming where it is; empty when valid.

    Raises:
        ValueError: If the schema uses a keyword this checker does not know.
    """
    return _check(instance, schema, root if root is not None else schema, "$")


def _resolve(root: Mapping, ref: str) -> Mapping:
    """Follows a local "#/a/b" reference."""
    if not ref.startswith("#/"):
        raise ValueError(f"Only local $refs are supported, got {ref!r}.")
    node: object = root
    for part in ref[2:].split("/"):
        node = node[part]  # type: ignore[index]
    return node  # type: ignore[return-value]


def _check(instance: object, schema: Mapping, root: Mapping, where: str) -> list[str]:
    """Recursive worker for `validate`."""
    unknown = set(schema) - _SUPPORTED
    if unknown:
        raise ValueError(f"Unsupported schema keywords at {where}: {sorted(unknown)}")
    problems: list[str] = []
    if "$ref" in schema:
        problems += _check(instance, _resolve(root, schema["$ref"]), root, where)
    for part in schema.get("allOf", ()):
        problems += _check(instance, part, root, where)
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[kind](instance) for kind in kinds):
            problems.append(f"{where}: expected {kinds}, got {type(instance).__name__}")
            return problems
    if "const" in schema and instance != schema["const"]:
        problems.append(f"{where}: expected {schema['const']!r}, got {instance!r}")
    if "enum" in schema and instance not in schema["enum"]:
        problems.append(f"{where}: {instance!r} is not one of {schema['enum']}")
    if isinstance(instance, dict):
        for name in schema.get("required", ()):
            if name not in instance:
                problems.append(f"{where}: missing {name!r}")
        properties = schema.get("properties", {})
        for name, value in instance.items():
            if name in properties:
                problems += _check(value, properties[name], root, f"{where}.{name}")
            elif schema.get("additionalProperties") is False:
                problems.append(f"{where}: unexpected {name!r}")
    if isinstance(instance, list) and "items" in schema:
        for index, item in enumerate(instance):
            problems += _check(item, schema["items"], root, f"{where}[{index}]")
    return problems
