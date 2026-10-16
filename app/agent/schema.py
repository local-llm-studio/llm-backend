"""Strict checks of tool arguments against each tool's JSON schema (T-1).

Only the small part of JSON Schema the tools use: an object of string, integer, boolean and
string-array fields. Unknown fields are rejected and nothing is converted; a wrong type goes
back to the model as an error.
"""

import hashlib
import json
from typing import Any

from ..errors import AppError

MAX_STRING = 100_000  # write_file content; other fields set their own maxLength


def _bad(field: str, reason: str) -> AppError:
    return AppError("INVALID_TOOL_ARGS", field=field, reason=reason)


def _check(name: str, value: Any, spec: dict) -> Any:
    kind = spec["type"]
    if kind == "string":
        if not isinstance(value, str):
            raise _bad(name, "type")
        if len(value) > spec.get("maxLength", MAX_STRING) or len(value) < spec.get("minLength", 0):
            raise _bad(name, "length")
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise _bad(name, "type")
        if not spec.get("minimum", value) <= value <= spec.get("maximum", value):
            raise _bad(name, "range")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise _bad(name, "type")
    elif kind == "array":
        if not isinstance(value, list) or len(value) > spec.get("maxItems", 100):
            raise _bad(name, "type")
        return [_check(name, v, spec["items"]) for v in value]
    elif kind == "object":
        # nested objects (Phase 10 update_plan items): the same strict rules as the top level
        if not isinstance(value, dict):
            raise _bad(name, "type")
        return validate(value, spec)
    else:
        raise _bad(name, "schema")
    if "enum" in spec and value not in spec["enum"]:
        raise _bad(name, "enum")
    return value


def validate(args: Any, schema: dict) -> dict:
    if not isinstance(args, dict):
        raise _bad("", "not_object")
    props: dict = schema.get("properties", {})
    for key in args:
        if key not in props:
            raise _bad(str(key)[:60], "unknown")
    for key in schema.get("required", []):
        if key not in args:
            raise _bad(key, "missing")
    out = {k: _check(k, v, props[k]) for k, v in args.items()}
    for key, spec in props.items():
        if key not in out and "default" in spec:
            out[key] = spec["default"]
    return out


def args_hash(tool: str, args: dict) -> str:
    """SHA-256 of the tool name and the canonical arguments; an approval is bound to it (T-9)."""
    text = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
