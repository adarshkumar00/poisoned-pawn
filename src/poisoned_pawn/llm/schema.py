"""Response schemas that providers with strict structured output (e.g. OpenAI ``strict: true``) accept."""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

# Keywords strict mode rejects; the caller still validates the reply locally with the full model.
_UNSUPPORTED = frozenset({"default", "minLength", "maxLength"})


def _strictify(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _strictify(v) for k, v in node.items() if k not in _UNSUPPORTED}
    props = out.get("properties")
    if isinstance(props, dict):
        optional = set(props) - set(out.get("required", []))
        for name in optional:
            props[name] = _nullable(props[name])
        out["required"] = list(props)
        out["additionalProperties"] = False
    return out


def _nullable(prop: dict[str, Any]) -> dict[str, Any]:
    variants = prop.get("anyOf")
    if isinstance(variants, list):
        if not any(v.get("type") == "null" for v in variants if isinstance(v, dict)):
            prop = {**prop, "anyOf": [*variants, {"type": "null"}]}
        return prop
    return {"anyOf": [prop, {"type": "null"}]}


def strict_json_schema(model: type[BaseModel] | dict[str, Any]) -> dict[str, Any]:
    """JSON schema with every property required (optional ones nullable) and no extra properties."""
    schema = model.model_json_schema() if isinstance(model, type) else copy.deepcopy(model)
    return _strictify(schema)
