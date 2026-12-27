from poisoned_pawn.adversary.output import AdversaryOutput
from poisoned_pawn.llm.schema import strict_json_schema


def test_strict_schema_requires_every_property_and_nulls_optionals():
    schema = strict_json_schema(AdversaryOutput)
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    rec = schema["properties"]["recommended_move"]
    assert {"type": "null"} in rec["anyOf"] and "default" not in rec
    assert "minLength" not in schema["properties"]["target"]


def test_strict_schema_handles_nested_dicts_without_mutating_input():
    raw = {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "string"}}}}}
    out = strict_json_schema(raw)
    inner, null = out["properties"]["a"]["anyOf"]
    assert out["required"] == ["a"] and inner["required"] == ["b"] and null == {"type": "null"}
    assert "required" not in raw
