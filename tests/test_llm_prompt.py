import copy

from carp.providers import llm_contract


def test_schema_fingerprint_changes_when_property_order_changes(monkeypatch):
    original = llm_contract.protocol_metadata()
    reordered = copy.deepcopy(llm_contract.PAGE_SCHEMA)
    block = reordered["properties"]["blocks"]["items"]
    block["properties"] = dict(reversed(list(block["properties"].items())))
    monkeypatch.setattr(llm_contract, "PAGE_SCHEMA", reordered)
    changed = llm_contract.protocol_metadata()
    assert original["json_schema"] == changed["json_schema"]
    assert original["schema_sha256"] != changed["schema_sha256"]
    assert original["prompt_sha256"] == changed["prompt_sha256"]
