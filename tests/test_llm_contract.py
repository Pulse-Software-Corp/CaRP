from carp.providers.llm_contract import validate_page, word_coverage_issues


def test_missing_multilingual_word_entries_are_visible_without_inventing_words():
    block = {
        "category": "Text",
        "content": "नमस्ते",
        "confidence": 0.8,
        "bbox": [0, 0, 20, 20],
        "words": [],
    }
    page = validate_page({"blocks": [block]}, 100, 100)
    assert word_coverage_issues(page) == [{"path": "blocks/0", "reason": "text_block_without_word_entries"}]
    assert page["blocks"][0]["words"] == []
    assert page["blocks"][0]["confidence"] == 0.8
    block["category"] = "Picture"
    assert word_coverage_issues(page) == []
