import pytest

from carp.scoring.pulse.text.clean import text
from carp.study.annotations import annotation_elements
from carp.study.blocks import ICON_POLICY, LEGACY_POLICY, label_page, normalized
from carp.word_alignment import ReferenceRegion, _reference_parts


def heading(content, category="Title", **fields):
    return dict(category=category, content=content, bbox=[0, 0, 1, 0, 1, 1, 0, 1], **fields)


@pytest.mark.parametrize("category", ["Title", "Section-header", "section_header", "Heading"])
def test_repeated_heading_prefixes_are_formatting_on_either_side(category):
    raw = "## **Spring**\n## Report #42"
    marked = heading(raw, category)
    plain = heading("Spring Report #42")
    assert normalized(marked) == "Spring Report #42"
    for ref, pred in ((plain, marked), (marked, plain)):
        (result,) = label_page([ref], [pred], geometry_eligible=True)
        assert result["correctness"] == 1
        assert result["prediction_characters"] == result["reference_characters"] == len("Spring Report #42")
    assert marked["content"] == raw
    (error,) = label_page([plain], [heading("## spring\n## Report #42")], geometry_eligible=True)
    assert error["correctness"] < 1


def test_explicit_heading_source_preserves_visible_hashes_and_handles_line_endings():
    marked = heading("# # First\r\n\r\n  #\tC# and #Tags", "Text", source_category="section_header")
    assert normalized(marked) == "# First C# and #Tags"
    assert normalized(heading("A plain line\n## Subtitle\n# 12")) == "A plain line Subtitle # 12"
    assert normalized(heading("# First\n#\n# 15")) == "First # # 15"
    before = label_page(
        [heading("Plain Subtitle")],
        [heading("Plain\n## Subtitle")],
        geometry_eligible=True,
        policy=ICON_POLICY,
    )
    assert before[0]["correctness"] < 1


@pytest.mark.parametrize("start", ["", "# \n", "###### \n", "#\n"])
def test_mixed_heading_levels_with_plain_trailing_text(start):
    marked = heading(start + "## Spring\n### Report #42\nPage 3\n# literal", "Section-header")
    assert normalized(marked) == "Spring Report #42 Page 3 # literal"


@pytest.mark.parametrize(
    "content",
    [
        "# Only",
        "First\n# Second",
        "# First\nSecond\n# Third",
        "# First\n#Second",
        "# First\n# ",
        "# First\n    # Second",
        "####### First\n####### Second",
        r"\# First" + "\n# Second",
        "# First <code>\n# literal</code>",
        "# First `\n# literal`",
    ],
)
def test_incomplete_or_literal_headings_keep_the_existing_projection(content):
    assert normalized(heading(content)) == text(content, "Title")


@pytest.mark.parametrize(
    ("category", "source"),
    [("Text", "paragraph"), ("Code", "code"), ("Title", "code"), ("Page-header", "page_header")],
)
def test_other_categories_do_not_license_heading_cleanup(category, source):
    assert normalized(heading("# First\n# Second", category, source_category=source)) == "First # Second"


def test_alternate_heading_keeps_the_selected_replay_policy():
    marked = "Plain\n## Subtitle"
    region = dict(category="title", text="Other", alternatives=[marked], bbox=[0, 0, 1000, 1000])
    refs = annotation_elements({"regions": [region]}, 1)
    pred = heading("Plain Subtitle")
    (current,) = label_page(refs, [pred], geometry_eligible=True)
    (prior,) = label_page(refs, [pred], geometry_eligible=True, policy=ICON_POLICY)
    assert current["reading"] == prior["reading"] == 1
    assert current["correctness"] == 1
    assert prior["correctness"] < 0.95


def test_word_grader_parse_grader_and_legacy_block_policy_keep_their_existing_projection():
    raw = "# First\n# Second"
    assert text(raw, "Title") == "First # Second"
    (part,) = _reference_parts(ReferenceRegion("r", 1, raw, category="Title"), {1})
    assert [token.text for token in part.tokens] == ["First", "#", "Second"]
    (legacy,) = label_page(
        [heading("First Second")], [heading(raw)], geometry_eligible=True, policy=LEGACY_POLICY
    )
    assert legacy["correctness"] < 1
