import pytest

from carp.placeholders import visible_arguments
from carp.study.blocks import BLOCK_POLICY, FORM_CONTROLS_POLICY, label_page
from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


def block(raw, y=0.1, h=0.1):
    return dict(page=1, content=raw, category="Text", bbox=[0.1, y, 0.9, y, 0.9, y + h, 0.1, y + h])


def scores(ref, predictions, policy=BLOCK_POLICY):
    return [r["correctness"] for r in label_page([ref], predictions, geometry_eligible=True, policy=policy)]


@pytest.mark.parametrize("text", ["out$<id>", "call(<opciones>)", "class = <lógico>", 'src="<file name>"'])
def test_literal_code_arguments_agree_in_blocks_but_keep_the_raw_input(text):
    raw = text.replace("<", "&lt;")
    ref, word = block(raw), block(text)
    assert scores(ref, [word]) == [1]
    assert scores(ref, [word], FORM_CONTROLS_POLICY)[0] < 1
    assert ref["content"] == raw and word["content"] == text
    assert scores(ref, [block(text.replace("<", "").replace(">", ""))])[0] < 1


@pytest.mark.parametrize(
    "text",
    [
        "A &lt; B",
        "&lt;b>text&lt;/b>",
        "&lt;code>",
        "(&lt;id&gt;)",
        "x=&amp;lt;arg>",
        'HTML("&lt;p>sample&lt;/p>")',
        '(&lt;div class="x">)',
    ],
)
def test_no_general_html_decoding(text):
    assert visible_arguments(text) == text


def test_word_comparison_uses_angle_brackets_without_swallowing_the_name():
    ref = ReferenceRegion("row", 1, "Enter input$&lt;id> now")
    words = [NativeWord(str(i), 1, text) for i, text in enumerate(("Enter", "input$<id>", "now"))]
    after = align_words([ref], words)
    assert after.labels[1].correctness == 1
    assert [t.text for t in after.labels[1].tokens] == ["input$", "<", "id", ">"]
    assert not after.omissions
    assert ref.text == "Enter input$&lt;id> now"
    words[1] = NativeWord("1", 1, "input$<other>")
    assert align_words([ref], words).labels[1].correctness == 0


def test_literal_hash_in_split_prose_requires_a_real_mark_at_the_correct_boundary():
    ref = block("count\n# of stations", h=0.2)
    parts = [block("count"), block("# of stations", 0.2)]
    assert scores(ref, parts) == [1, 1]
    assert all(score < 1 for score in scores(ref, parts, FORM_CONTROLS_POLICY))
    assert all(score < 1 for score in scores(ref, [parts[0], block("of stations", 0.2)]))
    assert all(score < 1 for score in scores(ref, [parts[0], block("# of regions", 0.2)]))
    assert scores(ref, [parts[0], block("# # of stations", 0.2)]) == [1, 1]
    typo = scores(ref, [parts[0], block("# of station", 0.2)])
    assert typo == scores(ref, [block("count\n# of station", h=0.2)]) * 2


def test_escaped_opening_bracket_on_a_web_address_still_exposes_the_visible_url():
    url = "https://example.org/intro"
    escaped = block("&lt;" + url + ">")
    assert scores(escaped, [block("<" + url + ">")]) == [1]
    assert scores(escaped, [block(url)]) == [1]
    assert scores(escaped, [block(url + "s")])[0] < 1
