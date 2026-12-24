import pytest

from carp.placeholders import native_arguments, visible_arguments
from carp.word_alignment import NativeWord, ReferenceRegion
from carp.word_joins import align_words


@pytest.mark.parametrize(
    "text",
    [
        "enter input$<id> now",
        "class = <función R>, answer",
        'call("<file name>")',
        "see <https://example.org/intro> here",
    ],
)
@pytest.mark.parametrize("escaped_reference", [True, False])
def test_escaped_native_words_keep_their_ids_and_scores(text, escaped_reference):
    escaped = text.replace("<", "&lt;")
    ref = ReferenceRegion("r", 1, escaped if escaped_reference else text)
    words = [NativeWord(str(i), 1, part) for i, part in enumerate(escaped.split())]
    result = align_words([ref], words)
    assert [label.unit_id for label in result.labels] == [word.unit_id for word in words]
    assert all(label.correctness == 1 for label in result.labels)
    assert not result.omissions
    assert " ".join(word.text for word in words) == escaped
    assert [t.text for t in result.reference_tokens].count("<") == 1


@pytest.mark.parametrize(
    "text",
    [
        "HTML(&lt;b>bold&lt;/b>)",
        "x=&lt;code>value&lt;/code>",
        "x=&lt;CODE>",
        "(&lt;tag> some text &lt;/tag>)",
        "call(&lt;id>trailing)",
        'call("&lt;name> more")',
        "value = &amp;lt;id>",
        "value = &lt;id&gt;",
    ],
)
def test_escaped_markup_and_partial_arguments_stay_literal(text):
    assert visible_arguments(text) == text


def test_no_argument_context_across_pages_or_parents():
    words = [
        NativeWord("1", 1, "key ="),
        NativeWord("2", 2, "&lt;name>"),
        NativeWord("3", 2, 'file="&lt;file', source_region_id="a"),
        NativeWord("4", 2, 'name>"', source_region_id="b"),
    ]
    assert native_arguments(words) == words


def test_escaped_native_placeholder_does_not_cover_a_different_name():
    result = align_words(
        [ReferenceRegion("r", 1, "input$&lt;name>")],
        [NativeWord("1", 1, "input$&lt;wrong>")],
    )
    assert result.labels[0].correctness == 0
    assert result.labels[0].incorrect_tokens == 1
