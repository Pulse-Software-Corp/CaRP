from collections import Counter

import pytest

from carp.study.blocks import label_page, normalized
from carp.study.table_rows import multiline_reading

HEADING = "<tr><th></th><th>A</th><th>B</th><th>C</th></tr>"
REFERENCE = "<tr><th>sample</th><td>.75**<br>[.7, .8]</td><td>.3<br/>[.2, .4]</td><td></td></tr>"
FIRST = "<tr><th>sample</th><td>.75**</td><td>.3</td></tr>"
SECOND = "<tr><td></td><td>[.7, .8]</td><td>[.2, .4]</td></tr>"


def table(body):
    return {"category": "Table", "content": f"<table>{HEADING}{body}</table>"}


def test_only_current_policy_reorders_multiline_cells():
    box = dict(bbox=[0.1, 0.1, 0.9, 0.1, 0.9, 0.2, 0.1, 0.2], page=1)
    refs = [dict(table(REFERENCE), **box)]
    preds = [dict(table(FIRST + SECOND), **box)]
    assert label_page(refs, preds, geometry_eligible=True)[0]["correctness"] == 1
    old = label_page(refs, preds, geometry_eligible=True, policy="spatial_blocks_v19")
    assert old[0]["correctness"] < 1


@pytest.mark.parametrize("rowspan", [False, True])
def test_explicit_breaks_set_the_order_and_retain_provider_errors(rowspan):
    ref = table(REFERENCE)
    first, second = FIRST, SECOND
    if rowspan:
        first = first.replace("<th>", '<th rowspan="2">')
        second = second.replace("<td></td>", "")
    expected = normalized(ref, reference=ref)
    assert ".75**" in expected
    assert multiline_reading(ref, table(first + second)) == expected
    changed = table(first + second.replace(".8]", ".9]"))
    actual = multiline_reading(ref, changed)
    assert actual == expected.replace(".8]", ".9]")
    assert Counter(actual.split()) == Counter(normalized(changed, reference=ref).split())


@pytest.mark.parametrize(
    "body",
    [
        FIRST,
        SECOND + FIRST,
        FIRST + SECOND + SECOND,
        FIRST + SECOND.replace("<td></td>", "<td>duplicate</td>"),
        FIRST + SECOND.replace("<td></td>", "").replace("</tr>", "<td></td></tr>"),
        FIRST + SECOND.replace("[.7, .8]", ""),
        FIRST + SECOND.replace("[.2, .4]", "wrong<br/>extra"),
        FIRST.replace("<th>", '<th rowspan="2">') + SECOND,
        FIRST.replace("<td>", '<td rowspan="2">') + SECOND,
        FIRST.replace("<th>", '<th colspan="2">') + SECOND,
        "<caption>Extra heading</caption>" + FIRST + SECOND,
        FIRST + SECOND + "<tr>extra text</tr>",
        FIRST + SECOND + "<table></table>",
    ],
)
def test_ambiguous_or_extra_provider_cells_abstain(body):
    assert multiline_reading(table(REFERENCE), table(body)) is None


@pytest.mark.parametrize("line", ["", "<br>", ".75**<br>", ".75**<br>one<br>two", "single"])
def test_all_populated_data_cells_must_have_two_nonempty_lines(line):
    ref = table(REFERENCE.replace(".75**<br>[.7, .8]", line))
    assert multiline_reading(ref, table(FIRST + SECOND)) is None
