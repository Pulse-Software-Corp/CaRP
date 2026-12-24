from dataclasses import replace

import pytest

from carp.word_alignment import NativeWord, ReferenceRegion, align_words


def header_case():
    refs, words, positions = [], [], {}
    for i, title in enumerate(["Passport", "International", "Application", "Traveler"]):
        box = (0.1, 0.05 * i, 0.3, 0.05 * i + 0.03)
        refs.append(ReferenceRegion(title, 1, title, bbox=box))
        words.append(NativeWord(title, 1, title, box))
    header = [
        "Primary Sponsor",
        "Funding Type",
        "Program Office",
        "Funding Code(s)",
        "Title",
        "Estimated Airfare",
        "Estimated Other",
    ]
    html = (
        "<table><tr>"
        + "".join("<th>" + cell.replace(" ", "<br>") + "</th>" for cell in header)
        + "</tr></table>"
    )
    refs.append(ReferenceRegion("table", 1, html, "table", (0.05, 0.28, 0.95, 0.38)))
    cells = []
    for j, cell in enumerate(header):
        for row, token in enumerate(cell.split()):
            x, y = 0.06 + 0.13 * j, 0.3 + 0.04 * row
            box = (x, y, x + 0.10, y + 0.03)
            i = len(cells)
            positions[(1, "table", i, token)] = box
            cells.append(NativeWord(str(i), 1, token, box))
    words.extend(cells[i] for i in [0, 2, 4, 6, 1, 3, 5, 7, 8, 9, 11, 10, 12])
    return refs, words, positions


def replay(refs, words, positions):
    return align_words(refs, words, geometry_pages=[1], position_resolver=lambda *k: positions.get(k))


def interleaved_columns():
    columns = [
        (
            "left",
            0.06,
            0.15,
            "Test Department of School\nSchool Information Administration\nForm ABC-5\n(June 2011)",
        ),
        ("title", 0.30, 0.38, "Financial Data Information and Quality Report\nTree Growth"),
        ("page", 0.47, 0.05, "Page 3"),
        ("right", 0.84, 0.10, "Form Approved\nABC No. 1900-0143\nExpires: 12/29/2050\nEffort: 1.50 Hours"),
    ]
    refs, positions, rows = [], {}, {}
    for name, x, width, text in columns:
        lines = text.splitlines()
        top = 0.098 if name == "page" else 0.067 if name == "title" else 0.07
        height = 0.015 if name == "title" else 0.008
        category = "title" if name == "title" else "page_header"
        box = (x, top, x + width, top + height * len(lines))
        refs.append(ReferenceRegion(name, 1, text, category, box))
        rows[name] = []
        for line_no, line in enumerate(lines):
            y = top + height * line_no
            step = width / len(line.split())
            for j, token in enumerate(line.split()):
                start = x + j * step
                box = (start, y, start + 0.9 * step, y + 0.9 * height)
                key = len(rows[name])
                rows[name].append(NativeWord(f"{name}-{key}", 1, token, box))
                if token in {"Financial", "(June", "Effort:"}:
                    positions[1, name, key, token] = box
    words = (
        rows["left"][:-2]
        + rows["title"][:-2]
        + rows["right"][:-3]
        + rows["left"][-2:]
        + rows["page"]
        + rows["right"][-3:]
        + rows["title"][-2:]
    )
    for i, label in enumerate(("Planet", "Primary", "Secondary", "Goal", "Mission")):
        box = (0.10, 0.2 + 0.1 * i, 0.29, 0.25 + 0.1 * i)
        refs.append(ReferenceRegion(label, 1, label, bbox=box))
        words.append(NativeWord(label, 1, label, box))
    return refs, words, positions


def test_partial_word_across_columns_requires_every_displaced_word():
    refs, words, pos = interleaved_columns()
    before = replay(refs, words, {})
    old = {w.unit_id: w for w in before.labels}
    assert old["title-0"].reason == "partial_native_token_alignment"
    assert old["title-0"].tokens[0].reference_text == "Financial"
    assert old["left-9"].tokens[0].reference_text == "Effort:"
    after = replay(refs, words, pos)
    assert after.spatial_unit_ids == ("title-0", "left-9", "right-7")
    for label in after.labels:
        if label.unit_id in after.spatial_unit_ids:
            assert label.correctness == 1
            assert label.reference_ids == (label.unit_id.split("-")[0],)
            assert sum(t.unit_id == label.unit_id for t in after.reference_tokens) == 1
        else:
            assert label == old[label.unit_id]
    for missing in pos:
        assert replay(refs, words, {k: v for k, v in pos.items() if k != missing}) == before
    typo = [replace(w, text="effect") if w.unit_id == "right-7" else w for w in words]
    assert replay(refs, typo, pos) == replay(refs, typo, {})


def test_row_order_vs_cell_order_and_identical_repeated_headers():
    refs, words, positions = header_case()
    before = align_words(refs, words, geometry_pages=[1])
    assert before == replay(refs, words, {})
    old = {w.unit_id: w.tokens[0] for w in before.labels}
    assert old["1"].reference_text == "Code(s)"
    assert old["2"].reference_text == "Sponsor"
    assert old["9"].reference_token_index == 11
    result = replay(refs, words, positions)
    assert result.spatial_unit_ids == ("2", "1", "3", "5", "7", "9", "11", "12")
    assert result.accounting["correct_units"] == len(words)
    assert not result.omissions
    assert [label.unit_id for label in result.labels] == [w.unit_id for w in words]
    for label in result.labels[4:]:
        assert label.tokens[0].reference_token_index == int(label.unit_id)
    assert [r.unit_id for r in result.reference_tokens[4:]] == [str(i) for i in range(13)]


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "malformed",
        "tiny",
        "duplicate_box",
        "duplicate_native",
        "excluded",
        "multi",
        "missing_word",
        "split",
    ],
)
def test_any_unresolved_endpoint_blocks_the_whole_chain(issue):
    refs, words, pos = header_case()
    k = (1, "table", 7, "Code(s)")
    box = pos[k]
    if issue == "missing":
        del pos[k]
    if issue == "malformed":
        pos[k] = (float("nan"), 0, 1, 1)
    if issue == "tiny":
        x, y, a, b = box
        pos[k] = (x + 0.045, y, a - 0.045, b)
    if issue == "duplicate_box":
        pos[1, "table", 3, "Type"] = box
    if issue == "duplicate_native":
        words.append(NativeWord("dup", 1, "UNK", box))
    if issue == "excluded":
        refs.append(ReferenceRegion("excluded", 1, "", "Figure", box))
    if issue == "multi":
        words = [replace(w, text="Sponsor foo") if w.unit_id == "1" else w for w in words]
    if issue == "missing_word":
        words = [w for w in words if w.unit_id != "7"]
    if issue == "split":
        x, y, a, b = box
        words.append(NativeWord("dup", 1, "UNK", (x, y, x + 0.01, b)))
    before = align_words(refs, words, geometry_pages=[1])
    after = replay(refs, words, pos)
    assert not {"1", "2", "7"}.intersection(after.spatial_unit_ids)
    for a, b in zip(before.labels, after.labels, strict=True):
        if a.unit_id in ("1", "2", "7", "dup"):
            assert a == b
    assert "12" in after.spatial_unit_ids


def test_closed_group_can_include_a_real_case_error_but_never_credits_it():
    refs, words, pos = header_case()
    words = [replace(w, text="Code(S)") if w.unit_id == "7" else w for w in words]
    result = replay(refs, words, pos)
    code = next(w for w in result.labels if w.unit_id == "7")
    assert "7" in result.spatial_unit_ids
    assert code.correctness == 0
    assert code.tokens[0].reference_text == "Code(s)"
    assert code.tokens[0].operation == "replace"
    assert result.accounting["incorrect_units"] == 1


def test_no_reassignment_without_an_exact_agreement_in_the_component():
    refs, words, pos = header_case()
    words = [replace(w, text="Xyz") if w.unit_id == "12" else w for w in words]
    after = replay(refs, words, pos)
    assert "12" not in after.spatial_unit_ids
    assert after.labels[-1].correctness == 0


def test_alternatives_get_resolved_by_region_offset_and_exact_text():
    refs, words, pos = header_case()
    table = refs[-1]
    refs[-1] = replace(table, text=table.text.replace("Sponsor", "sponsor"), alternatives=(table.text,))
    result = replay(refs, words, pos)
    assert result.selected_readings == ((1, "table", 1),)
    assert "1" in result.spatial_unit_ids
    assert all(w.correctness == 1 for w in result.labels)


def test_no_resolver_calls_on_unauthorized_or_untrusted_pages():
    refs, words, _ = header_case()

    def forbidden(*_):
        pytest.fail("No permission to resolve positions")

    assert not align_words(refs, words, position_resolver=forbidden).spatial_unit_ids
    words = [replace(w, bbox=(0.07, 0.8, 0.2, 0.9)) if not w.unit_id.isnumeric() else w for w in words]
    refs = [replace(r, bbox=(0.4, 0.6, 0.95, 0.75)) if r.region_id == "table" else r for r in refs]
    untrusted = align_words(refs, words, geometry_pages=[1], position_resolver=forbidden)
    assert not untrusted.trusted_pages
    assert not untrusted.spatial_unit_ids


def test_table_and_address_interleaved_in_native_order():
    anchors, labels, _ = header_case()
    refs, words, pos = anchors[:4], labels[:4], {}
    cells = []
    rows = [("employers", "The table lists British Gas as example"), ("address", "Send this to HM Revenue")]
    for row, (name, text) in enumerate(rows):
        y = 0.4 + 0.2 * row
        refs.append(ReferenceRegion(name, 1, text, bbox=(0.1, y, 0.95, y + 0.05)))
        for i, token in enumerate(text.split()):
            x = 0.1 + 0.105 * i
            box = (x, y, x + 0.10, y + 0.05)
            pos[(1, name, i, token)] = box
            cells.append(NativeWord(token, 1, token, box))
    words.extend(cells[i] for i in [0, 1, 2, 10, 4, 5, 6, 7, 8, 9, 11, 3])
    before = replay(refs, words, {})
    assert before.labels[7].tokens[0].reference_text == "British"
    assert before.labels[-1].matched_tokens == 0
    assert [r.text for r in before.omissions] == ["HM"]
    after = replay(refs, words, pos)
    assert after.spatial_unit_ids == ("HM", "British")
    assert not after.omissions
    assert after.labels[7].reference_ids == ("address",)
    assert after.labels[-1].reference_ids == ("employers",)
    assert all(w.correctness == 1 for w in after.labels)
