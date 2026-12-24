from carp.study import blocks


def item(text, left, top, right, bottom, category="Text"):
    box = [left, top, right, top, right, bottom, left, bottom]
    return dict(content=text, page=1, category=category, bbox=box)


def score(refs, preds, policy):
    return blocks.label_page(refs, preds, geometry_eligible=True, policy=policy)


def test_v15_list_rows_survive_spacing_and_local_recovery_releases():
    assert blocks.TABLE_ROWS_POLICY == blocks.TABLE_ROW_POLICY == "table_rows_v15"
    refs = [item("Wrapping prose", 0.1, 0.1, 0.9, 0.3)]
    preds = []
    for text, top, right in [("One", 0.15, 0.5), ("Two", 0.166, 0.35), ("Three", 0.182, 0.6)]:
        refs.append(item(text, 0.1, top, right, top + 0.02))
        preds.append(item(text, 0.1, top, right, top + 0.022, "List-item"))
    old = score(refs, preds, "word_groups_v14")
    assert all(row.get("overlap_rule") != "list_row" for row in old)
    rows = score(refs, preds, "table_rows_v15")
    assert all(row["overlap_rule"] == "list_row" for row in rows)
    assert rows == score(refs, preds, "block_spacing_v16") == score(refs, preds, "local_blocks_v17")


def test_v16_adds_spacing_on_established_pairs():
    ref = item("dΩ = cos[b] dl db", 0.1, 0.1, 0.9, 0.2)
    pred = dict(ref, content=r"$d\Omega=\cos[b]\,dl\,db$")
    [old] = score([ref], [pred], "table_rows_v15")
    assert old["correctness"] < 1 and "spacing_rule" not in old
    [row] = score([ref], [pred], "block_spacing_v16")
    assert row["correctness"] == 1 and row["spacing_rule"] == "math_spacing"
    assert [row] == blocks.label_page([ref], [pred], geometry_eligible=True)


def check_local_rule(refs, preds, rule):
    old = score(refs, preds, "table_rows_v15")
    assert old[0]["correctness"] is None
    assert old == score(refs, preds, "block_spacing_v16")
    rows = blocks.label_page(refs, preds, geometry_eligible=True)
    assert rows == score(refs, preds, "local_blocks_v17")
    assert rows[0]["correctness"] == 1 and rows[0]["overlap_rule"] == rule


def test_v17_adds_local_interleaving():
    east = item("East", 0.6, 0.2, 0.9, 0.3)
    refs = [item("North South", 0.1, 0.2, 0.4, 0.41), east]
    preds = [item("North", 0.1, 0.2, 0.4, 0.3), east, item("South", 0.1, 0.31, 0.4, 0.41)]
    preds.append(dict(content="Elsewhere", category="Text", page=1))
    check_local_rule(refs, preds, "interleaved_regions")


def test_v17_adds_native_geometry():
    refs = [item("Two lines", 0.1, 0.1, 0.5, 0.3), item("Another", 0.55, 0.1, 0.95, 0.3)]
    pred = item("Two lines", 0.1, 0.1, 0.74, 0.3)
    pred["grounded_lines"] = [[0.1, 0.1, 0.5, 0.19], [0.1, 0.21, 0.49, 0.3]]
    check_local_rule(refs, [pred], "native_lines")


def test_v17_adds_widely_spaced_rows():
    refs = [item("Open daily from 10 am until noon.", 0.1, 0.3, 0.9, 0.4)]
    preds = [
        item("Open daily", 0.1, 0.3, 0.25, 0.332),
        item("from", 0.83, 0.308, 0.9, 0.342),
        item("10 am until noon.", 0.25, 0.36, 0.75, 0.4),
    ]
    check_local_rule(refs, preds, "spaced_rows")
