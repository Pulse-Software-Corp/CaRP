import pytest

from carp.study.blocks import label_page


def block(text, box, words=None, **extra):
    x, y, r, d = box
    if words:
        extra["support"] = dict(source="word_boxes", boxes=words)
    return dict(page=1, category="Text", content=text, bbox=[x, y, r, y, r, d, x, d], **extra)


def sample():
    refs = [
        block("Other line", [0.10, 0.20, 0.90, 0.43]),
        block("Sincerely yours", [0.10, 0.40, 0.60, 0.50]),
        block(
            "River West", [0.38, 0.46, 0.83, 0.55], source_category="signature", alternatives=["River East"]
        ),
    ]
    preds = [
        block("Other line", [0.10, 0.20, 0.90, 0.41], [[0.10, 0.20, 0.50, 0.40], [0.50, 0.20, 0.90, 0.40]]),
        block(
            "Sincerely yours\nRiver East",
            [0.10, 0.40, 0.83, 0.55],
            [
                [0.10, 0.40, 0.34, 0.50],
                [0.34, 0.40, 0.60, 0.50],
                [0.38, 0.46, 0.60, 0.55],
                [0.60, 0.46, 0.83, 0.55],
            ],
        ),
    ]
    return refs, preds


def test_merged_lines_use_separate_words_and_preserve_the_neighbor():
    refs, preds = sample()
    old = label_page(refs, preds, geometry_eligible=True, policy="word_splits_v13")
    assert old[1]["correctness"] is None
    first, group = label_page(refs, preds, geometry_eligible=True)
    assert first == old[0] and first["reference_index"] == 0
    assert group["reference_indices"] == [1, 2]
    assert group["words_per_reference"] == [2, 2]
    assert group["overlap_rule"] == "stacked_merge"
    assert group["correctness"] == 1 and group["reference_readings"] == [0, 1]
    preds[1]["content"] = "Different transcription"
    assert label_page(refs, preds, geometry_eligible=True)[1]["correctness"] < 0.95


@pytest.mark.parametrize(
    "issue",
    ["unverified", "missing", "rival", "mixed", "tie", "uncertain", "duplicate", "table", "other_page"],
)
def test_ambiguous_fragments_do_not_complete_a_group(issue):
    refs, preds = sample()
    words = preds[1]["support"]["boxes"]
    if issue == "missing":
        del preds[1]["support"]
    if issue == "rival":
        preds.append(block("Interference", [0.10, 0.40, 0.30, 0.45]))
    if issue == "mixed":
        words[1], words[2] = words[2], words[1]
    if issue == "tie":
        words[1] = [0.38, 0.46, 0.59, 0.5]
    if issue == "uncertain":
        refs[2]["uncertain"] = True
    if issue == "duplicate":
        words.append(words[-1])
    if issue == "table":
        refs[2]["category"] = "Table"
    if issue == "other_page":
        preds[1]["page"] = 2
    assert label_page(refs, preds, geometry_eligible=issue != "unverified")[1]["correctness"] is None
