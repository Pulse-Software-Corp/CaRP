# Block correspondence

Each emitted block contributes its own confidence once. This diagnostic uses `reciprocal_v1` as its strict baseline. The [benchmark command](../README.md#reproduce-the-benchmark) uses the full study matcher. An optional second run also scores a single output block that covers several consecutive prose regions.

```bash
uv run carp align-blocks --input data/blocks.jsonl --output-dir runs/strict
uv run carp align-blocks --input data/blocks.jsonl --output-dir runs/with-merges \
  --policy strict-plus-prose-merges
uv run carp evaluate-confidence --input runs/strict/labels.jsonl --output runs/strict.json
```

Supply one object per document, provider and signal on each JSONL line. Use rectangles normalized to the same page frame, listing the pages whose frame has been checked in `geometry_pages`. Preserve the provider's output IDs, blocks with missing confidence, and empty predicted text. Use `expected_correctness` only if the signal predicts the expected graded outcome (see the [metric input contract](confidence-metrics.md)). Ranking is the default.

```json
{
  "provider": "example-parser", "document_id": "a", "signal": "block-quality", "cohort": "test",
  "coordinate_system": "normalized_xyxy", "annotated_pages": [1], "geometry_pages": [1],
  "references": [
    {"region_id":"p1","page":1,"category":"Text","text":"First paragraph.","bbox":[0.1,0.1,0.9,0.2]},
    {"region_id":"p2","page":1,"category":"Text","text":"Second paragraph.","bbox":[0.1,0.21,0.9,0.3]}
  ],
  "blocks": [
    {"unit_id":"b1","page":1,"category":"Text","text":"First paragraph. Second paragraph.","bbox":[0.1,0.1,0.9,0.3],"confidence":0.93}
  ]
}
```

In this example the strict run leaves the block unscored. The prose-merge run assigns it a single similarity of 1. Both policies define character similarity as one minus the unit-cost Levenshtein distance divided by the longer normalized string length. An accepted empty prediction against nonempty text scores zero.

- **Strict.** Pair a prediction with a single eligible ground-truth region on a verified page. Require intersection over union (IoU) of at least 0.50. Reject competing boxes on either side that overlap more than 20% of the smaller rectangle.
- **With prose merges.** Keep every strict match. Attempt merges only on pages where every reference and prediction has a box. Accept one prose prediction covering 2–5 uncontested, vertically ordered prose regions with nonempty reference text. Match prose category names case-insensitively. Require at least 80% coverage of each region, IoU of at least 0.60 with the envelope, and horizontal overlap of at least 70% of the narrower width for consecutive regions. Vertical overlap may span at most 10% of the shorter height. Reject the group if another reference or prediction overlaps the envelope by more than 20% of the smaller area. Join the regions from top to bottom and grade the prediction once. Split predictions, side-by-side columns and table merges remain unscored. HTML table markup in the prediction or any candidate reference disqualifies a prose merge, even when labeled as text.

The two policies generate distinct target IDs. Each run writes metric-ready `labels.jsonl`, per-block `evidence.jsonl` with accepted reference IDs and reasons, and a `manifest.json` with counts and the input hash. Report scored coverage for both policies along with any metric differences. Selection can favor simpler page layouts.
