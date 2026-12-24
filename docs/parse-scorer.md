# Offline parse accuracy scorer

Pulse's offline scorer grades document extraction accuracy from saved element JSON files. It runs locally without API credentials. Use `carp score pulse` for [document and batch reports](running.md#score-saved-predictions).

```python
from carp.scoring.pulse.api import DEFAULT_WEIGHTS, grade_parse, overall

scores = grade_parse("truth.json", "prediction.json")
print(scores)
print(overall(scores, DEFAULT_WEIGHTS))
```

`ParseGrader().grade(truth_path, prediction_path, threading.Event())` exposes the underlying cancellable interface. Files are streamed to temporary disk storage, with text matched in page windows and tables paired across the document. An empty `elements` list is a valid empty prediction; a missing `elements` member raises `OutputExpired`. Malformed input raises `Unreadable`.

## Input contract

Both files contain the same element schema:

```json
{
  "elements": [
    {
      "category": "Text",
      "content": "Example paragraph with amount 123.45",
      "page": 1,
      "bbox": [0.1, 0.2, 0.9, 0.2, 0.9, 0.3, 0.1, 0.3]
    }
  ]
}
```

- `category`: `Title`, `Section-header`, `Text`, `List-item`, `Caption`, `Footnote`, `Page-header`, `Page-footer`, `Page-number`, `Table`, `Formula`, or `Figure`. Unknown categories become `Text`.
- `content`: the element's formatted text. Tables accept HTML with row and column spans or Markdown pipe tables. A Table element can contain several tables, with captions and text outside cells read as separate blocks. Formulas use LaTeX. Text may contain Markdown or HTML style markers. Content is optional for figures.
- `page`: a positive whole JSON number, starting at 1. Integer-valued floats such as `5.0` normalize to `5`. Missing values, booleans, strings, fractional or nonpositive numbers, and nonfinite numbers fall back to 1. Preserve reading order within each page.
- `bbox`: eight numbers describing four corners. Use the same coordinate frame and units on both sides, conventionally fractions of the page. Four-number rectangles are not accepted as boxes. Omit unavailable geometry rather than inventing it.
- `selected`: optional boolean. For nonempty text without a checkbox mark, `true` adds a checked box and `false` adds an unchecked box. Omit the flag when the element has no checkbox.
- `cells`: optional array for an HTML Table element, with one entry per cell in HTML order. The same `selected` flags supply checkbox marks for cells without written marks.

Provider adapters and annotation conversion must preserve native content, categories, ordering, and geometry semantics. The scorer does not align cropped or rotated coordinate frames or recover structure from a page-level Markdown string.

## Input conversion

Convert saved inputs offline with `carp convert pulse`.

```bash
uv run carp convert pulse --format annotations \
  --input data/page.annotation.json --page 1 --output data/page.elements.json

uv run carp convert pulse --format pulse \
  --input runs/example.raw.json --output runs/example.elements.json
```

Use a new output path. The converter records the input hash, source metadata and warnings alongside the elements.

- `annotations` accepts one page with a `regions` list. Each region needs a `category`, `text` and a four-number `bbox` on a 0–1000 XYXY grid. Set `--page` to its one-based page number (default 1). The original region, including its ID, uncertainty and selection marks, stays in `source_region`.
- `pulse` accepts a native response with an `elements` array, either directly or inside `native_response`. The converter preserves the source elements and flags missing page numbers.

Transcribed stamps and signatures become text elements. Empty ones remain figures. For figures and charts, the scorer evaluates geometry and leaves text unscored. Explicit formulas retain their category. Empty form fields keep their geometry. Empty `other` regions keep their boxes only in the source metadata because they can represent blank-page placeholders or unspecified visuals.

Review warnings about uncertainty, unavailable geometry and ambiguous checkbox states before interpreting scores. Warnings do not automatically exclude items from scoring.

## Metrics

All returned values range from 0 to 1; higher is better. An inapplicable item is absent, never implicitly zero.

| Item | Definition |
| --- | --- |
| `words` | One minus word errors divided by the larger token count, floored at zero. Includes standalone punctuation and excludes digit-bearing tokens and checkbox marks. |
| `numbers` | The corresponding token-error score for digit-bearing tokens, including table cells. Split and merged table pieces can be compared together. |
| `checkboxes` | Token-error score for checked and unchecked marks in text and table cells. |
| `tables` | T-LAG table adjacency similarity; missing and extra tables contribute zero. |
| `formulas` | Canonical LaTeX token similarity for matched formula lines, penalizing unmatched lines. |
| `layout` | Intersection-over-union credit across boxed reference blocks and extra boxed predictions. Missing boxes on predicted matches earn zero credit. |
| `structure` | Correct type and heading ancestry over matched, missing, and extra text blocks. |
| `text_styles` | Character-level F1 for bold, italic, underline, strikethrough, and highlight across text, headings, page furniture, and table cells. |
| `paragraphs` | F1 for body block starts within two characters, including missing and extra starts. |

The default overall uses 12 integer weight points for `words` and 11 for each other item, renormalized over applicable items. `overall(scores, weights)` also accepts explicit weights. `run_scores(documents, RUBRIC)` averages each item over documents where it is available; `run_overall(document_overalls)` averages the document overalls. Whole-document grading is not equivalent to averaging separately graded pages.

Report metric coverage alongside averages. Layout requires at least one ground-truth box. Text styles are graded when either side has styled characters. The set of applicable metrics can differ between providers.

Table scoring uses [T-LAG, introduced in PulseBench-Tab](https://github.com/Pulse-Software-Corp/PulseBench-Tab): directional cell-adjacency edges, with cell edit similarity raised to the seventh power. Tables pair across the whole document using the first 4,000 characters of cleaned cell text and a token-sort similarity threshold of 30/100. Formula lines also pair across the document. The table reader scores each top-level HTML table and removes empty rows and trailing empty cells under its span rules. Content and geometry both contribute to matching, so removing boxes can change more than the layout score.

## Provenance

The standalone Pulse scorer records the public scoring rules as `carp-pulse-v1` in [`SOURCE_REVISION`](../src/carp/scoring/pulse/api.py). Record the CaRP Git commit alongside that identifier to reproduce a run.

Standalone adaptations preserve input validation and require a valid table/formula match location before excusing unmatched text. Positive integer-valued float pages retain their page number, and whitespace normalization preserves character-to-style alignment. The local normalizer reads paired HTML superscripts and subscripts before emphasis. It preserves their text with the existing ^ and _ prefixes and keeps footnote stars literal. This prevents formatting tags from appearing as words when a script contains emphasis or a footnote marker. The same rule applies to references and predictions, including table cells. These adaptations are covered by synthetic regression tests.

Word-confidence evaluation adds its own normalization and per-record accounting, described in [word alignment](word-alignment.md). Changing the scorer snapshot or alignment protocol requires recomputing labels and metrics.

It is separate from the pinned ParseBench scorer. Their metrics and aggregation differ, so numeric scores are not interchangeable. No documents, annotations, provider outputs, or benchmark results are included with this scorer. Dependencies and resolved versions are recorded in `pyproject.toml` and `uv.lock`.
