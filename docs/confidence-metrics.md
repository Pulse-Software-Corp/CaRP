# Evaluate confidence offline

[Back to README](../README.md)

The evaluator measures whether native confidence identifies incorrect predictions and whether its numerical values match an explicit correctness target. It uses local labeled records, makes no provider calls, and produces no composite ranking.

## Run

```bash
uv run carp evaluate-confidence \
  --input data/labeled-confidence.jsonl \
  --output runs/metrics.json \
  --html runs/metrics.html \
  --bootstrap-samples 200 --seed 17
```

The JSON report contains all metric values, bin results, coverage counts, configuration, input hash, and requested uncertainty intervals. `--html` also writes a self-contained report with reliability plots and tables. Keep input records and results under Git-ignored directories such as `data/` and `runs/`.

## Input contract

Supply UTF-8 JSONL: one object per line for each unit, signal, and correctness target. The following object is an illustrative synthetic record; serialize it onto one line in the input file:

```json
{
  "provider": "example_parser",
  "document_id": "doc-a",
  "unit_id": "word-1",
  "signal": "ocr_confidence",
  "granularity": "word",
  "target": "normalized_exact_match",
  "target_kind": "binary",
  "score_semantics": "probability_correct",
  "cohort": "challenge",
  "confidence": 0.92,
  "correctness": 0,
  "strata": {"category": "text", "source_type": "scan"}
}
```

| Field | Contract |
| --- | --- |
| `provider`, `document_id`, `unit_id` | Nonempty identifiers. Document IDs must refer to the same original across providers. |
| `signal`, `granularity`, `target` | Nonempty names identifying the native score, evaluated unit, and declared correctness rule. |
| `target_kind` | `binary` for correctness 0 or 1; `graded` for correctness in `[0, 1]`. |
| `score_semantics` | `probability_correct` for binary targets; `expected_correctness` for graded targets; or `ranking` for either kind. |
| `cohort` | Required cohort name. Different cohorts are always reported separately. |
| `confidence`, `correctness` | Required finite numbers in `[0, 1]`, or explicit `null` when unavailable. Booleans are invalid. |
| `status` | Optional: `predicted` (default), `spurious`, or `omitted`. |
| `cluster_id` | Optional resampling group, such as a verified template family; defaults to `document_id`. |
| `correctness_threshold` | Optional for graded targets: correctness below this value is an error for discrimination metrics. |
| `strata` | Optional map of nonempty string names to nonempty string values. |

A row is unique by provider, document, unit, signal, granularity, target, and cohort. Duplicate records, duplicate JSON fields, unknown fields, invalid numbers, inconsistent target definitions, and inconsistent document clusters are rejected. Each document belongs to one cohort and one resampling cluster. A named target has one kind and correctness threshold; a provider/signal/target has one score-semantics declaration.

`*.confidence.json` exports are **not directly accepted**. For native words, use [Pulse word alignment](word-alignment.md) to produce reference-agreement labels and token-level evidence. Other targets require their own declared normalization and alignment protocol. Match OCR confidence to its associated OCR text, which may differ from refined parser output. A box score is not automatically a probability of correct text. Choose `ranking` when testing an association without asserting a probability or expected-correctness interpretation.

## Missing values and omissions

- An emitted unit without a confidence score uses `confidence: null`. It contributes to availability counts, not confidence metrics.
- A unit awaiting adjudication uses `correctness: null`. It contributes to label-coverage counts but cannot be scored yet.
- An unmatched extra prediction uses `status: "spurious"` and `correctness: 0`, retaining its native confidence if present.
- An omitted reference unit uses `status: "omitted"`, `correctness: 0`, and `confidence: null`. It is counted separately and never becomes an artificial low-confidence prediction.

Metrics use emitted units with both a numeric confidence and a correctness label. Coverage also reports accuracy/mean correctness over **all supplied labeled predictions**, including those missing confidence. Omission counts describe only supplied records; the evaluator cannot infer reference recall or wholly missing documents from an incomplete input file.

## Measurements

For binary targets, `Y = 1` means correct and `Y = 0` means incorrect; `c` is the reported confidence. For error detection, the positive class is an error and the ranking score is `1 - c`.

| Measurement | Definition and interpretation |
| --- | --- |
| Pooled AUROC | Fraction of correct–incorrect pairs where the correct unit has higher confidence, with half-credit for ties. Constant scores receive 0.5 when both outcomes exist. |
| Within-document AUROC | Unweighted mean of each eligible document's AUROC. Only documents with both correct and incorrect scored units contribute; eligible and total document counts are reported. |
| Error Average Precision | Recall-weighted precision over tied score groups, not trapezoidal PR area. Report alongside error prevalence; a constant score's AP equals prevalence. |
| Error recall at a false-alarm limit | Greatest attainable error recall while flagging at most the specified fraction of correct units. A flag means `confidence <= threshold`. Defaults: 1% and 5%. |
| ECE | `sum(bin_count / N × abs(mean_confidence - mean_correctness))`. Lower is better. |
| Squared calibration error | `sum(bin_count / N × (mean_confidence - mean_correctness)^2)`. Average correctness within the bin before squaring. |
| High-confidence error rate | Incorrect scored units with `c >= t`, divided by all scored units with `c >= t`. |
| Share of errors retaining high confidence | Incorrect scored units with `c >= t`, divided by all incorrect scored units. Defaults for `t`: 0.90, 0.95, 0.99. |
| Brier / MSE | `mean((c - Y)^2)`. Named Brier for binary targets, MSE for graded targets. Supplementary; parser accuracy affects it. |
| Constant baseline and skill | Baseline is the scored cohort's correctness variance: the MSE of always predicting its mean correctness. Skill is `1 - MSE / baseline`, undefined for zero variance. |

The constant baseline uses evaluation labels to describe that cohort; it is not an independently trained predictor. Each provider has a different baseline, so skill is provider-relative. High-confidence results also include their numerators, denominator counts, and the fraction of scored units above the threshold.

No tied group is split or randomly ordered. Recall-at-false-alarm results do not interpolate through a tied group to claim an unattainable threshold. A `null` threshold represents flagging nothing. Undefined metrics use `null` with supporting counts/reasons: AUROC and recall-at-false-alarm require both outcomes, while error AP is undefined with no errors.

Distributions include minimum, maximum, mean, standard deviation, quantiles, distinct score counts, exact zero/one counts, and separate summaries for correct and incorrect units. These reveal constant scores and saturation.

For a graded target, calibration and MSE always use the original graded correctness. Adding `correctness_threshold` enables separate binary error-detection and high-confidence-error measurements; it does not reinterpret confidence as a probability of passing that threshold. Without a threshold, those binary metrics are unavailable. `score_semantics: "ranking"` suppresses ECE, calibration gaps, Brier/MSE, and skill while retaining confidence–correctness bin summaries and ranking metrics.

## Calibration bins

Defaults are ten equal-width bins: `[0, 0.1)`, `[0.1, 0.2)`, …, `[0.9, 1]`. Every bin is retained, including empty bins. Each reports:

- Boundaries, inclusion rule, and scored-unit count.
- Mean confidence and mean correctness (accuracy for binary targets).
- Correct/error counts when a binary error target exists.
- Signed gap (`confidence - correctness`), absolute gap, and squared gap. A positive signed gap indicates overconfidence.
- Bootstrap intervals for bin means and signed gaps when requested and estimable.

Reliability plots compare each bin's mean confidence with mean correctness. ECE is a summary, not a replacement for the bins. Fix bin boundaries before examining results and check sensitivity to binning; coarser bins can hide opposing errors. For finer resolution near high confidence:

```bash
uv run carp evaluate-confidence \
  --input data/labeled-confidence.jsonl --output runs/fine-bins.json \
  --bin-edges 0,0.5,0.8,0.9,0.95,0.99,1 \
  --high-thresholds 0.9,0.95,0.99 --false-alarm-rates 0.01,0.05
```

Identical confidence values always remain together. The example boundaries are a configuration example, not a prescribed benchmark protocol.

## Groups and uncertainty

Reports always separate provider, signal, granularity, target, score semantics, and cohort. Add `--stratify category --stratify source_type` to produce one-axis breakdowns alongside each pooled cohort group. Every row must supply each requested stratum; the command does not silently drop unclassified rows or construct intersectional groups.

Bootstrap intervals are opt-in: `--bootstrap-samples` defaults to `0` (disabled). A positive request requires at least 20 replicates; use substantially more for publication estimates and check stability. The seeded bootstrap resamples whole documents, or supplied template clusters, with replacement and recomputes metrics. Related documents should share a `cluster_id`.

Intervals are 95% percentile intervals. At least two clusters and 20 defined replicates are required for an interval. Empty bins or single-class resamples may make estimates undefined; the report shows defined and undefined replicate counts. Sparse errors can still give weak evidence despite many words or pairs. These are within-group intervals, not paired confidence intervals for provider differences, and the evaluator does not fit recalibration or learn deployment thresholds.

## Definitions and references

The metrics are implemented locally; these sources describe the statistical definitions and limitations:

- [scikit-learn ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html): ranking evaluation.
- [scikit-learn Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html): non-interpolated precision–recall summary.
- [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration): reliability diagrams and why Brier does not isolate calibration.
- [Kumar, Liang and Ma, Verified Uncertainty Calibration, NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/f8c0c968632845cd133308b1a494967f-Abstract.html): limitations of finite-bin calibration estimation.
