# CaRP evaluation methodology

[Back to README](../README.md)

## Reproduce CaRP-300

The [benchmark command](../README.md#reproduce-the-benchmark) uses the two pinned datasets. It verifies the annotation digest before grading. The local [layout page list](../src/carp/layout-pages.csv) identifies the 111 pages from 59 PDFs with verified coordinates under the common layout protocol. Keep both datasets in their original directory structure.

Document grades use primary ground-truth readings. The scorer weights words by 12 and each other applicable component by 11. It averages the available components by weight, then gives each PDF equal weight and reports the mean on a 0–100 scale. Component values in `scores.csv` use a 0–1 scale. Empty cells indicate inapplicable components.

Confidence evaluation uses the released words, blocks and scores. Pulse Ultra OCR contributes words and Pulse Ultra 3 contributes blocks. All five vision models contribute both. The matcher can accept a complete alternative reading. It uses PDF glyph positions and page geometry to resolve ambiguous matches. Word success requires normalized agreement. Block quality is continuous, with a similarity of at least 0.95 counted as success for error detection. Coverage includes outputs without a usable label or confidence in its denominator. The reported confidence metrics use fractions.

The paired comparison covers 248 challenge PDFs and 50 controls. Two challenge documents exceeded the 128,000-token page budget. Kimi stopped on page 2 of keep-821e1dc1e91c7415 and Nemotron on page 1 of keep-572b9229cba43f9a. An incomplete parse receives no grade. The per-document file retains grades from the other systems on those two PDFs. For the shared cohort, 108 pages qualify for layout scoring.

Coordinate errors affect which blocks can be scored. Only 781 of 8,898 Nemotron blocks and 3,273 of 9,906 DeepSeek blocks enter the paired confidence estimates. Interpret those estimates as conditional on the scored subsets. The five vision models use their submitted pixel coordinates without model-specific corrections.

We checked one-to-one matches by stripping markup, applying Unicode NFKC and case folding, and retaining only letters and digits. We required a string of at least 18 characters that appears exactly once on each side of the page. For 186 of 232 such Nemotron pairs, the link pointed to a different ground-truth region than the text indicated. This diagnostic sample is selective. The difference can arise from a misplaced box or an incorrect link. It does not estimate the error rate of the entire matcher.

The 95% intervals use 1,000 document bootstrap draws with replacement (seed 20261119), sharing the same draws across systems. For each cohort, the document scorer sorts PDF identifiers and restarts the seed. The pooled confidence analysis resamples whole documents and includes all eligible units from each selected PDF.

## What we measure

Accuracy measures how correct an extraction is. Confidence evaluation measures how well a reported score predicts that correctness. A highly accurate parser can still be overconfident about its remaining errors.

| Question | Offline evaluation |
| --- | --- |
| Do incorrect predictions receive lower confidence? | Pooled AUROC and macro within-document AUROC, with eligible-document counts. |
| Can low confidence identify errors without flagging many correct predictions? | Error recall at attainable thresholds meeting 1% and 5% false-alarm limits. |
| Are errors concentrated among the lowest-confidence predictions? | Error Average Precision, with error prevalence reported alongside it. |
| Are reported probabilities meaningful? | Reliability plots, per-bin counts and calibration gaps, ECE, and squared calibration error. |
| How often are incorrect predictions highly confident? | Both the error rate among high-confidence predictions and the share of all errors retaining high confidence. |
| How close are the numerical predictions to correctness? | Supplementary Brier/MSE, a provider-relative constant baseline, and skill. |
| Where is confidence unavailable? | Numeric-confidence and label coverage, missing-score counts, reported omissions, and confidence distributions. |
| Does performance hold on difficult documents? | Separate cohort and stratum results, with optional document/template-cluster bootstrap intervals. |

The offline evaluator computes these measurements from explicitly aligned, labeled records. The separate [Pulse word alignment](word-alignment.md) command creates labels for native words while preserving their confidence provenance. ParseBench 2 supplies accuracy measurements; its page-level scores do not automatically supply native-word correctness labels. See the [confidence metrics guide](confidence-metrics.md) for the input contract, formulas, defaults, and CLI.

For whole-word agreement, `Y = 1` for agreement and `Y = 0` for an established error, including a confirmed insertion. Unresolved outcomes stay unknown and are excluded from confidence metrics. A probability-style confidence claims how likely that event is given the system's evidence. Calibration means that predictions scored near `0.8` are correct about 80% of the time. For a graded target in `[0, 1]`, the corresponding claim is expected correctness. The probability of passing a threshold is a separate quantity.

A region's target must be defined separately: text correctness, localization, and joint correctness are different events. The benchmark must test each native signal against an explicit target and report its stated semantics. It cannot assume that an OCR score, a box score, and a page-quality score all estimate the same quantity.

Report error detection and calibration together. A constant score can be calibrated while identifying no individual mistakes. Brier/MSE combines several properties and depends on each provider's correctness distribution; the provider-relative skill baseline is a diagnostic, not a shared denominator or a composite leaderboard score. Error Average Precision also depends on error prevalence. AUROC avoids the simple majority-class advantage, but providers still have different error sets.

## Confidence is provider-specific

| Provider | Signals retained | Interpretation and limitations |
| --- | --- | --- |
| Pulse Ultra OCR | Native word confidence | Evaluated against normalized whole-word agreement. |
| Pulse Ultra 3 | Native block confidence | Evaluated against graded text similarity. |
| Five vision models | Prompted `self_reported_word_exact` and `self_reported_block_content_quality`, with word and block boxes | Word scores predict exact transcription; block scores predict expected graded content quality. These are self-reported estimates, not token probabilities or localization confidence. |

Some upstream accuracy adapters fill absent layout confidence with `1.0`. **Only `*.confidence.json` and the underlying response should be used for confidence research.** The normalized `*.result.json` files remain compatible with the upstream accuracy scorer and may contain those upstream defaults. The Claude and GPT adapters leave normalized layout confidence `null`.

The LLM prompt asks for word confidence in exact transcription, preserving case and punctuation. Pulse-normalized word labels can merge distinctions in that requested target; report calibration against this declared reference-agreement target without claiming source-verified exact transcription. The requested block target is graded: `Y = 1 - edit_distance(predicted_text, reference_text) / max(text_lengths)`, using plain text without formatting; two empty texts have similarity `1`. Its confidence estimates `E[Y | evidence]`, not the probability that the whole block is perfect. Each evaluation must state its normalization, correspondence, and empty-content policies. Geometry is not part of either requested content-confidence target.

The LLM profiles are structured extraction configurations built on ParseBench interfaces. Their explicit confidence prompt can change parsing behavior. Preserve and publish the prompt, schema, model identifier, rendering settings, and reasoning effort with results; do not present them as unchanged upstream ParseBench runs. Self-reported scores can be evaluated by the same metrics once their targets are aligned, but keep their signal provenance visible alongside native parser scores.

The LLM adapters retain text confidence when a numeric box has invalid geometry; that normalized box becomes `null` and the issue is reported. Empty word arrays in text-bearing blocks are also flagged. Report these geometry and word-availability gaps alongside metrics: they can limit reference alignment, and neither a valid box nor a nonempty word list proves complete extraction.

Do not pool different signals into one calibration curve without first specifying what correctness each signal is being tested against. A box's position, its text, its semantic type, and the completeness of its contents are distinct targets. Inspect sidecar availability and failed-page records as well as top-level collection status.

The [benchmark command](../README.md#reproduce-the-benchmark) treats an empty ground-truth block as unknown and scores an eligible empty text prediction against nonempty ground truth as zero.

## Building the confidence test set

The [CaRP-300](https://huggingface.co/datasets/pulse-ai/CaRP-300) release includes 250 challenge documents and 50 randomly sampled controls. Report the two cohorts separately. For a new evaluation, select and freeze the corpus before inspecting confidence results.

Annotations need word text, word/region geometry, page identity, and region type, with a documented completion and adjudication process. Specify text normalization, coordinate transforms, matching rules, and correctness targets before scoring. Missing predicted content contributes to parsing recall; it has no native predicted confidence to evaluate. Label extra predictions as errors when reference scope supports that conclusion, and report unresolved cases separately.

Keep related documents and their perturbations in the same split. Reserve a separate calibration split if testing score remapping, report raw and recalibrated results separately, and bootstrap by document or verified template family. Publish signal availability and per-provider error prevalence with the metrics. The metric evaluator supports supplied cluster IDs and keeps cohorts separate; alignment runs as an explicit preceding step. Dataset adjudication and recalibration fitting remain separate work.
