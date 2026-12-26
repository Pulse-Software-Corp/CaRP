# CaRP

**Confidence and Reliability in Parsing**

CaRP measures how well a document parser’s confidence predicts the quality of its output. The benchmark covers 300 PDFs and 644 pages, with 250 challenge documents and 50 randomly sampled controls.

- [CaRP-300](https://huggingface.co/datasets/pulse-ai/CaRP-300/tree/297a5664851e7d33caf0485ac92e783fedf5a41f) contains PDFs and human-reviewed ground truth, including alternative readings.
- [CaRP-300-Results](https://huggingface.co/datasets/pulse-ai/CaRP-300-Results/tree/88f06d20d328c864afde15dd17f58e4420163112) contains saved provider outputs. Each filename identifies the corresponding PDF.

## Reproduce the benchmark

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, install the locked dependencies and download the pinned datasets. If the datasets require authentication, sign in with an authorized Hugging Face account first.

```sh
uv sync --locked
uv run hf download pulse-ai/CaRP-300 --repo-type dataset \
  --revision 297a5664851e7d33caf0485ac92e783fedf5a41f --local-dir data/CaRP-300
uv run hf download pulse-ai/CaRP-300-Results --repo-type dataset \
  --revision 88f06d20d328c864afde15dd17f58e4420163112 --local-dir data/CaRP-300-Results
uv run --offline carp benchmark --study paired --metrics both \
  --benchmark data/CaRP-300 --results data/CaRP-300-Results --output scores
```

Scoring runs locally without provider keys or inference calls. The default paired study uses the 298 PDFs shared by all seven systems for the revised paper and website. For a four-system comparison on all 300 PDFs, replace `--study paired` with `--study main` and choose a new output directory. This selects the comparison cohort and systems. To repeat a historical run, also use its original input and prediction revisions. Use `--metrics documents` for the default document scores or `--metrics confidence` for the pooled word and block evaluation.

| Output | Contents |
| --- | --- |
| `scores.csv` | One row per completed document and system, including the applicable component scores |
| `intervals.csv` | Mean document grades and 95% bootstrap intervals overall and by cohort |
| `confidence.csv` | Word and block coverage, agreement, calibration and error detection with 95% intervals |

Pulse Ultra OCR supplies word confidence. Pulse Ultra 3 supplies block confidence and document grades. GPT-6.2 Sol, Claude Opus 5.5, DeepSeek V4.1 Flash, Kimi K3.1 Pro and Nemotron 3.5 Super VL contribute to all three evaluations. The 1,798 document grades include every complete parse. Rankings and pooled confidence metrics use the 298 PDFs (638 pages) that all systems completed. See [evaluation methods](docs/methodology.md) for eligibility and aggregation.

## Tools

- [Collect predictions](docs/running.md) with a provider API or [run hosted vision models](docs/hosted-vision-300.md). New LLM requests default to 128,000 output tokens per page.
- [Score extracted elements](docs/parse-scorer.md) or [run ParseBench 2](docs/running.md#score-saved-predictions) on compatible test cases.
- Align [words](docs/word-alignment.md) or [blocks](docs/block-alignment.md) and [evaluate labeled confidence scores](docs/confidence-metrics.md).
- Run the [benchmark website](site/README.md) locally.

Use `uv run carp --help` to inspect commands and `uv run pytest` to run the offline tests.

Code is released under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) and [citation metadata](CITATION.cff). Keep each PDF’s attribution with the document and follow its source terms.
