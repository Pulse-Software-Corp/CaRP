# Collect predictions and score saved outputs

For the published benchmark, use the [offline workflow](../README.md#reproduce-the-benchmark). The commands below support new documents and provider runs.

## Collect a provider run

Run `uv sync --locked` and `uv run carp profiles` from the repository root. Create a JSONL manifest with one unique ID per document. Relative paths resolve from the manifest directory.

```json
{"example_id":"example","file":"pdfs/example.pdf"}
```

Check the files and hashes locally before submitting documents.

```sh
uv run carp validate --manifest data/inputs.jsonl
```

| Profile | Credential |
| --- | --- |
| `gpt_6_2_sol` | `OPENAI_API_KEY` |
| `claude_opus_5_5` | `ANTHROPIC_API_KEY` |
| `deepseek_v4_1_flash` | `DEEPSEEK_API_KEY` |
| `kimi_k3_1_pro`, `kimi_k3_2_flash` | `MOONSHOT_API_KEY` |
| `nemotron_3_5_super_vl` | `NVIDIA_API_KEY` |

Set the credential in your environment. The following command sends documents to the selected provider and incurs charges. Choose a new output directory.

```sh
uv run carp run --pipeline gpt_6_2_sol --manifest data/inputs.jsonl \
  --output runs/gpt --workers 1
```

See [hosted vision collection](hosted-vision-300.md) for the budgeted OpenRouter workflow. The saved Pulse Ultra OCR and Pulse Ultra 3 outputs are available in the results dataset.

## LLM parsing with confidence

The GPT and Claude profiles use medium reasoning effort, a 128,000-token output cap per page and a 1,800-second read timeout. The runner renders PDFs at 150 DPI and limits the longest image edge to 1,600 pixels. Up to four pages per document can run in parallel. The `--workers` flag controls document concurrency.

The [prompt and schema](../src/carp/providers/llm_contract.py) request word transcriptions, block structure, bounding boxes and self-reported confidence. Reasoning and the structured answer share the output budget. The `--max-output-tokens` flag accepts a lower limit. Use `--request-timeout` to adjust the read timeout from 1 to 3,600 seconds.

### Recover an LLM run

For a direct LLM profile, select the documents to recover in a new manifest. Reuse the same profile and source files. Recovered pages retain their original settings. Only missing or retryable pages require another request. The retry budget must be at least the original limit and cannot exceed 128,000.

```sh
uv run carp run --pipeline gpt_6_2_sol --manifest data/recovery.jsonl \
  --resume-from runs/gpt --output runs/gpt-recovery
```

## Inspect outputs

The runner writes metadata to `_run.json` and document statuses to `_collection_summary.json`. Retain raw responses for verification. Use the explicit `*.confidence.json` records for confidence analysis. Some upstream normalized outputs fill missing layout values with 1.0. These defaults do not represent provider confidence.

Successful LLM outputs include `*.elements.json` for the document scorer. Provider run directories may also contain document text, request metadata and error payloads. Keep them out of source control.

## Score saved predictions

For the Pulse scorer, supply [element JSON](parse-scorer.md#input-contract) files or directories with matching relative filenames. A ParseBench 2 evaluation requires compatible test cases and a collection directory with corresponding `*.result.json` files.

```sh
uv run carp score pulse --truth data/truth.json \
  --predictions runs/gpt/example.elements.json --report-dir reports/gpt

uv run carp score parsebench-2 --truth data/text-test-cases \
  --predictions runs/gpt --report-dir reports/gpt --subset text
```

Each scorer writes a separate `report.json` under the report directory. The `carp benchmark` command reports the primary CaRP document grades and pooled confidence metrics. The adapted ParseBench comparison and cost estimates are separate analyses.
