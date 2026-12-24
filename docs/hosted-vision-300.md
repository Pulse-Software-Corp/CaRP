# Run hosted vision models on CaRP-300

## Prepare the inputs

From the repository root, download and verify the 300 PDFs and their annotations.
Set `HF_TOKEN` if the dataset requires authentication. Preparation makes no model calls.

```bash
uv sync --locked
uv run python -m carp.collect300 prepare --output data/carp300
```

Collection sends rendered pages to the selected service and incurs charges.
Each page has a **128,000-token output limit** by default. Reasoning and the
final response share that limit. Keep the run directory private.

## OpenRouter

Set `OPENROUTER_API_KEY`. Each collection phase runs all three models.

| Model | OpenRouter ID | Endpoint |
| --- | --- | --- |
| DeepSeek V4.1 Flash 1214 | `deepseek/deepseek-v4.1-flash-1214` | `deepinfra/fp8` |
| Kimi K3.1 Pro | `moonshotai/kimi-k3.1-pro` | `deepinfra/bf16` |
| Nemotron 3.5 Super VL | `nvidia/nemotron-3.5-super-vl` | `crusoe/bf16` |

Run each command separately. Check the first page before starting the next
14 pages. The forecast checks the saved results and available credits
without submitting pages.

```bash
uv run python -m carp.openrouter300 smoke
uv run python -m carp.openrouter300 pilot
uv run python -m carp.openrouter300 forecast
```

Use the same `--root` (default `runs/openrouter-300`) in every phase.
To lower the limit, pass the same `--max-output-tokens` value to all four commands.
The default spending cap is $100 across all models and phases. To authorize a
$140 total, pass `--total-cap-usd 140` to both `forecast` and `remainder`.
The forecast must fit the available budget before the last 293 PDFs can run.

```bash
uv run python -m carp.openrouter300 remainder
```

A phase exits with a nonzero status if a document fails. Check `_suite.json`
and each model's `_collection_summary.json` before continuing. Report how
many PDFs completed and compare models on the same document IDs.

## Direct provider APIs

These profiles use separate accounts and billing. The OpenRouter cap does
not apply. Set the key for the selected profile and use a new output directory.

| Profile | Environment variable |
| --- | --- |
| `deepseek_v4_1_flash` | `DEEPSEEK_API_KEY` |
| `kimi_k3_1_pro` or `kimi_k3_2_flash` | `MOONSHOT_API_KEY` |
| `nemotron_3_5_super_vl` | `NVIDIA_API_KEY` |

This example submits three PDFs to Kimi. Omit `--pilot 3` to submit all 300.

```bash
uv run python -m carp.collect300 run --manifest data/carp300/inputs.jsonl \
  --profiles kimi_k3_1_pro --pilot 3 --output runs/kimi-pilot
```
