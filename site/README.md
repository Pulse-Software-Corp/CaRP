# CaRP website

Run the rankings and interactive figures from `site/` with Node.js 22.13 or later.

```sh
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). The [scores and curves](src/data/) are bundled. Run `npm test`, `npm run lint`, `npm run typecheck` and `npm run build` to check the site.

## Document viewer

The optional explorer displays scans, model outputs, confidence and per-document grades. It reads a local export during development and a private Vercel Blob collection in production. If no collection is available, it links to the datasets.

Use complete copies of [CaRP-300](https://huggingface.co/datasets/pulse-ai/CaRP-300/tree/297a5664851e7d33caf0485ac92e783fedf5a41f) and [CaRP-300-Results](https://huggingface.co/datasets/pulse-ai/CaRP-300-Results/tree/88f06d20d328c864afde15dd17f58e4420163112), including PDFs and the dataset license. From the [repository root](../README.md), run these commands before starting the site.

```sh
uv run carp benchmark --benchmark /path/to/CaRP-300 --results /path/to/CaRP-300-Results --output scores
uv run python site/scripts/documents.py --benchmark /path/to/CaRP-300 --results /path/to/CaRP-300-Results --scores scores/scores.csv
```

The local server serves `site/public/collection/` directly. Keep that directory out of deployments. Keep the license and per-document credits with the PDFs. Move an existing collection before rebuilding.

The explorer recomputes matches from the released files. Block comparisons show one-to-one links only. Word comparisons distinguish alternative readings. The confidence charts use the published estimates.

To refresh just the document rankings, run `uv run python site/scripts/rankings.py scores/intervals.csv` from the repository root. Run `uv run pytest -q site/tests` to check the exporters. Font and logo credits appear in [third-party notices](../THIRD_PARTY_NOTICES.md).

## Hosted explorer

Use a private Vercel Blob store with credentials available only to the production server. Keep the local collection out of deployments. Create a checksum manifest from the reviewed export, including the license and credits. Run this from the site directory with the manifest outside the collection.

```sh
(cd public/collection && find . -type f | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) > SHA256SUMS
shasum -a 256 SHA256SUMS
```

Use the printed hash as `collectionSha256` in `src/data/results.json` and as the directory name in `carp-300/<collectionSha256>/`. Upload the export there using its relative paths. Verify each file, upload `index.json` last, then place `SHA256SUMS` alongside it. Deploy once the entire collection verifies. Keep earlier collections available for deployments that still reference them.

The server verifies the manifest and checks each file before serving it. Anyone with access to the site can read approved files through `/collection/`. Previews and deployments without credentials show dataset links.

## Comparison cohort

The rankings and confidence figures use the 298 PDFs (638 pages) with complete predictions from every parser. The explorer lists all 300 PDFs. Kimi and Nemotron each missed a different document. The viewer marks the affected model as unavailable for that document and preserves the other parsers’ results. The rankings script reads the shared estimates from the intervals file. The explorer script uses all 1,798 document grades in the scores file.
