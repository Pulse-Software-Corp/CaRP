# Third-party notices

## ParseBench

- Project: https://github.com/run-llama/ParseBench
- Authors: LlamaIndex and ParseBench contributors
- Revision: `c61ff10646107900fdd400c6b3048e5f15f88cc2`
- License: [Apache License 2.0](https://github.com/run-llama/ParseBench/blob/c61ff10646107900fdd400c6b3048e5f15f88cc2/LICENSE)
- Integration: CaRP uses the accuracy metrics, schemas, provider interfaces and normalization code from the `parse-bench` package pinned to this Git revision.

The LLM providers use ParseBench interfaces with this repository's structured extraction and confidence prompt. Their attribution is separate from any provider SDK's license. Python dependency metadata and resolved versions are in `pyproject.toml` and `uv.lock`.

## Provider specifications

The integration uses public documentation and public SDK schemas:

- OpenAI: [GPT-6.2](https://developers.openai.com/api/docs/guides/latest-model), [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs), and [vision inputs](https://developers.openai.com/api/docs/guides/images-vision).
- Anthropic: [Claude Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview), [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), and [vision coordinates](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates).

Provider names identify integrations; they do not imply endorsement. Dataset licenses and document redistribution rights are independent of this repository's code license.

## Website fonts

The CaRP website bundles [Geist](site/src/app/fonts/geist-OFL.txt), [Geist Mono](site/src/app/fonts/geist-mono-OFL.txt) and [Newsreader](site/src/app/fonts/newsreader-OFL.txt) under the SIL Open Font License 1.1. The linked files contain the copyright and license notices.

The homepage uses [Source Serif 4](site/src/app/fonts/source-serif-4-OFL.txt), [Hanken Grotesk](site/src/app/fonts/hanken-grotesk-OFL.txt), [DM Sans](site/src/app/fonts/dm-sans-OFL.txt) and [IBM Plex Mono](site/src/app/fonts/ibm-plex-mono-OFL.txt). The CaRP wordmark is based on [Libre Caslon Display](site/src/app/fonts/libre-caslon-display-OFL.txt). All five typefaces are licensed under the SIL Open Font License 1.1.

## Website provider marks

[ProviderMark](site/src/components/ProviderMark.tsx) identifies models by their providers. The Pulse mark comes from Pulse’s own artwork. The Claude, OpenAI, DeepSeek, Kimi and NVIDIA paths come from [@lobehub/icons-static-svg 1.107.0](https://www.npmjs.com/package/@lobehub/icons-static-svg/v/1.107.0) under the [MIT License](https://github.com/lobehub/lobe-icons/blob/979a584b5e04a0354532c3ec296092ce57d9a9c9/LICENSE). The marks belong to their respective owners.

> MIT License
>
> Copyright (c) 2023 LobeHub
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
