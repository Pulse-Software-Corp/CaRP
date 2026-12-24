import { comparison, corpus, paper } from "@/data/benchmark";
import { coverFonts } from "./coverFonts";
import { Cover } from "@/components/cover/Cover";
import "@/components/cover/cover.css";
import "@/components/cover/rankings.css";
import "@/components/cover/figures.css";

export default function Home() {
  return (
    <main id="main" className={`ca-shell ${coverFonts}`} aria-label="CaRP">
      <Cover />
      <section id="method" className="ca-method" aria-labelledby="method-title">
        <div>
          <h2 id="method-title">How we scored the parsers</h2>
          <p>
            We tested parsers on {corpus.documents} PDFs, from scientific papers to handwritten records.
            Human reviewers checked the ground truth text and layout across all {corpus.pages} pages.
          </p>
          <p>
            Pulse Ultra OCR returned word confidence and Pulse Ultra 3 returned block confidence.
            The five language models reported confidence when prompted.
          </p>
          <p>
            Rankings and figures use the same {comparison.documents} documents ({comparison.pages} pages).
            The explorer keeps all {corpus.documents} PDFs. Kimi and Nemotron each left one page incomplete in
            different documents. We excluded both documents from all comparisons. Each available result
            still appears in the explorer.
          </p>
        </div>
        <div className="ca-scoring">
          <h3>Text accuracy</h3>
          <p>
            A word counted as correct if it matched the ground truth after normalization. For text blocks, we
            measured character similarity and counted anything below 95% as an error. Coverage is the share of
            each parser’s output with both a confidence score and a known outcome.
          </p>
          <h3>Confidence calibration</h3>
          <p>
            For each model, we grouped its scored predictions into ten equal confidence
            ranges. In each range, we compared mean confidence with word accuracy or mean block similarity.
            Expected calibration error (ECE) averages the absolute gaps, weighting each range by its number of
            predictions.
          </p>
        </div>
        <a className="ca-paper" href={paper} target="_blank" rel="noopener noreferrer">
          Read the paper
        </a>
      </section>
    </main>
  );
}
