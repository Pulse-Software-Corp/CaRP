"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { memo, useCallback, useMemo, useRef, useState } from "react";
import { diffWordsWithSpace } from "diff";
import { BenchmarkHeader } from "@/components/BenchmarkHeader";
import { Confidence, GroundTruth, ModelName, type PreviewProps, type Provider } from "./ReadingRows";
import { WordReadings } from "./WordReadings";
import { wordBoxes, wordGroups, type WordPage, type WordToken } from "./words";
import { dataset, outputs, parsers, repository, wordProviders } from "@/data/benchmark";
import { api, metricName, titleOf, type Detail, type Readings, type Summary } from "./records";
import { pageBoxes, passagesFor, type Passage } from "./passages";
import { useRecord } from "./useRecord";
import { DocumentLibrary } from "./DocumentLibrary";
import s from "./Reader.module.css";

const PageInspector = dynamic(() => import("./Explorer"), {
  loading: () => <p role="status">Loading comparison…</p>,
});

const WordInspector = dynamic(() => import("./WordInspector"), {
  loading: () => <p role="status">Loading words…</p>,
});

type Model = (typeof parsers)[number];
type View = "readings" | "scores" | "about";
type DocumentPage = { doc: Summary; page: number };

function Manuscript({
  doc,
  page,
  passages,
  active,
  select,
  data,
  preview,
  wordMode,
  words,
  token,
}: DocumentPage & {
  passages: Passage[];
  active: number;
  select: (index: number) => void;
  data?: Readings | null;
  preview?: Provider;
  wordMode: boolean;
  words?: WordPage | null;
  token?: WordToken;
}) {
  const title = titleOf(doc);
  const pdf = api + "/pdf/" + doc.id + ".pdf#page=" + page;
  const unit = useSearchParams().get("unit");
  const pageUnit = unit === "blocks" || unit === "words" ? "&unit=" + unit : "";
  const { boxes, total } =
    wordMode && preview && words
      ? wordBoxes(words, page, token, preview.id)
      : data
        ? pageBoxes(data, passages[active], preview?.id)
        : { boxes: [], total: 0 };
  const source = preview?.name ?? "Ground truth";
  const boxType = wordMode ? (preview ? "word " : "block ") : "";
  const coverage = !boxes.length
    ? "No boxes available"
    : boxes.length < total
      ? boxes.length + " of " + total + " " + boxType + "boxes"
      : boxes.length + " " + boxType + (boxes.length === 1 ? "box" : "boxes");
  return (
    <figure className={s.manuscript} data-source={preview?.id ?? "reference"}>
      <div className={s.overlayLabel} aria-live="polite" aria-atomic="true">
        <span>{source}</span>
        <span>{data === undefined ? "Loading…" : coverage}</span>
      </div>
      <div className={s.original}>
        <a href={pdf} aria-label="Open original PDF in a new tab" target="_blank" rel="noopener noreferrer">
          <img alt={title + ", page " + page} src={api + "/page/" + doc.id + "/" + page + ".webp"} draggable={false} />
        </a>
        <svg
          className={s.boxes}
          data-words={wordMode && !!preview}
          viewBox="0 0 1 1"
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          {boxes.map(({ box: [left, top, right, bottom], active }, i) => (
            <rect
              key={i}
              x={left}
              y={top}
              width={right - left}
              height={bottom - top}
              vectorEffect="non-scaling-stroke"
              data-active={active}
            />
          ))}
        </svg>
        {passages.map(({ box, text }, i) => {
          if (!box) return null;
          const [left, top, right, bottom] = box;
          return (
            <button
              key={i}
              className={s.region}
              aria-label={"Compare " + text.slice(0, 85)}
              aria-pressed={active === i}
              onClick={() => select(i)}
              style={{
                left: left * 100 + "%",
                top: top * 100 + "%",
                width: (right - left) * 100 + "%",
                height: (bottom - top) * 100 + "%",
                zIndex: Math.round(100 * (1 - (right - left) * (bottom - top))),
              }}
            />
          );
        })}
      </div>
      <figcaption>
        <h1 dir="auto">
          <a href={pdf} title="Open original PDF" target="_blank" rel="noopener noreferrer">
            {title}
          </a>
        </h1>
        <p>{doc.source}</p>
        <div className={s.captionLinks}>
          <Link href="/documents">All documents</Link>
          {doc.pages > 1 && (
            <nav className={s.pages} aria-label="Document pages">
              Page
              {Array.from({ length: doc.pages }, (_, i) => (
                <Link
                  key={i}
                  href={"/documents?doc=" + doc.id + "&page=" + (i + 1) + pageUnit}
                  aria-current={page === i + 1 ? "page" : undefined}
                >
                  {i + 1}
                </Link>
              ))}
            </nav>
          )}
        </div>
      </figcaption>
    </figure>
  );
}

const Reading = memo(function Reading({ truth, text }: { truth: string; text?: string }) {
  if (!text) return <span className={s.missing}>{text === undefined ? "No match" : "Empty"}</span>;
  const diff =
    truth !== text && truth.length + text.length < 24000
      ? diffWordsWithSpace(truth, text, { maxEditLength: 300 })
      : undefined;
  return (
    <span dir="auto">
      {diff
        ? diff.map((part, i) =>
            part.removed ? null : part.added ? <mark key={i}>{part.value}</mark> : part.value,
          )
        : text}
    </span>
  );
});

function ReadingsTable({
  doc,
  models,
  passage,
  showScore,
  previewProps,
  reset,
}: {
  doc: Summary;
  models: Model[];
  passage?: Passage;
  showScore: (m: Model, touch: boolean) => void;
  previewProps: PreviewProps;
  reset: () => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const texts = passage ? [passage.text, ...models.map((m) => passage.readings[m.id]?.text ?? "")] : [];
  const stacked = texts.some((t) => t.length > 18 || t.includes("\n"));
  const long = texts.some((t) => t.length > 96 || t.split("\n").length > 3);
  return (
    <div data-stacked={stacked} data-clamp={long && !expanded}>
      {long && (
        <button className={s.expand} aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? "Collapse text" : "Show full text"}
        </button>
      )}
      <div className={s.table}>
        <div className={s.labels} aria-hidden="true">
          <span>
            Model<span className={s.joined}> and reading</span>
          </span>
          <span className={s.separate}>Reading</span>
          <span className={s.numeric}>
            <span className={s.fullLabel}>Block confidence</span>
            <span className={s.shortLabel}>Confidence</span>
          </span>
          <span className={s.numeric}>
            CaRP<span className={s.separate}> score</span>
          </span>
        </div>
        {passage && <GroundTruth text={passage.text} reset={reset} />}
        {models.map((model) => {
          const result = passage?.readings[model.id];
          return (
            <button
              className={s.row}
              key={model.id}
              disabled={doc.scores[model.id] == null}
              onClick={(event) => {
                const touch =
                  event.detail > 0 &&
                  (event.nativeEvent instanceof PointerEvent
                    ? event.nativeEvent.pointerType === "touch"
                    : window.matchMedia("(hover: none)").matches);
                showScore(model, touch);
              }}
              {...previewProps(model)}
            >
              <ModelName model={model} />
              <span className={s.output}>
                {doc.scores[model.id] == null ? "No result" : passage ? <Reading truth={passage.text} text={result?.text} /> : "—"}
              </span>
              <Confidence value={result?.confidence} unit="Block" />
              <span className={s.value}>
                <span className="sr-only">CaRP score </span>
                {doc.scores[model.id]?.toFixed(2) ?? "—"}
              </span>
              <span className="sr-only">Show score breakdown</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

function Grades({
  models,
  doc,
  detail,
  selected,
  select,
  previewProps,
}: {
  models: Model[];
  doc: Summary;
  detail?: Detail | null;
  selected: Model;
  select: (model: Model) => void;
  previewProps: PreviewProps;
}) {
  const parts = detail?.models[selected.id]?.components;
  return (
    <>
      <div className={s.table}>
        <div className={s.labels}>
          <span>Model</span>
          <span>CaRP score out of 100</span>
        </div>
        {models.map((m) => (
          <button
            key={m.id}
            disabled={doc.scores[m.id] == null}
            className={s.row}
            aria-pressed={m.id === selected.id}
            onClick={() => select(m)}
            {...previewProps(m)}
          >
            <ModelName model={m} />
            <span className={s.track}>
              <span style={{ width: (doc.scores[m.id] ?? 0) + "%" }} />
            </span>
            <span className={s.value}>{doc.scores[m.id]?.toFixed(2) ?? "No result"}</span>
          </button>
        ))}
      </div>
      <div className={s.components} aria-live="polite">
        <ModelName model={selected} />
        {parts ? (
          <dl>
            {Object.entries(parts)
              .sort(([a], [b]) => Number(b === "words") - Number(a === "words"))
              .map(([key, value]) => (
                <div key={key}>
                  <dt>{metricName(key)}</dt>
                  <dd>{value.toFixed(2)}</dd>
                </div>
              ))}
          </dl>
        ) : (
          <p>{detail === undefined ? "Loading…" : "Component scores unavailable."}</p>
        )}
      </div>
    </>
  );
}

function Notes({
  doc,
  detail,
  page,
  inspect,
  wordMode,
}: DocumentPage & { detail?: Detail | null; inspect?: () => void; wordMode: boolean }) {
  return (
    <div className={s.notes}>
      <p>
        {parsers.some((model) => doc.scores[model.id] == null) &&
          "This PDF is excluded from aggregate scores because one model did not finish it. "}
        This explorer recomputes links from the released files. A match can use an accepted alternative
        reading. The published confidence estimates use the study’s page-level coordinate checks.
      </p>
      {wordMode ? (
        <dl>
          <dt>Word confidence</dt>
          <dd>
            Select a reference word to compare predictions. Pulse Ultra OCR supplies word scores
            and Pulse Ultra 3 supplies block scores.
          </dd>
          <dt>How to read a match</dt>
          <dd>
            Reference words follow the benchmark’s normalization. Each prediction keeps its original text,
            confidence and result, even when it spans several reference words. “Omitted” means the scorer
            recorded a deletion. “No match” means no alignment was recorded.
          </dd>
          <dt>Bounding boxes</dt>
          <dd>
            Ground truth locates the whole passage. Hover or focus a model to preview its word boxes.
            Select a model to keep them visible or select Ground truth to reset. The stronger outline marks
            the matched word when its position is available on this page.
          </dd>
        </dl>
      ) : (
        <dl>
          <dt>Bounding boxes</dt>
          <dd>
            Hover or focus a provider to see its boxes. On touchscreens, tap a row to preview its
            boxes, tap again for scores or tap Ground truth to return. The stronger outline marks the block
            containing the selected passage when its coordinates are available.
          </dd>
          <dt>Reading</dt>
          <dd>
            Each row shows a one-to-one block match. “No match” also covers split or merged passages.
            Similarity can use an accepted alternative while the display shows the primary reading.
            Underlines mark differences in the displayed text.
          </dd>
          <dt>Block confidence</dt>
          <dd>
            Confidence covers the model’s entire text block. Each model sets its own block boundaries. A dash
            means confidence is unavailable.
          </dd>
          <dt>CaRP score</dt>
          <dd>
            CaRP grades the whole PDF out of 100. Words carry a weight of 12 and each other applicable
            category carries 11. Confidence is evaluated separately.
          </dd>
        </dl>
      )}
      <nav>
        {inspect && (
          <button type="button" aria-haspopup="dialog" onClick={inspect}>
            Inspect full page
          </button>
        )}
        <a href={api + "/pdf/" + doc.id + ".pdf#page=" + page} target="_blank" rel="noopener noreferrer">
          Original PDF
        </a>
      </nav>
      {detail && (
        <details>
          <summary>Source and rights</summary>
          <p>{detail.credit}</p>
          <nav>
            <a href={detail.sourceUrl} target="_blank" rel="noopener noreferrer">
              {doc.source}
            </a>
            {detail.termsUrl && (
              <a href={detail.termsUrl} target="_blank" rel="noopener noreferrer">
                {detail.rights}
              </a>
            )}
          </nav>
        </details>
      )}
    </div>
  );
}

function PageView({ doc, page }: DocumentPage) {
  const detail = useRecord<Detail>(api + "/details/" + doc.id + ".json");
  const data = useRecord<Readings>(api + "/readings/" + doc.id + "/" + page + ".json");
  const passages = useMemo(() => (data ? passagesFor(data) : []), [data]);
  const models = [...parsers].sort((a, b) => (doc.scores[b.id] ?? -1) - (doc.scores[a.id] ?? -1));
  const [index, setIndex] = useState(0);
  const [selected, setSelected] = useState(models[0]);
  const [view, setView] = useState<View>("readings");
  const [inspecting, setInspecting] = useState(false);
  const inspector = useRef<HTMLDialogElement>(null);
  const [preview, setPreview] = useState<Provider>();
  const [pinnedWord, setPinnedWord] = useState<Provider>();
  const [wordIndex, setWordIndex] = useState<number>();
  const unit = useSearchParams().get("unit");
  const words = useRecord<WordPage>(unit === "blocks" ? null : api + "/words/" + doc.id + "/" + page + ".json");
  const wordMode = unit === "words" || (unit !== "blocks" && (words === undefined || !!words?.tokens.length));
  const groups = useMemo(() => (words ? wordGroups(passages, words) : []), [passages, words]);
  const panel = useRef<HTMLElement>(null);
  const spread = useRef<HTMLDivElement>(null);
  const block = passages[index];
  const visible = wordMode ? groups.map((g) => g.passage) : passages;
  const active = wordMode
    ? Math.max(
        0,
        visible.findIndex((p) => p.sourceIndices.reference === block?.sourceIndices.reference),
      )
    : index;
  const passage = visible[active];
  const tokens = groups[active]?.tokens ?? [];
  const currentWord = wordIndex ?? 0;
  const token = tokens[currentWord];
  const locked = wordMode ? pinnedWord : undefined;
  const displayed = locked ?? preview ?? (view === "scores" ? selected : undefined);

  function changeUnit(words: boolean) {
    if (words === wordMode) return;
    setPreview(undefined);
    const url = new URL(window.location.href);
    url.searchParams.set("unit", words ? "words" : "blocks");
    window.history.replaceState(null, "", url);
  }

  const chooseWord = useCallback((i: number) => {
    setPreview(undefined);
    setWordIndex(i);
  }, []);

  function pinWord(model?: Provider) {
    setPreview(undefined);
    setPinnedWord(model);
    if (model && window.matchMedia("(max-width: 680px)").matches)
      spread.current?.scrollIntoView({ block: "start" });
  }

  function inspect() {
    setInspecting(true);
    inspector.current?.showModal();
  }

  function open(next: View) {
    setPreview(undefined);
    setView(next);
    requestAnimationFrame(() => {
      const el = panel.current;
      if (!el) return;
      el.focus({ preventScroll: true });
      if (el.getBoundingClientRect().top < 0 || el.getBoundingClientRect().top > window.innerHeight * 0.6)
        el.scrollIntoView({ block: "start" });
    });
  }

  function choose(i: number) {
    setPreview(undefined);
    setIndex(passages.indexOf(visible[i]));
    setWordIndex(undefined);
    if (view !== "readings") open("readings");
  }

  function endPreview(model: Provider) {
    setPreview((current) => (current?.id === model.id ? undefined : current));
  }

  const previewProps: PreviewProps = (model) => ({
    "data-source": model.id,
    "data-preview": displayed?.id === model.id,
    onPointerMove(event) {
      if (!locked && event.pointerType !== "touch") setPreview(model);
    },
    onPointerLeave(event) {
      if (event.pointerType !== "touch") endPreview(model);
    },
    onFocus(event) {
      if (!locked && event.currentTarget.matches(":focus-visible")) setPreview(model);
    },
    onBlur() {
      endPreview(model);
    },
  });

  return (
    <div className={s.spread} ref={spread}>
      <Manuscript
        doc={doc}
        page={page}
        passages={visible}
        select={choose}
        active={active}
        data={data}
        preview={displayed}
        wordMode={wordMode}
        words={words}
        token={token}
      />
      <section
        className={s.comparison}
        ref={panel}
        aria-label="Provider comparison"
        tabIndex={-1}
        onKeyDown={(e) => {
          if (e.key === "Escape") open("readings");
        }}
      >
        {view === "readings" ? (
          <div className={s.readings}>
            <div className={s.top}>
              <h2 aria-live="polite">
                {passage ? (
                  <>
                    Passage {active + 1} <span>of {visible.length}</span>
                  </>
                ) : data === undefined || (wordMode && words === undefined) ? (
                  "Loading…"
                ) : wordMode ? (
                  "No word alignments"
                ) : (
                  "No page text available"
                )}
              </h2>
              {visible.length > 1 && (
                <div className={s.step}>
                  {active > 0 && <button onClick={() => choose(active - 1)}>Previous</button>}
                  <button onClick={() => choose((active + 1) % visible.length)}>Next passage</button>
                </div>
              )}
            </div>
            <div className={s.controls}>
              <div role="group" aria-label="Comparison level" className={s.level}>
                <button aria-pressed={wordMode} onClick={() => changeUnit(true)}>
                  Words
                </button>
                <button aria-pressed={!wordMode} onClick={() => changeUnit(false)}>
                  Blocks
                </button>
              </div>
              {wordMode && tokens.length > 1 && (
                <div className={s.wordStep}>
                  <button disabled={currentWord === 0} onClick={() => chooseWord(currentWord - 1)}>
                    Previous word
                  </button>
                  <button
                    disabled={currentWord === tokens.length - 1}
                    onClick={() => chooseWord(currentWord + 1)}
                  >
                    Next word
                  </button>
                </div>
              )}
            </div>
            {wordMode ? (
              words && token ? (
                <WordReadings
                  data={words}
                  page={page}
                  tokens={tokens}
                  active={currentWord}
                  choose={chooseWord}
                  pinned={pinnedWord}
                  pin={pinWord}
                  previewProps={previewProps}
                />
              ) : words === null ? (
                <p className={s.unpaired} role="status">
                  Word results are unavailable for this page. Switch to Blocks to compare passages.
                </p>
              ) : null
            ) : data === null ? (
              <p className={s.unpaired} role="status">
                Passage comparisons are unavailable for this page. See the score breakdown for document grades.
              </p>
            ) : (
              <ReadingsTable
                doc={doc}
                models={models}
                passage={passage}
                previewProps={previewProps}
                reset={() => setPreview(undefined)}
                showScore={(model, touch) => {
                  setSelected(model);
                  if (touch && preview?.id !== model.id) {
                    setPreview(model);
                    if (window.matchMedia("(max-width: 680px)").matches)
                      spread.current?.scrollIntoView({ block: "start" });
                  } else open("scores");
                }}
              />
            )}
            {!wordMode && passage && !Object.keys(passage.readings).length && (
              <p className={s.unpaired}>
                No one-to-one match for this passage.{" "}
                <button type="button" aria-haspopup="dialog" onClick={inspect}>
                  Inspect full page
                </button>
              </p>
            )}
            <div className={s.links}>
              {wordMode ? (
                words && (
                  <button aria-haspopup="dialog" onClick={inspect}>
                    Inspect full page
                  </button>
                )
              ) : (
                <button onClick={() => open("scores")}>Score breakdown</button>
              )}
              <button onClick={() => open("about")}>About these results</button>
            </div>
          </div>
        ) : (
          <div className={s.detail}>
            <div className={s.top}>
              <h2>{view === "scores" ? "Document scores" : "About these results"}</h2>
              <button onClick={() => open("readings")}>
                {view === "scores" ? "Compare passages" : "Close"}
              </button>
            </div>
            {view === "scores" ? (
              <Grades
                doc={doc}
                detail={detail}
                models={models}
                selected={selected}
                select={(model) => {
                  setSelected(model);
                  setPreview(undefined);
                }}
                previewProps={previewProps}
              />
            ) : (
              <Notes
                wordMode={wordMode}
                doc={doc}
                detail={detail}
                page={page}
                inspect={wordMode && !words ? undefined : inspect}
              />
            )}
          </div>
        )}
      </section>
      <dialog
        ref={inspector}
        className={s.inspector}
        aria-labelledby="inspector-title"
        onClose={(event) => {
          if (!event.currentTarget.open) setInspecting(false);
        }}
      >
        <div className={s.inspectorHead}>
          <h2 id="inspector-title">{titleOf(doc)}</h2>
          <button type="button" onClick={() => inspector.current?.close()}>
            Close
          </button>
        </div>
        {inspecting && wordMode && words && (
          <WordInspector
            doc={doc}
            page={page}
            data={words}
            token={token}
            initialModel={
              pinnedWord?.id ??
              wordProviders.find((model) => token?.matches[model.id] !== undefined)?.id ??
              "ocr"
            }
          />
        )}
        {inspecting && !wordMode && (
          <PageInspector doc={doc} detail={detail} initialPage={page} initialModel={selected.id} />
        )}
      </dialog>
    </div>
  );
}

export function Reader({ id, page }: { id?: string; page: number }) {
  const index = useRecord<{ documents: Summary[] }>(api + "/index.json");
  const docs = index?.documents ?? [];
  const doc = docs.find((d) => d.id === id);
  const currentPage = doc && page <= doc.pages ? page : 1;
  return (
    <div className={s.wrap}>
      <BenchmarkHeader className={s.header} />
      <Link className={s.home} href="/">
        Back to CaRP
      </Link>
      {doc ? (
        <PageView
          key={doc.id + "/" + currentPage}
          doc={doc}
          page={currentPage}
        />
      ) : docs.length && !id ? (
        <DocumentLibrary documents={docs} />
      ) : docs.length && id ? (
        <div className={s.empty} role="status">
          <h2>Document unavailable</h2>
          <Link href="/documents">Browse all documents</Link>
        </div>
      ) : (
        <div className={s.empty} role="status">
          {index === undefined ? (
            "Loading documents…"
          ) : (
            <>
              <h2>Explore the collection on Hugging Face</h2>
              <p>
                Browse the complete collection of{" "}
                <a href={dataset}>PDFs and annotations</a> or <a href={outputs}>model outputs</a>.
              </p>
              <a href={repository + "/tree/main/site#document-viewer"}>Viewer setup</a>
            </>
          )}
        </div>
      )}
    </div>
  );
}
