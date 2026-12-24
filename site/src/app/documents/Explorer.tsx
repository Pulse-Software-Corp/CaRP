"use client";

import { useState } from "react";
import { useRecord } from "./useRecord";
import { Dropdown } from "@/components/Dropdown";
import {
  ArrowsInLineVertical,
  ArrowsOutLineVertical,
  CaretLeft,
  CaretRight,
  Info,
  TextAlignLeft,
  FilePdf,
  Minus,
  Plus,
  BoundingBox,
  X,
} from "@phosphor-icons/react";
import { parsers } from "@/data/benchmark";
import {
  api,
  compareRegions,
  titleOf,
  isBlockError,
  type Detail,
  type Summary,
  type Readings,
} from "./records";
import { BlockPair, TextComparison, PageComparison } from "./ReadingPanel";
import { Scores } from "./Scores";
import s from "./Explorer.module.css";

type Props = {
  doc: Summary;
  detail?: Detail | null;
  initialPage: number;
  initialModel: string;
};

export default function PageInspector({ doc, detail, initialPage, initialModel }: Props) {
  const [model, setModel] = useState(initialModel);
  const [typeSize, resize] = useState(19);
  const [expanded, expand] = useState(false);
  const [page, setPage] = useState(initialPage);
  const [zoom, setZoom] = useState(100);
  const [boxes, setBoxes] = useState(true);
  const [text, setText] = useState(false);
  const [selection, setSelection] = useState<number>();
  const readings = useRecord<Readings>(api + "/readings/" + doc.id + "/" + page + ".json");
  const pairs = compareRegions(readings, model);
  const selected = selection != null && pairs[selection] ? selection : undefined;
  const pair = selected === undefined ? undefined : pairs[selected];
  const errors = pairs.flatMap((p, i) => (p.output && isBlockError(p.output) ? [i] : []));
  const nextError = errors.find((i) => i > (selected ?? -1)) ?? errors[0];
  const provider = readings?.[model]?.regions ?? [];
  const truth = readings?.reference.regions ?? [];
  const totalBoxes = provider.filter((r) => r.box).length;
  const modelName = parsers.find((p) => p.id === model)?.name;
  function reveal(index: number, showText = text) {
    requestAnimationFrame(() => {
      const target = showText
        ? document.getElementById("pair-" + index)
        : (document.getElementById("truth-" + index) ?? document.getElementById("output-" + index));
      target?.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "instant" });
    });
  }
  function select(index: number) {
    setSelection(index);
    if (!text) setBoxes(true);
    reveal(index);
  }
  function go(n: number) {
    setPage(n);
    setSelection(undefined);
  }
  function change(id: string) {
    if (model === id) return;
    setModel(id);
    if (!pair?.truth) setSelection(undefined);
    else if (selected !== undefined) reveal(selected);
  }
  function switchMode(value: boolean) {
    setText(value);
    if (!value && selected !== undefined) setBoxes(true);
    if (selected !== undefined) reveal(selected, value);
  }
  function scale(n: number) {
    setZoom(n);
    if (selected !== undefined) reveal(selected);
  }
  return (
    <section
      className={s.explorer}
      data-source={model}
      aria-label="Document comparison"
      style={{ "--reading-size": typeSize + "px" } as React.CSSProperties}
    >
      <div className={s.toolbar}>
        <div className="segmented" role="group" aria-label="Comparison view">
          <button onClick={() => switchMode(false)} aria-pressed={!text}>
            <FilePdf size={16} />
            PDF
          </button>
          <button onClick={() => switchMode(true)} aria-pressed={text}>
            <TextAlignLeft size={16} />
            Text
          </button>
        </div>
        <div className={s.stepper}>
          <button
            className="ghost icon"
            aria-label="Previous page"
            disabled={page === 1}
            onClick={() => go(page - 1)}
          >
            <CaretLeft size={15} />
          </button>
          <span aria-live="polite">
            Page {page} / {doc.pages}
          </span>
          <button
            className="ghost icon"
            aria-label="Next page"
            disabled={page === doc.pages}
            onClick={() => go(page + 1)}
          >
            <CaretRight size={15} />
          </button>
        </div>
        {!text && (
          <>
            <div className={s.stepper}>
              <button
                className="ghost icon"
                disabled={zoom === 50}
                onClick={() => scale(zoom - 25)}
                aria-label="Zoom out"
              >
                <Minus size={14} />
              </button>
              <button className="ghost" title="Fit to width" onClick={() => scale(100)}>
                {zoom}%
              </button>
              <button
                className="ghost icon"
                disabled={zoom >= 300}
                onClick={() => scale(zoom + 25)}
                aria-label="Zoom in"
              >
                <Plus size={14} />
              </button>
            </div>
            <button
              className={"ghost " + s.toggle}
              disabled={!readings}
              aria-pressed={boxes && !!readings}
              onClick={() => setBoxes(!boxes)}
              title="Show bounding boxes"
            >
              <BoundingBox size={17} />
              Boxes
            </button>
          </>
        )}
        {errors.length > 0 && (
          <button
            className={s.errors}
            onClick={() => select(nextError)}
            title="Find the next matched block below 95% similarity"
          >
            {errors.length} {errors.length === 1 ? "error" : "errors"}
          </button>
        )}
      </div>
      <div className={s.headings}>
        <div data-side="truth">
          <strong>Ground truth</strong>
          {readings && <small>{truth.length} regions</small>}
        </div>
        <div data-side="output">
          <Dropdown
            className={s.provider}
            label="Provider"
            value={model}
            onChange={change}
            variant="plain"
            options={parsers.filter((p) => doc.scores[p.id] != null).map((p) => ({
              value: p.id,
              label: p.name,
              provider: p.id,
              detail: doc.scores[p.id].toFixed(2),
            }))}
          />
          <Scores model={model} doc={doc} detail={detail} change={change} />
        </div>
      </div>
      {!text && readings && (!totalBoxes || totalBoxes < provider.length) && (
        <p className={s.warning}>
          {totalBoxes
            ? totalBoxes + " of " + provider.length + " provider boxes available."
            : "No provider boxes available on this page."}{" "}
          <button className="text-link" onClick={() => switchMode(true)}>
            Compare text
          </button>
        </p>
      )}
      {!text && readings === null && (
        <p className={s.warning}>
          Page annotations are unavailable. You can still compare the saved CaRP scores.
        </p>
      )}
      {text ? (
        <TextComparison
          key={page}
          pairs={pairs}
          data={readings}
          model={model}
          selected={selected}
          select={select}
        />
      ) : (
        <PageComparison
          key={page}
          pairs={pairs}
          selected={selected}
          select={select}
          src={api + "/page/" + doc.id + "/" + page + ".webp"}
          boxes={boxes}
          zoom={zoom}
          title={titleOf(doc) + ", page " + page}
        />
      )}
      {!text && pair && selected !== undefined && (
        <div className={s.peek} data-expanded={expanded}>
          <div className={s.peekTitle}>
            <strong>
              <span>Comparison </span>
              {selected + 1} / {pairs.length}
            </strong>
            <button
              className="ghost icon"
              aria-label="Previous block"
              disabled={selected === 0}
              onClick={() => select(selected - 1)}
            >
              <CaretLeft size={14} />
            </button>
            <button
              className="ghost icon"
              aria-label="Next block"
              disabled={selected === pairs.length - 1}
              onClick={() => select(selected + 1)}
            >
              <CaretRight size={14} />
            </button>
            <span
              className={s.info}
              title="Highlights compare the displayed text. Similarity is scored separately on normalized text."
            >
              <Info size={16} />
            </span>
            <div className={s.typeSize}>
              <button
                className="ghost icon"
                disabled={typeSize <= 15}
                onClick={() => resize(typeSize - 2)}
                title="Smaller text"
                aria-label="Smaller text"
              >
                A−
              </button>
              <button
                className="ghost icon"
                disabled={typeSize >= 29}
                onClick={() => resize(typeSize + 2)}
                title="Larger text"
                aria-label="Larger text"
              >
                A+
              </button>
            </div>
            <button
              className="ghost"
              aria-expanded={expanded}
              aria-label={expanded ? "Collapse text comparison" : "Expand text comparison"}
              onClick={() => {
                expand(!expanded);
                reveal(selected);
              }}
            >
              {expanded ? <ArrowsInLineVertical size={17} /> : <ArrowsOutLineVertical size={17} />}
              <span>{expanded ? "Collapse" : "Expand"}</span>
            </button>
            <button
              className="ghost icon"
              aria-label="Close block comparison"
              onClick={() => setSelection(undefined)}
            >
              <X size={16} />
            </button>
          </div>
          <div className={s.pair} key={model + "/" + selected}>
            <BlockPair pair={pair} provider={modelName} />
          </div>
        </div>
      )}
      {(text || !pair) && (
        <div className={s.hint}>
          {text
            ? "Highlights compare displayed text. Similarity uses normalized text. Select a block with a box to locate it in PDF view."
            : readings && boxes
              ? "Select a box to compare text. Red outlines mark matches below 95% similarity."
              : "Scroll and zoom move both pages together."}
        </div>
      )}
    </section>
  );
}
