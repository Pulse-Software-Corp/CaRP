import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { Info } from "@phosphor-icons/react";
import { ProviderMark } from "@/components/ProviderMark";
import { parsers } from "@/data/benchmark";
import {
  attemptedPages,
  minCostPerPage,
  maxCostPerPage,
  models,
  pulsePricePerPage,
  type Unit,
  type Metric,
  type Model,
} from "./data";
import { Ribbons } from "./Ribbons";

const metrics = [
  ["auroc", "AUROC"],
  ["ece", "ECE"],
  ["hce", "High-confidence errors"],
] as const;
const metricName = { auroc: "AUROC", ece: "Expected calibration error", hce: "High-confidence error rate" };
const pct = (n: number, precision = 2) => n.toFixed(precision) + "%";
const fmt = (n: number) => n.toLocaleString("en-US");

function CostHeader() {
  const [open, setOpen] = useState(false);
  return (
    <div className="ca-cost-head">
      <button
        type="button"
        aria-label="How we calculate cost per page in USD"
        aria-expanded={open}
        onClick={(event) => {
          event.currentTarget.focus({ preventScroll: true });
          setOpen(!open);
        }}
        onBlur={() => setOpen(false)}
        onKeyDown={(event) => {
          if (open && event.key === "Escape") {
            event.stopPropagation();
            setOpen(false);
          }
        }}
      >
        Cost <Info aria-hidden="true" />
      </button>
      <span>USD/page</span>
      {open && (
        <div className="ca-cost-note">
          One sign represents ${minCostPerPage.toFixed(4)} per page and five represent ${maxCostPerPage.toFixed(4)}.
          Prices in between scale linearly. Select a provider to see its price.
          <p>
            Pulse quotes {pulsePricePerPage * 100}¢ per page for both Ultra OCR and Ultra 3.
            For the five language models, we divide each run’s cost, including retries and failures,
            by {attemptedPages} attempted pages. GPT and Claude costs are estimates based on token usage.
          </p>
        </div>
      )}
    </div>
  );
}

function metricValue(model: Model, metric: Metric) {
  if (metric === "auroc") return model.auroc.toFixed(3);
  if (metric === "ece") return model.ece.toFixed(2) + " pp";
  return pct(model.hce);
}

function caption(unit: Unit, metric: Metric, table: boolean, narrow: boolean, model?: Model) {
  const words = unit === "words";
  if (table && !model) {
    const explanation = narrow
      ? "Errors show the share wrong at ≥95% confidence. Select a parser for coverage and retention."
      : "At ≥95% confidence, errors are a share of retained predictions. “Missed” uses all errors as the denominator. AUROC includes 95% intervals.";
    return explanation;
  }
  if (!model) {
    if (metric === "hce")
      return "Select a parser to see what share of all errors would escape review.";
    if (metric === "ece")
      return words
        ? "Each confidence range contributes in proportion to its word count."
        : "We compare confidence with mean character similarity in each confidence range.";
    return words
      ? "An AUROC of 0.5 is chance. Ties count for half. Select a parser to see its coverage."
      : "A block passes at 95% character similarity or higher. Select a parser to see its coverage.";
  }

  let summary;
  if (table) {
    const quality = words ? pct(model.quality) + " accuracy" : pct(model.quality, 3) + " similarity";
    summary = `${quality} · ${pct(model.coverage)} scored · ${pct(model.retained)} retained · ${pct(model.missed)} of errors missed.`;
  } else if (metric === "hce") {
    summary = `${fmt(model.wrong)} errors in ${fmt(model.kept)} retained ${unit} · ${pct(model.missed)} of all errors missed.`;
  } else {
    summary = `${fmt(model.count)} of ${fmt(model.returned)} ${unit} scored (${pct(model.coverage)}).`;
  }
  return (
    <>
      <strong>{model.name}</strong> · {summary}
    </>
  );
}

function CompactName({ name }: { name: string }) {
  const [brand, version] = name.split(/[ -](.*)/);
  return (
    <span>
      {brand}
      <small>{version}</small>
    </span>
  );
}

function DocumentGrades() {
  return (
    <div className="ca-all">
      <table className="ca-grades" aria-label="Document grades">
        <thead>
          <tr>
            <th scope="col">Parser</th>
            <th scope="col" aria-sort="descending">
              Mean grade / 100
            </th>
          </tr>
        </thead>
        <tbody>
          {parsers.map(({ id, name, parseQuality }) => (
            <tr key={id}>
              <td>
                <span className="ca-brand">
                  <span className="ca-emblem">
                    <ProviderMark id={id} />
                  </span>
                  {name}
                </span>
              </td>
              <td>
                <div className="ca-grade">
                  <span aria-hidden="true">
                    <span style={{ width: parseQuality + "%" }} />
                  </span>
                  {parseQuality.toFixed(2)}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export type RankingView = "ribbons" | "table" | "documents";
type Props = {
  view: RankingView;
  onView: (view: RankingView) => void;
  unit: Unit;
  metric: Metric;
  onUnit: (unit: Unit) => void;
  onMetric: (metric: Metric) => void;
};

export function Rankings({ view, unit, metric, onView, onUnit, onMetric }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  const [width, setWidth] = useState(1000);
  const table = view !== "ribbons";
  const documents = view === "documents";
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [detail, setDetail] = useState<number | null>(null);
  const active = table ? detail : (hover ?? selected);
  const compact = width <= 1100;
  const words = unit === "words";
  const quality = words ? "Word accuracy" : "Block similarity";
  const explanation = words
    ? compact
      ? "Exact matches"
      : "Share matching the reference"
    : compact
      ? "Mean similarity"
      : "Mean character similarity";
  const definition = {
    auroc: "Error detection",
    ece: compact ? "Calibration error" : "Expected calibration error",
    hce: compact ? "Errors at ≥95%" : "Error rate at ≥95% confidence",
  };
  const rows = models[unit];
  const order = useMemo(() => {
    const direction = metric === "auroc" ? -1 : 1;
    return rows.map((_, i) => i).sort((a, b) => direction * (rows[a][metric] - rows[b][metric]));
  }, [rows, metric]);
  const values = rows.map((model) => ({
    left: pct(model.quality, words ? 2 : 3),
    right: metricValue(model, metric),
  }));

  useLayoutEffect(() => {
    const page = root.current!.closest(".ca-page")!;
    const observer = new ResizeObserver(() => setWidth(page.clientWidth));
    observer.observe(page);
    return () => observer.disconnect();
  }, []);

  function showView(next: RankingView) {
    onView(next);
    setDetail(null);
    setHover(null);
  }

  return (
    <div
      ref={root}
      className="ca-compare"
      data-metric={documents ? undefined : metric}
      data-table={table}
      onKeyDown={(e) => {
        if (e.key !== "Escape") return;
        if (table) {
          showView("ribbons");
          toggle.current?.focus({ preventScroll: true });
        } else {
          setSelected(null);
          setHover(null);
        }
      }}
    >
      <div className="ca-head">
        {!table && (
          <div className="ca-left">
            <div className="ca-quality">{quality}</div>
            <span className="ca-explain">{explanation}</span>
          </div>
        )}
        <div className="ca-modes" role="group" aria-label="Scoring unit">
          {(["words", "blocks"] as const).map((key) => (
            <button
              type="button"
              key={key}
              className={`ca-${key}`}
              aria-pressed={!documents && unit === key}
              onClick={() => {
                showView(table ? "table" : "ribbons");
                onUnit(key);
              }}
            >
              {key === "words" ? "Words" : "Blocks"}
            </button>
          ))}
          {table && (
            <button type="button" aria-pressed={documents} onClick={() => showView("documents")}>
              Documents
            </button>
          )}
        </div>
        {!documents && (
          <div className="ca-right">
            <div className="ca-metrics" role="group" aria-label="Confidence metric">
              {metrics.map(([key, label]) => (
                <button
                  type="button"
                  key={key}
                  data-key={key}
                  aria-pressed={metric === key}
                  onClick={() => {
                    setHover(null);
                    onMetric(key);
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <span className="ca-definition">{definition[metric]}</span>
            <span className="ca-direction">
              {metric === "auroc" ? "Higher is better" : "Lower is better"}
            </span>
          </div>
        )}
        {!table && <CostHeader />}
      </div>

      {documents ? (
        <DocumentGrades />
      ) : table ? (
        <div className="ca-all">
          <table aria-label={words ? "All word scores" : "All block scores"}>
            <thead>
              <tr>
                <th scope="col">Parser</th>
                <th className="ca-quality-short" scope="col">
                  {words ? "Accuracy" : "Similarity"}
                </th>
                <th scope="col" aria-sort={metric === "auroc" ? "descending" : undefined}>
                  AUROC
                </th>
                <th
                  scope="col"
                  aria-label="ECE in percentage points"
                  aria-sort={metric === "ece" ? "ascending" : undefined}
                >
                  ECE <span>(pp)</span>
                </th>
                <th
                  scope="col"
                  aria-label="High-confidence errors"
                  aria-sort={metric === "hce" ? "ascending" : undefined}
                >
                  <span>High-confidence </span>Errors
                </th>
                <th scope="col">Retained</th>
                <th scope="col">Missed</th>
                <th scope="col">Coverage</th>
              </tr>
            </thead>
            <tbody>
              {order.map((i) => {
                const m = rows[i];
                return (
                  <tr key={m.id}>
                    <td>
                      <button
                        type="button"
                        className="ca-drill"
                        aria-label={`${m.name} coverage and retention`}
                        aria-pressed={detail === i}
                        onClick={() => setDetail(detail === i ? null : i)}
                      >
                        <span className="ca-brand">
                          <span className="ca-emblem">
                            <ProviderMark id={m.id} />
                          </span>
                          {compact ? <CompactName name={m.name} /> : <span>{m.name}</span>}
                        </span>
                      </button>
                    </td>
                    <td>{values[i].left}</td>
                    <td>
                      {m.auroc.toFixed(3)}
                      <small className="ca-interval">
                        {m.lo.toFixed(3)}–{m.hi.toFixed(3)}
                      </small>
                    </td>
                    <td>{m.ece.toFixed(4)}</td>
                    <td>{pct(m.hce)}</td>
                    <td>{pct(m.retained)}</td>
                    <td>{pct(m.missed)}</td>
                    <td>{pct(m.coverage)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <Ribbons
          key={rows.length}
          models={rows}
          order={order}
          compact={compact}
          quality={quality}
          metric={metricName[metric]}
          values={values}
          active={active}
          selected={selected}
          onHover={setHover}
          onSelect={(i) => {
            setSelected(selected === i ? null : i);
            setHover(null);
          }}
        />
      )}
      <div className="ca-notes">
        <div className="ca-blurb" aria-live="polite">
          {documents
            ? "Each PDF counts equally. Confidence scores are evaluated separately."
            : caption(unit, metric, table, width <= 745, active === null ? undefined : rows[active])}
        </div>
        <button
          ref={toggle}
          type="button"
          className="ca-table-button"
          aria-pressed={table}
          onClick={() => showView(table ? "ribbons" : "table")}
        >
          {table ? "Ribbons" : "All scores"}
        </button>
      </div>
    </div>
  );
}
