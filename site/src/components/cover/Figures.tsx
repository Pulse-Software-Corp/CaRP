import { useState, useEffect, useLayoutEffect, useRef, type CSSProperties, type RefObject } from "react";
import { ProviderMark } from "@/components/ProviderMark";
import { comparison as corpus } from "@/data/benchmark";
import {
  models,
  loadSeries,
  loadCalibration,
  type CalibrationData,
  type Interval,
  type Unit,
  type Series,
} from "./data";
import { CalibrationPlot, LegendKey, SweepPlot, useSize } from "./FigurePlots";
import { at, bestFirst, parserKey, rankRows, toggleParser, type Ranking } from "./figureSeries";

type Figure = 2 | 3 | 4;
type Props = {
  figure: Figure;
  level: Unit;
  onFigure: (figure: Figure) => void;
  onLevel: (level: Unit) => void;
  onBack: () => void;
};
const tabs = [
  [2, "Calibration", "Does confidence match word accuracy?"],
  [3, "Block threshold", "What counts as a correct block?"],
  [4, "Confidence cutoff", "How many errors pass the cutoff?"],
] as const;

function useFigureData<T>(ref: RefObject<HTMLElement | null>, active: boolean, load: () => Promise<T>) {
  const [data, setData] = useState<T>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const section = ref.current;
    if (!active || !section || data || failed) return;
    let cancelled = false;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting || cancelled) return;
        observer.disconnect();
        load().then(
          (value) => {
            if (!cancelled) setData(value);
          },
          () => {
            if (!cancelled) setFailed(true);
          },
        );
      },
      { rootMargin: "200px 0px" },
    );
    observer.observe(section);
    return () => {
      cancelled = true;
      observer.disconnect();
    };
  }, [active, data, failed, load, ref]);

  const fallback = failed ? (
    <p role="alert">
      Couldn’t load this figure.{" "}
      <button type="button" className="text-link" onClick={() => setFailed(false)}>
        Try again
      </button>
    </p>
  ) : (
    <p role="status">Loading figure…</p>
  );
  return { data, fallback };
}

function Calibration({ width, calibration }: { width: number; calibration: CalibrationData }) {
  return (
    <figure>
      <div className="ca-fig-body">
        <div className="ca-cal-label" aria-hidden="true">
          Word accuracy
        </div>
        <div className="ca-panels">
          {models.words.map((model) => (
            <CalibrationPlot
              key={model.id}
              model={model}
              paperWidth={width}
              calibration={calibration}
            />
          ))}
        </div>
        <div className="ca-cal-axis">Mean reported word confidence</div>
      </div>
    </figure>
  );
}

const percent = (value: number) => (value * 100).toFixed(2) + "%";
const auroc = (value: number) => value.toFixed(3);
function interval({ lo, hi }: Interval, format: typeof percent) {
  return lo == null || hi == null ? null : format(lo) + "–" + format(hi);
}
function Reading({ stat, format = percent }: { stat: Interval; format?: typeof percent }) {
  const ci = interval(stat, format);
  return (
    <td>
      {stat.value == null ? "—" : format(stat.value)}
      {ci && <small>{ci}</small>}
    </td>
  );
}

type SweepProps = {
  data: Series[];
  width: number;
  similarity: boolean;
  level: Unit;
  position: number;
  onChange: (value: number) => void;
};
function useRowMotion(order: string) {
  const body = useRef<HTMLTableSectionElement>(null);
  const offsets = useRef(new Map<HTMLTableRowElement, number>());
  useLayoutEffect(() => {
    if (!body.current) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const next = new Map(Array.from(body.current.rows, (row) => [row, row.offsetTop]));
    for (const [row, top] of next) {
      const previous = offsets.current.get(row);
      if (previous == null || reduce) continue;
      const transform = getComputedStyle(row).transform;
      const shift = transform === "none" ? 0 : new DOMMatrixReadOnly(transform).m42;
      row.getAnimations().forEach((animation) => animation.cancel());
      const delta = previous + shift - top;
      if (delta) {
        row.animate([{ transform: "translateY(" + delta + "px)" }, { transform: "translateY(0)" }], {
          duration: 220,
          easing: "ease-out",
        });
      }
    }
    offsets.current = next;
  }, [order]);
  return body;
}

function Sweep({ data, width, similarity, level, position, onChange }: SweepProps) {
  const [selected, select] = useState<string[]>([]);
  const [hover, preview] = useState(-1);
  const pinned = data.flatMap(({ id }, i) => (selected.includes(parserKey(id)) ? [i] : []));
  const highlighted = hover < 0 || pinned.length === 2 ? pinned : [hover];
  const cutoff = Math.round(position * 10) / 1000;
  const rows = data.map((s) => at(s.points, cutoff));
  const name = similarity ? "Minimum character similarity" : "Confidence cutoff";
  const titles = similarity
    ? ["Error detection · AUROC", "Block pass rate"]
    : ["Error rate among retained " + level, "Share of all errors missed"];
  const [rank, setRank] = useState<Ranking>(similarity ? "AUROC" : "Error rate");
  const order = rankRows(data, rows, rank);
  const body = useRowMotion(order.map((i) => data[i].id).join(","));
  const headings: Ranking[] = similarity
    ? ["AUROC", "Block pass rate"]
    : ["Retained", "Error rate", "Errors missed"];
  const min = similarity ? 0 : 80;
  const css = { "--pct": percent((position - min) / (100 - min)) } as CSSProperties;
  return (
    <figure>
      <div className="ca-fig-body">
        <div className="ca-panels">
          {(["left", "right"] as const).map((side, i) => (
            <SweepPlot
              key={side}
              paperWidth={width}
              title={titles[i]}
              name={name}
              similarity={similarity}
              side={side}
              data={data}
              rows={rows}
              cutoff={cutoff}
              onChange={onChange}
              highlighted={highlighted}
            />
          ))}
        </div>
      </div>
      <div className="ca-threshold">
        <label>
          <span className="ca-range-name">{name}</span> <output>{position}%</output>
          <input
            type="range"
            aria-label={name}
            aria-valuetext={position + "%"}
            min={min}
            max={100}
            step={similarity ? 1 : 0.1}
            style={css}
            value={position}
            onChange={(e) => onChange(e.currentTarget.valueAsNumber)}
          />
        </label>
        <button type="button" className="ca-reset" disabled={position === 95} onClick={() => onChange(95)}>
          Reset to 95%
        </button>
      </div>
      <div className="ca-fig-readings">
        <table>
          <thead>
            <tr>
              <th scope="col">Parser</th>
              {headings.map((h) => {
                const active = rank === h;
                const direction = bestFirst[h];
                const hint = direction === "ascending" ? "Lowest first" : "Highest first";
                return (
                  <th key={h} scope="col" aria-sort={active ? direction : undefined}>
                    <button type="button" title={hint} aria-label={h + ", " + hint} onClick={() => setRank(h)}>
                      {h === "Errors missed" && width <= 500 ? "Missed" : h}
                      <span aria-hidden="true">{direction === "ascending" ? "↑" : "↓"}</span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody ref={body}>
            {order.map((i) => {
              const model = data[i];
              const row = rows[i];
              return (
                <tr
                  key={model.id}
                  data-soft={highlighted.length && !highlighted.includes(i) ? "yes" : "no"}
                  onPointerMove={(e) => {
                    if (e.pointerType !== "touch") preview(i);
                  }}
                  onPointerLeave={() => preview(-1)}
                >
                  <td>
                    <button
                      type="button"
                      aria-label={"Highlight " + model.name}
                      aria-pressed={pinned.includes(i)}
                      onClick={() => {
                        select((current) => toggleParser(current, model.id, !similarity));
                        preview(-1);
                      }}
                    >
                      <LegendKey index={i} />
                      <span className="ca-emblem">
                        <ProviderMark id={model.id} />
                      </span>
                      <span className="ca-key-name">{width <= 690 ? model.short : model.name}</span>
                    </button>
                  </td>
                  {!similarity && <td>{percent(row.retained! / model.count!)}</td>}
                  <Reading stat={row.left} format={similarity ? auroc : percent} />
                  <Reading stat={row.right} />
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </figure>
  );
}

export function Figures({ figure, level, onFigure, onLevel, onBack }: Props) {
  const [ref, { width }] = useSize<HTMLElement>();
  const calibration = useFigureData(ref, figure === 2, loadCalibration);
  const curves = useFigureData(ref, figure !== 2, loadSeries);
  const [positions, setPositions] = useState({ 3: 95, 4: 95 });

  useEffect(() => {
    const { hash, pathname } = window.location;
    if (hash === "#method" || (!hash && pathname === "/methodology")) {
      document.getElementById("method")?.scrollIntoView({ behavior: "instant" });
    }
  }, [calibration.data]);

  return (
    <section
      ref={ref}
      className="ca-research"
      aria-label="Figures from the CaRP paper"
      data-figure={figure}
      onKeyDown={(e) => {
        if (e.key === "Escape") {
          e.stopPropagation();
          onBack();
        }
      }}
    >
      <div className="ca-fig-tabs" role="group" aria-label="Paper figures">
        {tabs.map(([id, label]) => (
          <button key={id} type="button" aria-pressed={figure === id} onClick={() => onFigure(id)}>
            {label}
          </button>
        ))}
      </div>
      <div className="ca-fig-title">
        <h2>{tabs[figure - 2][2]}</h2>
        {figure === 2 && (
          <div className="ca-cohorts">
            <span>
              <i className="ca-circle" />
              Challenge <small>{corpus.challenge} PDFs</small>
            </span>
            <span>
              <i className="ca-diamond" />
              Control <small>{corpus.control} PDFs</small>
            </span>
          </div>
        )}
        {figure === 4 && (
          <div className="ca-fig-level" role="group" aria-label="Confidence cutoff unit">
            <button type="button" aria-pressed={level === "words"} onClick={() => onLevel("words")}>
              Words
            </button>
            <button type="button" aria-pressed={level === "blocks"} onClick={() => onLevel("blocks")}>
              Blocks
            </button>
          </div>
        )}
      </div>
      {figure === 2 ? (
        calibration.data ? (
          <Calibration width={width} calibration={calibration.data} />
        ) : (
          calibration.fallback
        )
      ) : curves.data ? (
        <Sweep
          data={figure === 3 ? curves.data.similarity : curves.data[level]}
          key={figure}
          width={width}
          similarity={figure === 3}
          level={level}
          position={positions[figure]}
          onChange={(value) => setPositions((old) => ({ ...old, [figure]: value }))}
        />
      ) : (
        curves.fallback
      )}
    </section>
  );
}
