import { useId, useEffect, useMemo, useRef, useState, type MouseEvent, type PointerEvent } from "react";
import { ProviderMark } from "@/components/ProviderMark";
import type { CalibrationData, Model, Series, Point } from "./data";
import { calibrationBucket, stepPaths } from "./figureSeries";
import { createSweepGesture } from "./sweepGesture";

const colors = ["#0E7BC9", "#27394B", "#176671", "#718AA1", "#746994", "#995935"];
const dashes = ["", "", "9 3 2 3", "6 3", "2 3", "12 3 3 3"];
const symbols = ["circle", "triangle", "square", "diamond", "hexagon", "pentagon"] as const;
const round = (n: number) => Math.round(n * 100) / 100;
const pct = (n: number, places = 0) => n.toFixed(places) + "%";
const fmt = (n: number) => n.toLocaleString("en-US");

type Mark = {
  x: number;
  y: number;
  r: number;
  symbol: (typeof symbols)[number];
  color: string;
  hollow?: boolean;
};
function Marker({ x, y, r, symbol, color, hollow }: Mark) {
  const style = {
    fill: hollow ? "var(--ground)" : color,
    stroke: hollow ? color : "var(--ground)",
    strokeWidth: hollow ? 1.5 : 1,
  };
  if (symbol === "circle") return <circle cx={x} cy={y} r={r} {...style} />;
  const sides = symbol === "triangle" ? 3 : symbol === "hexagon" ? 6 : symbol === "pentagon" ? 5 : 4;
  const points = Array.from({ length: sides }, (_, i) => {
    const angle = (i * 2 * Math.PI) / sides - Math.PI / 2 + (symbol === "square" ? Math.PI / 4 : 0);
    return round(x + 1.17 * r * Math.cos(angle)) + "," + round(y + 1.17 * r * Math.sin(angle));
  });
  return <polygon points={points.join(" ")} {...style} />;
}

export function LegendKey({ index }: { index: number }) {
  return (
    <svg className="ca-line" viewBox="0 0 32 16" aria-hidden="true">
      <line
        x2="32"
        y1="8"
        y2="8"
        strokeWidth={2}
        stroke={colors[index]}
        strokeDasharray={dashes[index] || "none"}
      />
      <Marker x={16} y={8} r={4.6} symbol={symbols[index]} color={colors[index]} />
    </svg>
  );
}

export function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    const element = ref.current!;
    const observer = new ResizeObserver(() => {
      const { clientWidth: width, clientHeight: height } = element;
      setSize((prev) => (width === prev.width && height === prev.height ? prev : { width, height }));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, size] as const;
}

type Plot = "calibration" | "auroc" | "pass" | "error" | "missed";

function useScales(plot: Plot, width: number, height: number, paperWidth: number, range = 1) {
  return useMemo(() => {
    const minX = plot === "error" || plot === "missed" ? 0.8 : 0;
    const minY = plot === "pass" ? range : 0;
    const maxY = plot === "error" ? range : 1;
    const margin = Math.max(11, Math.min(15, paperWidth * 0.0093));
    const left = margin * 3.18,
      right = width - margin * 1.54,
      top = margin * 0.88,
      bottom = height - margin * 2.2;
    const X = (x: number) => round(left + ((x - minX) / (1 - minX)) * (right - left));
    const Y = (y: number) => round(bottom - ((y - minY) / (maxY - minY)) * (bottom - top));
    const ticks = plot === "error" || (plot === "pass" && minY > 0) ? 5 : 4;
    const xs = Array.from({ length: 5 }, (_, i) => minX + ((1 - minX) * i) / 4);
    const ys = Array.from({ length: ticks + 1 }, (_, i) => minY + ((maxY - minY) * i) / ticks);
    return { plot, margin, left, right, top, bottom, X, Y, xs, ys };
  }, [plot, width, height, paperWidth, range]);
}
function Axes({ plot, margin, left, right, top, bottom, X, Y, xs, ys }: ReturnType<typeof useScales>) {
  return (
    <>
      <g stroke="var(--hair)" strokeWidth={0.8}>
        {ys.map((y, i) => (
          <line key={y} x1={left} x2={right} y1={Y(y)} y2={Y(y)} strokeDasharray={i ? "2 3" : undefined} />
        ))}
        {xs.map((x) => (
          <line key={x} x1={X(x)} x2={X(x)} y1={bottom} y2={bottom + 4} stroke="#91A6B6" />
        ))}
        <line x1={left} y1={top} x2={left} y2={bottom} />
      </g>
      {ys.map((y) => (
        <text key={y} x={left - 0.61 * margin} y={Y(y) + margin * 0.35} textAnchor="end">
          {plot === "auroc" ? y : pct(y * 100)}
        </text>
      ))}
      {xs.map((x) => (
        <text key={x} x={X(x)} y={bottom + 1.76 * margin} textAnchor="middle">
          {pct(x * 100)}
        </text>
      ))}
      {plot === "calibration" && (
        <line
          x1={left}
          y1={bottom}
          x2={right}
          y2={top}
          stroke="#869AAA"
          strokeWidth={1.15}
          strokeDasharray="2 3"
        />
      )}
      {plot === "auroc" && (
        <line
          x1={left}
          y1={Y(0.5)}
          x2={right}
          y2={Y(0.5)}
          stroke="#8A9EAD"
          strokeWidth={1.2}
          strokeDasharray="6 5"
        />
      )}
    </>
  );
}

const cohorts = ["challenge", "control"] as const;

export function CalibrationPlot({
  model,
  paperWidth,
  calibration,
}: {
  model: Model;
  paperWidth: number;
  calibration: CalibrationData;
}) {
  const [ref, { width, height }] = useSize<HTMLDivElement>();
  const axes = useScales("calibration", width, height, paperWidth);
  const { X, Y } = axes;
  const source = calibration.providers[model.id as keyof typeof calibration.providers];
  const [bucket, setBucket] = useState<number | null>(null);
  const visible = bucket !== null;
  function dismiss() {
    setBucket(null);
  }
  useEffect(() => {
    const field = ref.current;
    if (!visible || !field) return;
    function dismissOutside(event: Event) {
      if (event.target instanceof Node && !field?.contains(event.target)) dismiss();
    }
    document.addEventListener("pointerdown", dismissOutside, true);
    document.addEventListener("pointerover", dismissOutside, true);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside, true);
      document.removeEventListener("pointerover", dismissOutside, true);
    };
  }, [ref, visible]);

  const groups = cohorts.map((key) => {
    const { count, bins, ece } = source[key];
    const control = key === "control";
    let last = -2,
      path = "";
    const points = bins.map((b) => {
      const x = X(b.meanConfidence / 100),
        y = Y(b.agreement / 100);
      if (b.documents > 1) {
        path += (b.index === last + 1 ? "L" : "M") + x + " " + y;
        last = b.index;
      } else last = -2;
      const values = pct(b.meanConfidence, 1) + " confidence, " + pct(b.agreement, 1) + " accuracy";
      const words = fmt(b.count) + (b.count === 1 ? " word" : " words");
      return { x, y, b, control, values, words, r: 2.55 + 3.95 * Math.sqrt(b.count / count) };
    });
    return { key, ece, color: control ? "#173952" : colors[0], control, points, path };
  });
  const points = groups.flatMap((g) => g.points.map((point) => ({ ...point, color: g.color })));
  const description = groups
    .map(
      (g) =>
        g.key +
        " ECE " +
        g.ece.toFixed(2) +
        " percentage points. " +
        g.points.map((p) => p.values + ", " + p.words).join(". "),
    )
    .join(". ");
  function hover(event: PointerEvent<HTMLDivElement>) {
    if (event.pointerType !== "touch") inspect(event);
  }
  function inspect(event: MouseEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    setBucket(calibrationBucket(points, axes, px, py));
  }
  const entries = groups.map((group) => group.points.find(({ b }) => b.index === bucket));
  return (
    <div className="ca-panel">
      <div className="ca-fig-top">
        <h3 className="ca-brand">
          <span className="ca-emblem">
            <ProviderMark id={model.id} />
          </span>
          {model.name}
        </h3>
        <div className="ca-ece">
          ECE (pp)
          {groups.map(({ key, control, ece }) => (
            <span key={key}>
              <i className={control ? "ca-diamond" : "ca-circle"} />
              {ece.toFixed(2)}
            </span>
          ))}
        </div>
      </div>
      <div
        ref={ref}
        className="ca-field"
        onClick={inspect}
        onPointerEnter={hover}
        onPointerMove={hover}
        onPointerDown={hover}
        onPointerLeave={(event) => {
          if (event.pointerType !== "touch") dismiss();
        }}
      >
        <svg role="img" aria-label={model.name + ". " + description}>
          {width > 0 && (
            <>
              <Axes {...axes} />
              {bucket !== null && (
                <rect
                  x={X(bucket / 10)}
                  y={axes.top}
                  width={X((bucket + 1) / 10) - X(bucket / 10)}
                  height={axes.bottom - axes.top}
                  fill={colors[0]}
                  fillOpacity={0.14}
                  pointerEvents="none"
                />
              )}
              {groups.map(({ key, color, points, path, control }) => (
                <g key={key} stroke={color} fill="none">
                  {points.map(
                    ({ b, x }) =>
                      b.lo != null &&
                      b.hi != null && (
                        <path
                          key={b.index}
                          opacity={control ? 0.45 : 0.52}
                          strokeWidth={0.9}
                          d={`M${x} ${Y(b.lo / 100)}V${Y(b.hi / 100)}M${x - 2.4} ${Y(b.lo / 100)}h4.8M${x - 2.4} ${Y(b.hi / 100)}h4.8`}
                        />
                      ),
                  )}
                  <path
                    d={path}
                    strokeWidth={1.65}
                    strokeDasharray={control ? "4 3" : undefined}
                    strokeLinejoin="round"
                  />
                </g>
              ))}
              {points
                .slice()
                .reverse()
                .map(({ x, y, r, color, control, b }) => (
                  <Marker
                    key={String(control) + b.index}
                    x={x}
                    y={y}
                    r={r}
                    symbol={control ? "diamond" : "circle"}
                    color={b.documents === 1 ? "#B36625" : color}
                    hollow={control || b.documents === 1}
                  />
                ))}
            </>
          )}
        </svg>
        {bucket !== null && (
          <div className="ca-bin-info" style={bucket < 5 ? { right: 0 } : { left: 0 }}>
            <strong>{bucket * 10}–{(bucket + 1) * 10}% confidence</strong>
            {entries.some(Boolean) ? (
              <table>
                <thead>
                  <tr><td /><th scope="col">Challenge</th><th scope="col">Control</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Words</th>
                    {entries.map((p, i) => <td key={cohorts[i]}>{fmt(p?.b.count ?? 0)}</td>)}
                  </tr>
                  <tr>
                    <th scope="row">Mean confidence</th>
                    {entries.map((p, i) => <td key={cohorts[i]}>{p ? pct(p.b.meanConfidence, 1) : "—"}</td>)}
                  </tr>
                  <tr>
                    <th scope="row">Accuracy</th>
                    {entries.map((p, i) => <td key={cohorts[i]}>{p ? pct(p.b.agreement, 1) : "—"}</td>)}
                  </tr>
                  <tr>
                    <th scope="row">95% interval</th>
                    {entries.map((p, i) => (
                      <td key={cohorts[i]}>
                        {!p ? "—" : p.b.lo == null || p.b.hi == null
                          ? "1 PDF"
                          : pct(p.b.lo, 1) + "–" + pct(p.b.hi, 1)}
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            ) : (
              <div>No words in this range</div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

type SweepProps = {
  paperWidth: number;
  title: string;
  name: string;
  similarity: boolean;
  side: "left" | "right";
  data: Series[];
  rows: Point[];
  cutoff: number;
  onChange: (v: number) => void;
  highlighted: number[];
};

export function SweepPlot({
  paperWidth,
  title,
  name,
  similarity,
  side,
  data,
  rows,
  cutoff,
  onChange,
  highlighted,
}: SweepProps) {
  const [ref, { width, height }] = useSize<HTMLDivElement>();
  const left = side === "left";
  const plot = similarity ? (left ? "auroc" : "pass") : left ? "error" : "missed";
  const [full, showFull] = useState(false);
  const clipId = useId();
  const detail = plot === "pass" ? 0.5 : plot === "error" ? 0.1 : 1;
  const outside = useMemo(() => data.some((series) => series.points.some((point) => {
    const stat = point[side];
    if (plot === "pass") return (stat.lo ?? stat.value ?? 1) < detail;
    return plot === "error" && (stat.hi ?? stat.value ?? 0) > detail;
  })), [data, detail, plot, side]);
  const range = full ? (plot === "pass" ? 0 : 1) : detail;
  const axes = useScales(plot, width, height, paperWidth, range);
  const { X, Y } = axes;
  const paths = useMemo(
    () => (width ? data.map((s) => stepPaths(s.points, side, X, Y)) : []),
    [width, data, side, X, Y],
  );
  const shouldUpdate = useRef(createSweepGesture());
  function handlePointer(e: PointerEvent<HTMLDivElement>) {
    if (!shouldUpdate.current(e)) return;
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    const x = Math.min(1, Math.max(0, (px - axes.left) / (axes.right - axes.left)));
    onChange(similarity ? Math.round(100 * x) : Math.round(800 + 200 * x) / 10);
  }
  const muted = (i: number) => highlighted.length > 0 && !highlighted.includes(i);
  const points = rows
    .map((p, i) => ({ i, value: p[side].value }))
    .sort((a, b) => Number(muted(b.i)) - Number(muted(a.i)));
  return (
    <div className="ca-panel">
      <div className="ca-fig-top">
        <h3 className="ca-brand">{title}</h3>
        {detail !== 1 && (
          <button
            type="button"
            className="ca-scale"
            aria-label={"Full vertical range for " + title.toLowerCase()}
            aria-pressed={full}
            onClick={() => showFull(!full)}
          >
            {full ? (plot === "pass" ? "Show " + pct(detail * 100) + "–100%" : "Show 0–" + pct(detail * 100)) : "Show 0–100%"}
          </button>
        )}
      </div>
      <div
        className="ca-field"
        ref={ref}
        onPointerDown={(e) => {
          if (!e.isPrimary) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          handlePointer(e);
        }}
        onPointerMove={handlePointer}
        onPointerUp={handlePointer}
        onPointerCancel={handlePointer}
        onLostPointerCapture={handlePointer}
      >
        <svg
          role="img"
          aria-label={
            title + (detail !== 1 && !full ? ", detail view. Use Show 0–100% for the full range" : "") + " by " + name.toLowerCase() + ". Read the values for the selected threshold in the table."
          }
        >
          {width > 0 && (
            <>
              <Axes {...axes} />
              <defs>
                <clipPath id={clipId}>
                  <rect x={axes.left - 1} y={axes.top - 1}
                    width={axes.right - axes.left + 2} height={axes.bottom - axes.top + 2} />
                </clipPath>
              </defs>
              <g clipPath={"url(#" + clipId + ")"}>
              {paths.map(({ band }, i) => (
                <path
                  key={data[i].id}
                  d={band}
                  fill={colors[i]}
                  fillOpacity={highlighted.includes(i) ? 0.155 : muted(i) ? 0.009 : 0.077}
                />
              ))}
              {paths.map(({ line }, i) => (
                <path
                  key={data[i].id}
                  d={line}
                  fill="none"
                  stroke={colors[i]}
                  strokeWidth={highlighted.includes(i) ? 2.4 : 1.85}
                  strokeDasharray={dashes[i] || "none"}
                  strokeLinejoin="round"
                  opacity={muted(i) ? 0.14 : 1}
                />
              ))}
              <line
                x1={X(cutoff)}
                x2={X(cutoff)}
                y1={axes.top}
                y2={axes.bottom}
                stroke="var(--dim)"
                strokeWidth={1.05}
                strokeDasharray="3 3"
              />
              </g>
              {points.map(
                ({ i, value }) =>
                  value != null && (plot === "pass" ? value >= range : value <= range) && (
                    <g key={data[i].id} opacity={muted(i) ? 0.18 : 1}>
                      <Marker x={X(cutoff)} y={Y(value)} r={4.2} symbol={symbols[i]} color={colors[i]} />
                    </g>
                  ),
              )}
            </>
          )}
        </svg>
      </div>
      {outside && !full && (
        <p className="ca-scale-note">
          {plot === "pass" ? "Values below " + pct(detail * 100) : "Values above " + pct(detail * 100)} appear in the full view and table.
        </p>
      )}
    </div>
  );
}
