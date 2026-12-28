import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { CurrencyDollar } from "@phosphor-icons/react";
import { ProviderMark } from "@/components/ProviderMark";
import { maxCostPerPage, type Model } from "./data";
import { parserKey, ribbonColor } from "./figureSeries";

const dollar = <CurrencyDollar weight="bold" viewBox="50 10 156 236" width="0.6em" height="0.91em" />;

function CostScale({ cost }: { cost: number }) {
  const signs = 5;
  const filled = signs * (cost / maxCostPerPage);
  return (
    <span className="ca-cost-scale" aria-hidden="true">
      {Array.from({ length: signs }, (_, i) => {
        const fraction = Math.max(0, Math.min(1, filled - i));
        return (
          <span key={i}>
            {dollar}
            {fraction > 0 && (
              <span style={{ clipPath: `inset(0 ${100 * (1 - fraction)}% 0 0)` }}>{dollar}</span>
            )}
          </span>
        );
      })}
    </span>
  );
}

type Position = { left: number; right: number };

function useRanks(target: Position[]) {
  const [ranks, setRanks] = useState(target);
  const current = useRef(target);

  useLayoutEffect(() => {
    const from = current.current;
    if (from === target) return;
    const start = performance.now();
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let handle: number;
    function frame(now: number) {
      const t = reduced.matches ? 1 : Math.min(1, Math.max(0, (now - start) / 510));
      const ease = t * t * (3 - 2 * t);
      current.current =
        t === 1
          ? target
          : target.map(({ left, right }, i) => ({
              left: from[i].left + (left - from[i].left) * ease,
              right: from[i].right + (right - from[i].right) * ease,
            }));
      setRanks(current.current);
      if (t < 1) handle = requestAnimationFrame(frame);
    }
    handle = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(handle);
  }, [target]);

  return ranks;
}

const round = (n: number) => Math.round(n * 100) / 100;

function ribbon({ left, right }: Position, width: number, row: number) {
  const thickness = Math.max(12, Math.min(row * 0.38, width * 0.105, 32));
  const count = Math.max(5, Math.round(thickness / 2.12));
  function path(offset: number) {
    const y1 = round((left + 0.5) * row + offset * thickness);
    const y2 = round((right + 0.5) * row + offset * thickness);
    const dx = offset * 0.048 * Math.sign(right - left);
    const bend = round(width * (0.406 + dx));
    return `M0 ${y1}C${bend} ${y1} ${round(width * (0.594 + dx))} ${y2} ${width} ${y2}`;
  }
  return {
    middle: path(0),
    stripes: Array.from({ length: count + 1 }, (_, line) => path(line / count - 0.5)).join(""),
    stroke: round((thickness / count) * 0.555),
    edge: thickness + 4,
    hit: Math.min(row, thickness + 12),
  };
}

type Props = {
  models: readonly Model[];
  order: number[];
  compact: boolean;
  quality: string;
  metric: string;
  values: { left: string; right: string }[];
  active: number | null;
  selected: number | null;
  onHover: (index: number | null) => void;
  onSelect: (index: number) => void;
};

export function Ribbons({
  models,
  order,
  compact,
  quality,
  metric,
  values,
  active,
  selected,
  onHover,
  onSelect,
}: Props) {
  const plot = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useLayoutEffect(() => {
    const element = plot.current!;
    const observer = new ResizeObserver(() => {
      setSize({ width: element.clientWidth, height: element.clientHeight });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const byQuality = useMemo(
    () => models.map((_, i) => i).sort((a, b) => models[b].quality - models[a].quality),
    [models],
  );
  const target = useMemo(
    () => models.map((_, i) => ({ left: byQuality.indexOf(i), right: order.indexOf(i) })),
    [models, byQuality, order],
  );
  const ranks = useRanks(target);
  const paths = useMemo(
    () => ranks.map((rank) => ribbon(rank, size.width, size.height / models.length)),
    [ranks, size, models.length],
  );

  const layers = models.map((_, i) => i).reverse();

  function handlers(i: number) {
    return {
      onPointerMove: (event: PointerEvent) => {
        if (event.pointerType !== "touch" && (event.movementX || event.movementY)) onHover(i);
      },
      onPointerLeave: () => onHover(null),
      onClick: () => onSelect(i),
    };
  }

  function labels(side: "left" | "right") {
    const indices = side === "left" ? byQuality : order;
    return (
      <div className={side === "left" ? "ca-labels ca-l" : "ca-labels ca-r"}>
        {indices.map((i) => {
          const model = models[i];
          const value = values[i][side];
          const cost = model.costPerPage == null ? null : "$" + model.costPerPage.toFixed(4);
          const costLabel = cost ? cost + " per page" : "cost per page unavailable";
          const score = side === "left" ? quality + " " + value : metric + " " + value + ", " + costLabel;
          return (
            <button
              type="button"
              key={model.id}
              data-parser={parserKey(model.id)}
              className={active === i ? "ca-item ca-active" : "ca-item"}
              style={{
                top: `${(ranks[i][side] / models.length) * 100}%`,
                height: `${100 / models.length}%`,
              }}
              aria-label={`${model.name}, ${score}. Trace model`}
              aria-pressed={selected === i}
              onFocus={(event) => {
                if (event.currentTarget.matches(":focus-visible")) onHover(i);
              }}
              onBlur={() => onHover(null)}
              {...handlers(i)}
            >
              <span className="ca-name">
                <span className="ca-emblem">
                  <ProviderMark id={model.id} />
                </span>
                <span className="ca-label">{compact ? model.short : model.name}</span>
              </span>
              <span className="ca-value">{value}</span>
              {side === "right" && (
                <span className="ca-cost">
                  {active === i || model.costPerPage == null ? cost ?? "—" : <CostScale cost={model.costPerPage} />}
                </span>
              )}
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div className="ca-chart" role="group" aria-label="Compare the models" data-trace={active !== null}>
      {labels("left")}
      <div className="ca-plot" ref={plot}>
        <svg aria-hidden="true" focusable="false" fill="none">
          {layers.map((i) => (
            <g key={i} style={{ opacity: active === null || active === i ? 1 : 0.19 }}>
              <path stroke="var(--ground)" strokeWidth={paths[i].edge} d={paths[i].middle} />
              <path stroke={ribbonColor(models[i].id)} strokeWidth={paths[i].stroke} d={paths[i].stripes} />
            </g>
          ))}
          {layers.map((i) => (
            <path
              key={i}
              className="ca-trace"
              stroke="transparent"
              strokeWidth={paths[i].hit}
              d={paths[i].middle}
              {...handlers(i)}
            />
          ))}
        </svg>
      </div>
      {labels("right")}
    </div>
  );
}
