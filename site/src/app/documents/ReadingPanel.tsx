import { useRef, type ReactNode } from "react";
import { diffWordsWithSpace } from "diff";
import { isBlockError, type Region, type Readings, type Pair } from "./records";
import s from "./Explorer.module.css";

const pct = (n: number) => (100 * n).toFixed(2) + "%";

function TableText({ text }: { text: string }) {
  return (
    <span role="table" aria-label="Extracted table" className={s.tableText}>
      {text.split("\n").map((row, i) => (
        <span key={i} role="row">
          {row.split("\t").map((cell, j) => (
            <span key={j} role="cell">
              {cell}
            </span>
          ))}
        </span>
      ))}
    </span>
  );
}

function hasCells(region: Region) {
  return region.kind.toLowerCase().includes("table") && region.text.includes("\t");
}

function TextBlock({
  region,
  children,
  side,
  label,
}: {
  region?: Region;
  children?: ReactNode;
  side: "truth" | "output";
  label?: string;
}) {
  return (
    <span className={s.block} data-side={side}>
      {region ? (
        <>
          <span className={s.meta}>
            <strong>{label ?? region.kind.replace(/[-_]/g, " ")}</strong>
            {region.uncertain && <span>Excluded from confidence scoring</span>}
            {!region.box && <span>No box available</span>}
            {region.confidence != null && (
              <span>
                Confidence <b>{pct(region.confidence)}</b>
              </span>
            )}
            {region.similarity != null && (
              <span data-error={isBlockError(region)}>
                Similarity <b>{pct(region.similarity)}</b>
              </span>
            )}
          </span>
          <span className={s.excerpt} dir="auto">
            {hasCells(region) ? (
              <TableText text={region.text} />
            ) : region.text ? (
              (children ?? region.text)
            ) : (
              <em>Empty text</em>
            )}
          </span>
        </>
      ) : (
        <>
          <span className={s.meta}>
            <strong>{label}</strong>
          </span>
          <em>No one-to-one match</em>
        </>
      )}
    </span>
  );
}

export function BlockPair({ pair, provider }: { pair: Pair; provider?: string }) {
  const { truth, output } = pair;
  const changes =
    truth &&
    output &&
    !hasCells(truth) &&
    !hasCells(output) &&
    truth.text !== output.text &&
    truth.text.length + output.text.length < 24000
      ? diffWordsWithSpace(truth.text, output.text, { maxEditLength: 300 })
      : undefined;
  return (
    <>
      <TextBlock region={truth} side="truth" label={provider ? "Ground truth" : undefined}>
        {changes?.map((c, i) => (c.added ? null : c.removed ? <mark key={i}>{c.value}</mark> : c.value))}
      </TextBlock>
      <TextBlock region={output} side="output" label={provider}>
        {changes?.map((c, i) => (c.removed ? null : c.added ? <mark key={i}>{c.value}</mark> : c.value))}
      </TextBlock>
    </>
  );
}

type Props = { pairs: Pair[]; selected?: number; select: (i: number) => void };
export function TextComparison({
  pairs,
  selected,
  select,
  data,
  model,
}: { data?: Readings | null; model: string } & Props) {
  if (!data) return <p className={s.empty}>{data === null ? "No page text available." : "Loading text…"}</p>;
  if (!data[model]) return <p className={s.empty}>No result for this document.</p>;
  if (!pairs.some((p) => p.truth && p.output))
    return (
      <div className={s.unaligned}>
        <p>No one-to-one matches on this page. Each column follows its own reading order.</p>
        {(["reference", model] as const).map((id, index) => (
          <div className="scroll" key={id}>
            {data[id].regions.length ? (
              data[id].regions.map((r, i) => {
                const row = index ? data.reference.regions.length + i : i;
                return (
                  <button
                    key={row}
                    id={"pair-" + row}
                    aria-pressed={selected === row}
                    className={s.unpaired}
                    onClick={() => select(row)}
                  >
                    <TextBlock region={r} side={index ? "output" : "truth"} />
                  </button>
                );
              })
            ) : (
              <p className={s.excerpt}>{data[id].markdown || "No extracted text."}</p>
            )}
          </div>
        ))}
      </div>
    );
  return (
    <div className={"scroll " + s.texts}>
      {pairs.map((pair, i) => (
        <button
          className={s.pair}
          key={i}
          id={"pair-" + i}
          aria-pressed={selected === i}
          onClick={() => select(i)}
        >
          <BlockPair pair={pair} />
        </button>
      ))}
    </div>
  );
}

export function PageComparison({
  pairs,
  selected,
  select,
  src,
  boxes,
  zoom,
  title,
}: Props & { src: string; boxes: boolean; zoom: number; title: string }) {
  const pages = useRef<Array<HTMLDivElement | null>>([]);
  function sync(index: number) {
    const pane = pages.current[index],
      other = pages.current[1 - index];
    if (!pane || !other) return;
    if (other.scrollTop !== pane.scrollTop) other.scrollTop = pane.scrollTop;
    if (other.scrollLeft !== pane.scrollLeft) other.scrollLeft = pane.scrollLeft;
  }
  return (
    <div className={s.canvases}>
      {(["truth", "output"] as const).map((side, index) => (
        <div
          key={side}
          className={"scroll " + s.canvas}
          data-side={side}
          onScroll={() => sync(index)}
          ref={(el) => {
            pages.current[index] = el;
          }}
        >
          <div className={s.sheet} style={{ width: zoom + "%" }}>
            <img
              src={src}
              alt={(index ? "Provider" : "Ground truth") + ", " + title}
              draggable={false}
              onLoad={(event) => {
                if (side === "output" && selected !== undefined && pairs[selected]?.truth?.box) return;
                event.currentTarget.parentElement
                  ?.querySelector('[aria-pressed="true"]')
                  ?.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "instant" });
              }}
            />
            {boxes &&
              pairs.map((pair, i) => {
                const r = pair[side];
                if (!r?.box) return null;
                const [l, t, right, b] = r.box;
                return (
                  <button
                    type="button"
                    key={i}
                    id={side + "-" + i}
                    className={s.region}
                    aria-label={(index ? "Provider" : "Ground truth") + " " + r.kind + " " + (i + 1)}
                    aria-pressed={selected === i}
                    data-error={side === "output" && isBlockError(r)}
                    style={{
                      left: l * 100 + "%",
                      top: t * 100 + "%",
                      width: (right - l) * 100 + "%",
                      height: (b - t) * 100 + "%",
                      zIndex: Math.round(100 * (1 - (right - l) * (b - t))),
                    }}
                    onClick={() => select(i)}
                  />
                );
              })}
          </div>
        </div>
      ))}
    </div>
  );
}
