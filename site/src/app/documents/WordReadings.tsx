import { memo, useLayoutEffect, useRef } from "react";
import { wordProviders } from "@/data/benchmark";
import { Confidence, GroundTruth, ModelName, type PreviewProps, type Provider } from "./ReadingRows";
import { prediction, type WordPage, type WordToken } from "./words";
import s from "./Reader.module.css";

const WordPicker = memo(function WordPicker({
  tokens,
  active,
  choose,
}: {
  tokens: WordToken[];
  active: number;
  choose: (index: number) => void;
}) {
  const strip = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = strip.current!;
    const word = el.children[active] as HTMLElement;
    if (!word) return;
    if (word.offsetTop < el.scrollTop) el.scrollTop = word.offsetTop;
    if (word.offsetTop + word.offsetHeight > el.scrollTop + el.clientHeight)
      el.scrollTop = word.offsetTop + word.offsetHeight - el.clientHeight;
  }, [active, tokens]);

  return (
    <div
      className={s.tokens}
      role="group"
      aria-label="Choose a reference word"
      dir="auto"
      ref={strip}
      onKeyDown={(event) => {
        const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
        if (!step) return;
        event.preventDefault();
        const next = active + step;
        if (!tokens[next]) return;
        choose(next);
        (event.currentTarget.children[next] as HTMLElement).focus({ preventScroll: true });
      }}
    >
      {tokens.map((token, i) => (
        <button
          key={i}
          onClick={() => choose(i)}
          aria-pressed={i === active}
          tabIndex={i === active ? 0 : -1}
        >
          {token.reading && tokens[i - 1]?.reading !== token.reading ? (
            <small>Alternative {token.reading} · </small>
          ) : null}
          {token.text}
        </button>
      ))}
    </div>
  );
});

export function WordReadings({
  data,
  page,
  tokens,
  active,
  choose,
  pinned,
  pin,
  previewProps,
}: {
  data: WordPage;
  page: number;
  tokens: WordToken[];
  active: number;
  choose: (index: number) => void;
  pinned?: Provider;
  pin: (provider?: Provider) => void;
  previewProps: PreviewProps;
}) {
  const token = tokens[active];
  const rows = wordProviders.map((model) => ({ model, word: prediction(data, token, model.id) }));
  const stacked = token.text.length > 18 || rows.some(({ word }) => (word?.text.length ?? 0) > 18);
  return (
    <div className={s.words} data-stacked={stacked}>
      <WordPicker tokens={tokens} active={active} choose={choose} />
      <div className={s.table}>
        <div className={s.labels} aria-hidden="true">
          <span>
            Model<span className={s.joined}> and reading</span>
          </span>
          <span className={s.separate}>Reading</span>
          <span className={s.numeric}>Confidence</span>
          <span className={s.numeric}>Result</span>
        </div>
        <GroundTruth text={token.text} reset={() => pin()} />
        {rows.map(({ model, word }) => (
          <button
            className={s.row}
            key={model.id}
            disabled={!data.providers[model.id]}
            aria-pressed={model.id === pinned?.id}
            onClick={() => pin(model)}
            {...previewProps(model)}
          >
            <ModelName model={model} />
            <span className={s.output} dir="auto">
              {word ? (
                <>
                  {word.text}
                  {word.page !== page && <small> (page {word.page})</small>}
                </>
              ) : (
                <span className={s.missing}>{!data.providers[model.id] ? "No result" : token.omitted.includes(model.id) ? "Omitted" : "No match"}</span>
              )}
            </span>
            <Confidence value={word?.confidence} unit="Word" />
            <span className={s.outcome} data-error={word?.correct === 0}>
              {!word ? "—" : word.correct === 1 ? "Correct" : word.correct === 0 ? "Error" : "Unscored"}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
