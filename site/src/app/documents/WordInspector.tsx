"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { Dropdown } from "@/components/Dropdown";
import { wordProviders } from "@/data/benchmark";
import { api, titleOf, type Summary } from "./records";
import { inspectWord, type WordPage, type WordTarget, type WordToken } from "./words";
import s from "./WordInspector.module.css";

type Props = {
  doc: Summary;
  page: number;
  data: WordPage;
  token?: WordToken;
  initialModel: string;
};

const providerOptions = wordProviders.map(({ id, name }) => ({ value: id, label: name, provider: id }));

export default function WordInspector({ doc, page, data, token, initialModel }: Props) {
  const options = providerOptions.filter((option) => data.providers[option.value]);
  const [model, setModel] = useState(options.some((o) => o.value === initialModel) ? initialModel : "ocr");
  const [target, setTarget] = useState<WordTarget>(token ?? { provider: model, index: 0 });
  const selected = useRef<HTMLButtonElement>(null);
  const predictions = data.providers[model] ?? [];
  const indices = predictions.flatMap((word, i) => (word.page === page ? [i] : []));
  const { source, word, truth, omitted } = inspectWord(data, target, model);
  const position = source === undefined ? -1 : indices.indexOf(source);

  function reveal() {
    selected.current?.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "instant" });
  }
  useLayoutEffect(reveal, [model, source]);

  function selectWord(index: number) {
    setTarget({ provider: model, index });
  }

  return (
    <section className={s.inspector} data-source={model} aria-label="Word inspection">
      <div className={s.toolbar}>
        <Dropdown
          className={s.provider}
          variant="plain"
          label="Word provider"
          options={options}
          value={model}
          onChange={setModel}
        />
        <div className={s.steps}>
          <span>
            {position >= 0 ? `Word ${position + 1} of ${indices.length}` : `${indices.length} words`}
          </span>
          <button disabled={position <= 0} onClick={() => selectWord(indices[position - 1])}>
            Previous
          </button>
          <button disabled={position + 1 >= indices.length} onClick={() => selectWord(indices[position + 1])}>
            {position < 0 ? "First word" : "Next word"}
          </button>
        </div>
      </div>
      <div className={s.viewport}>
        <div className={s.sheet}>
          <img
            src={api + "/page/" + doc.id + "/" + page + ".webp"}
            alt={titleOf(doc) + ", page " + page}
            draggable={false}
            onLoad={reveal}
          />
          {indices.map((index, i) => {
            const { box, text } = predictions[index];
            if (!box) return null;
            const [left, top, right, bottom] = box;
            return (
              <button
                key={index}
                ref={source === index ? selected : undefined}
                className={s.word}
                aria-label={`Word ${i + 1}, ${text}`}
                aria-pressed={source === index}
                tabIndex={source === index ? 0 : -1}
                onClick={() => selectWord(index)}
                style={{
                  left: left * 100 + "%",
                  top: top * 100 + "%",
                  width: (right - left) * 100 + "%",
                  height: (bottom - top) * 100 + "%",
                }}
              />
            );
          })}
        </div>
      </div>
      <div className={s.results} aria-live="polite" aria-atomic="true">
        <dl>
          <div>
            <dt>Ground truth</dt>
            <dd dir="auto">{truth.length ? truth.map((t) => t.text).join(" ") : "No match on this page"}</dd>
          </div>
          <div>
            <dt>Reading</dt>
            <dd dir="auto">{word?.text ?? (omitted ? "Omitted" : "No match")}</dd>
          </div>
          <div>
            <dt>Word confidence</dt>
            <dd className={s.number}>
              {word?.confidence == null ? "—" : (100 * word.confidence).toFixed(2) + "%"}
            </dd>
          </div>
          <div>
            <dt>Outcome</dt>
            <dd>{!word ? "—" : word.correct == null ? "Unscored" : word.correct ? "Correct" : "Error"}</dd>
          </div>
        </dl>
        {word && word.page !== page ? (
          <p>This reading comes from page {word.page}.</p>
        ) : word && !word.box ? (
          <p>No box available for this word. Use the word controls above to browse the readings.</p>
        ) : null}
      </div>
    </section>
  );
}
