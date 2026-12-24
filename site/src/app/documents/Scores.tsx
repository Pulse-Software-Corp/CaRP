import { useRef } from "react";
import { ChartBar, X } from "@phosphor-icons/react";
import { parsers } from "@/data/benchmark";
import { ProviderMark } from "@/components/ProviderMark";
import { metricName, titleOf, type Summary, type Detail } from "./records";
import s from "./Explorer.module.css";

type Props = {
  doc: Summary;
  detail?: Detail | null;
  model: string;
  change: (model: string) => void;
};

export function Scores({ doc, detail, model, change }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const sorted = parsers.filter((p) => doc.scores[p.id] != null).sort((a, b) => doc.scores[b.id] - doc.scores[a.id]);
  const grade = detail?.models[model];
  return (
    <>
      <button
        className={s.score}
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
        title="Compare parsing scores for this PDF"
      >
        <ChartBar size={16} />
        <span>CaRP</span> <b>{doc.scores[model].toFixed(2)}</b>
        <span> / 100</span>
      </button>
      <dialog ref={dialog} className={s.scores} aria-labelledby="scores-title">
        <div className={s.dialogTop}>
          <h2 id="scores-title">Parsing quality</h2>
          <button className="ghost icon" onClick={() => dialog.current?.close()} aria-label="Close scores">
            <X size={18} />
          </button>
        </div>
        <p>{titleOf(doc)}</p>
        <div className={s.ranking}>
          {sorted.map((p) => (
            <button key={p.id} aria-pressed={model === p.id} onClick={() => change(p.id)}>
              <ProviderMark id={p.id} size={17} />
              <span>{p.name}</span>
              <i>
                <i style={{ width: doc.scores[p.id] + "%" }} />
              </i>
              <b>{doc.scores[p.id].toFixed(2)}</b>
            </button>
          ))}
        </div>
        <p>
          The CaRP score grades this PDF out of 100. Words carry a weight of 12 and each other applicable
          category carries 11. Confidence is evaluated separately.
        </p>
        <div className={s.dialogTop}>
          <strong>{parsers.find((p) => p.id === model)?.name}</strong>
        </div>
        {grade ? (
          <section>
            <dl>
              {Object.entries(grade.components).map(([key, num]) => (
                <div key={key}>
                  <dt>{metricName(key)}</dt>
                  <dd className="mono">{num.toFixed(2)}</dd>
                </div>
              ))}
            </dl>
          </section>
        ) : (
          <p>{detail === null ? "Breakdown unavailable." : "Loading…"}</p>
        )}
      </dialog>
    </>
  );
}
