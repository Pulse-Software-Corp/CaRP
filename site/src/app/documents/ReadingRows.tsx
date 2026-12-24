import type { ButtonHTMLAttributes } from "react";
import { ProviderMark } from "@/components/ProviderMark";
import s from "./Reader.module.css";

export type Provider = { id: string; name: string };
export type PreviewProps = (model: Provider) => ButtonHTMLAttributes<HTMLButtonElement> & {
  "data-source": string;
  "data-preview": boolean;
};

export function ModelName({ model }: { model: Provider }) {
  return (
    <span className={s.model}>
      <ProviderMark id={model.id} />
      <span>{model.name}</span>
    </span>
  );
}

export function GroundTruth({ text, reset }: { text: string; reset: () => void }) {
  return (
    <button
      type="button"
      className={s.row + " " + s.truth}
      onClick={reset}
      aria-label={"Ground truth, " + text + ". Show reference boxes"}
    >
      <span className={s.model}>
        <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.35">
          <path d="M2 7V3h4m8 0h4v4m0 6v4h-4M6 17H2v-4" />
          <path d="M5.5 10h9" />
        </svg>
        Ground truth
      </span>
      <span className={s.output} dir="auto">
        {text}
      </span>
      <span className={s.value}>—</span>
      <span className={s.value}>—</span>
    </button>
  );
}

export function Confidence({ value, unit }: { value?: number | null; unit: "Block" | "Word" }) {
  return (
    <span className={s.value}>
      <span className="sr-only">{unit} confidence </span>
      {value != null ? (value * 100).toFixed(2) + "%" : <span aria-label="Unavailable">—</span>}
    </span>
  );
}
