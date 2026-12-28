import results from "../../data/results.json" with { type: "json" };

export type Unit = "words" | "blocks";
export type Metric = "auroc" | "ece" | "hce";

const shortNames: Record<string, string> = {
  claude: "Claude",
  gpt: "GPT-6.2",
  deepseek: "DeepSeek",
  kimi: "Kimi",
  nemotron: "Nemotron",
  ocr: "Ultra OCR",
  pulse: "Ultra 3",
};

export const attemptedPages = 644;
export const pulsePricePerPage = 0.015;
const costPerPageUSD: Record<string, number> = {
  ocr: pulsePricePerPage,
  pulse: pulsePricePerPage,
  claude: 204.1309 / attemptedPages,
  gpt: 71.4295 / attemptedPages,
  deepseek: 7.872167 / attemptedPages,
  kimi: 119.498922 / attemptedPages,
  nemotron: 8.740157 / attemptedPages,
};

const prices = Object.values(costPerPageUSD);
export const minCostPerPage = Math.min(...prices);
export const maxCostPerPage = Math.max(...prices);

type Provider = (typeof results.wordProviders)[number] | (typeof results.blockProviders)[number];

function score(provider: Provider) {
  const { id, name } = provider;
  const stats = "words" in provider ? provider.words : provider.block;
  const { auroc, lo, hi, count, returned, coverage, ece } = stats;
  const { error: hce, errorShare: missed, retained } = stats.thresholds["0.95"];
  const kept = Math.round((retained / 100) * count);
  return {
    id,
    name,
    short: shortNames[id] ?? name,
    costPerPage: costPerPageUSD[id] ?? null,
    quality: "agreement" in stats ? stats.agreement : stats.similarity,
    count,
    returned,
    coverage,
    auroc,
    lo,
    hi,
    ece,
    hce,
    missed,
    retained,
    kept,
    wrong: Math.round((hce / 100) * kept),
  };
}

export type Model = ReturnType<typeof score>;
const blockOrder = results.wordProviders.map(({ id }) => (id === "ocr" ? "pulse" : id));
export const models = {
  words: results.wordProviders.map(score),
  blocks: results.blockProviders.map(score).sort((a, b) => blockOrder.indexOf(a.id) - blockOrder.indexOf(b.id)),
};

export type Interval = {
  value: number | null;
  lo: number | null;
  hi: number | null;
};
export type Point = {
  x: number;
  retained?: number;
  left: Interval;
  right: Interval;
};
export type Series = {
  id: string;
  name: string;
  short: string;
  count?: number;
  points: Point[];
};

export async function loadCalibration() {
  const { default: calibration } = await import("../../data/calibration.json", { with: { type: "json" } });
  return calibration;
}
export type CalibrationData = Awaited<ReturnType<typeof loadCalibration>>;

type CutoffRow = {
  cutoff: number;
  retained: number;
  error: number | null;
  errorLo: number | null;
  errorHi: number | null;
  missed: number | null;
  missedLo: number | null;
  missedHi: number | null;
};

function cutoffs(level: Unit, data: Record<string, CutoffRow[]>): Series[] {
  return models[level].map(({ id, name, short, count }) => ({
    id,
    name,
    short,
    count,
    points: data[id].map((row) => ({
      x: row.cutoff,
      retained: row.retained,
      left: { value: row.error, lo: row.errorLo, hi: row.errorHi },
      right: { value: row.missed, lo: row.missedLo, hi: row.missedHi },
    })),
  }));
}

export async function loadSeries() {
  const { default: curves } = await import("../../data/curves.json", { with: { type: "json" } });
  const similarity: Series[] = models.blocks.map(
    ({ id, name, short }) => ({
      id,
      name,
      short,
      points: curves.thresholds[id as keyof typeof curves.thresholds].map((row) => ({
        x: row.threshold,
        left: { value: row.auroc, lo: row.aurocLo, hi: row.aurocHi },
        right: { value: row.pass, lo: row.passLo, hi: row.passHi },
      })),
    }),
  );

  return {
    similarity,
    words: cutoffs("words", curves.cutoffs.word),
    blocks: cutoffs("blocks", curves.cutoffs.block),
  };
}
