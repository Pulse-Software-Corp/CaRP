export type Summary = {
  id: string;
  title: string;
  filename: string;
  source: string;
  cohort: string;
  pages: number;
  scores: Record<string, number>;
};
export type Parts = Record<string, number>;
export type Grade = { score: number; components: Parts };
export type Detail = Summary & {
  models: Record<string, Grade>;
  sourceUrl: string;
  credit: string;
  rights: string;
  termsUrl: string;
};
export type Region = {
  text: string;
  kind: string;
  box: [number, number, number, number] | null;
  uncertain?: boolean;
  confidence?: number;
  referenceIndex?: number;
  similarity?: number;
};
export type Readings = Record<string, { regions: Region[]; markdown?: string }>;

export const api = "/collection";
export function documentLocation({ doc, page }: Record<string, string | string[] | undefined>) {
  return {
    id: typeof doc === "string" ? doc : undefined,
    page: typeof page === "string" && /^[1-5]$/.test(page) ? Number(page) : 1,
  };
}
export const isBlockError = (r: Region) => r.similarity != null && r.similarity < 0.95;
export const titleOf = (s: Summary) => s.title || s.filename;

const names: Record<string, string> = {
  words: "Words",
  numbers: "Numbers",
  paragraphs: "Paragraphs",
  tables: "Tables",
  layout: "Layout",
  structure: "Structure",
  text_styles: "Text styles",
  formulas: "Formulas",
  checkboxes: "Checkboxes",
};
export const metricName = (key: string) => names[key] || key;

export type Pair = { truth?: Region; output?: Region };

export function compareRegions(data: Readings | null | undefined, model: string) {
  const truth = data?.reference.regions ?? [];
  const outputs = data?.[model]?.regions ?? [];
  const rows: Pair[] = truth.map((r) => ({ truth: r }));
  for (const output of outputs) {
    if (output.referenceIndex === undefined) rows.push({ output });
    else rows[output.referenceIndex].output = output;
  }
  return rows;
}
