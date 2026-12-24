import type { Passage } from "./passages";
import type { Region } from "./records";

export type WordPrediction = {
  text: string;
  confidence: number | null;
  correct: 0 | 1 | null;
  box: Region["box"];
  page: number;
};

export type WordToken = {
  region: number;
  index: number;
  reading?: number;
  text: string;
  matches: Record<string, number | undefined>;
  omitted: string[];
};

export type WordPage = {
  tokens: WordToken[];
  providers: Record<string, WordPrediction[]>;
};

export type WordGroup = { passage: Passage; tokens: WordToken[] };

export type WordTarget = WordToken | { provider: string; index: number };

export function inspectWord(page: WordPage, target: WordTarget, model: string) {
  const reference = "provider" in target
    ? page.tokens.find((token) => token.matches[target.provider] === target.index)
    : target;
  const source = "provider" in target && target.provider === model ? target.index : reference?.matches[model];
  const truth = source !== undefined
    ? page.tokens.filter((token) => token.matches[model] === source)
    : reference ? [reference] : [];
  const word = source === undefined ? undefined : page.providers[model]?.[source];
  return { source, truth, word, omitted: reference?.omitted.includes(model) ?? false };
}

export function wordGroups(passages: Passage[], page: WordPage): WordGroup[] {
  const byRegion = new Map<number, WordToken[]>();
  for (const token of page.tokens) {
    const group = byRegion.get(token.region);
    if (group) group.push(token);
    else byRegion.set(token.region, [token]);
  }
  return passages.flatMap((passage) => {
    if (passage.sourceIndices.reference === undefined) return [];
    const tokens = byRegion.get(passage.sourceIndices.reference);
    return tokens ? [{ passage, tokens }] : [];
  });
}

export function prediction(page: WordPage, token: WordToken, id: string) {
  const index = token.matches[id];
  return index === undefined ? undefined : page.providers[id]?.[index];
}

export function wordBoxes(page: WordPage, number: number, token: WordToken | undefined, id: string) {
  const active = token?.matches[id];
  const words = page.providers[id] ?? [];
  const boxes: { box: NonNullable<Region["box"]>; active: boolean }[] = [];
  let total = 0;
  for (const [i, word] of words.entries()) {
    if (word.page !== number) continue;
    total++;
    if (word.box) boxes.push({ box: word.box, active: active === i });
  }
  return { boxes, total };
}
