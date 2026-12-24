import type { Readings, Region } from "./records";

export type Passage = {
  text: string;
  box: Region["box"];
  readings: Record<string, Region | undefined>;
  sourceIndices: Record<string, number | undefined>;
};

export function pageBoxes(data: Readings, passage: Passage | undefined, provider = "reference") {
  const regions = data[provider]?.regions ?? [];
  const selected = passage?.sourceIndices[provider];
  const boxes = regions.flatMap(({ box }, index) => (box ? [{ box, active: index === selected }] : []));
  return { boxes, total: regions.length };
}

function preference(passage: Passage) {
  const matched = Object.values(passage.readings).filter((r) => r !== undefined);
  if (!matched.length) return 0;
  const concise = passage.text.length >= 4 && [passage, ...matched].every((r) => r.text.length <= 64);
  const disagreement = matched.some((r) => r.similarity != null && r.similarity < 0.95);
  return matched.length + (concise ? 2 : 0) + Number(disagreement);
}

export function passagesFor(data: Readings): Passage[] {
  const blocks: Passage[] = data.reference.regions.map(({ text, box }, reference) => ({
    text,
    box,
    readings: {},
    sourceIndices: { reference },
  }));
  for (const [model, output] of Object.entries(data)) {
    if (model === "reference") continue;
    for (const [source, region] of output.regions.entries()) {
      const index = region.referenceIndex;
      if (index === undefined || !blocks[index]) continue;
      blocks[index].readings[model] = region;
      blocks[index].sourceIndices[model] = source;
    }
  }
  const passages = blocks.filter((p) => p.text.trim());
  const priorities = passages.map(preference);
  const first = priorities.indexOf(Math.max(...priorities));
  return first > 0 ? [...passages.slice(first), ...passages.slice(0, first)] : passages;
}
