import assert from "node:assert/strict";
import test from "node:test";
import { inspectWord, prediction, wordBoxes, wordGroups } from "../src/app/documents/words.ts";

const box = [0.1, 0.2, 0.3, 0.4];
const token = (region, index, text, matches = {}) => ({ region, index, text, matches, omitted: [] });
const passage = (reference) => ({ sourceIndices: { reference } });

test("switching providers never substitutes the first prediction for an unmatched word", () => {
  const extra = { text: "extra", page: 1, confidence: 0.8, box };
  const first = { text: "first", page: 1, confidence: 0.99, box };
  const page = {
    tokens: [token(0, 0, "first", { gpt: 0, ocr: 0 })],
    providers: { gpt: [first, extra], ocr: [first] },
  };
  const target = { provider: "gpt", index: 1 };
  assert.deepEqual(inspectWord(page, target, "ocr"), {
    source: undefined, word: undefined, truth: [], omitted: false,
  });
  assert.equal(inspectWord(page, target, "gpt").word, extra);
});

test("switching providers follows a shared reference through different indices and omissions", () => {
  const reference = { ...token(1, 0, "name", { gpt: 1, ocr: 0 }), omitted: ["claude"] };
  const page = { tokens: [reference], providers: { ocr: [{ text: "name" }] } };
  const target = { provider: "gpt", index: 1 };
  assert.equal(inspectWord(page, target, "ocr").word, page.providers.ocr[0]);
  assert.deepEqual(inspectWord(page, target, "claude"), {
    source: undefined, word: undefined, truth: [reference], omitted: true,
  });
});

test("word comparisons preserve original region and token indices through sorting and gaps", () => {
  const tokens = [token(1, 0, "same"), token(1, 2, "same"), token(2, 0, "end")];
  const passages = [passage(2), passage(0), passage(1)];
  assert.deepEqual(wordGroups(passages, { tokens }), [
    { passage: passages[0], tokens: [tokens[2]] },
    { passage: passages[2], tokens: tokens.slice(0, 2) },
  ]);
});

test("a native word spanning several tokens retains its own confidence, including zero", () => {
  const joined = { text: "ab", page: 1, confidence: 0, correct: 0, box };
  const page = { providers: { ocr: [joined] } };
  for (const t of [token(0, 0, "a", { ocr: 0 }), token(0, 1, "b", { ocr: 0 })]) {
    assert.equal(prediction(page, t, "ocr"), joined);
    assert.deepEqual(wordBoxes(page, 1, t, "ocr"), { boxes: [{ box, active: true }], total: 1 });
  }
});

test("omissions and unpaired words never borrow a nearby prediction or box", () => {
  const t = { ...token(2, 0, "name"), omitted: ["ocr"] };
  const page = { providers: { ocr: [{ text: "name", page: 1, box, confidence: 0.98 }] } };
  assert.equal(prediction(page, t, "ocr"), undefined);
  assert.equal(prediction(page, t, "gpt"), undefined);
  assert.deepEqual(wordBoxes(page, 1, t, "ocr"), { boxes: [{ box, active: false }], total: 1 });
});

test("cross-page matches stay readable but geometry and box counts stay on their own page", () => {
  const remote = { page: 2, text: "next", confidence: 0.71, box };
  const page = { providers: { gpt: [{ page: 1, box: null }, { page: 1, box }, remote] } };
  const t = token(1, 3, "next", { gpt: 2 });
  assert.equal(prediction(page, t, "gpt"), remote);
  assert.deepEqual(wordBoxes(page, 1, t, "gpt"), { boxes: [{ box, active: false }], total: 2 });
});
