import assert from "node:assert/strict";
import test from "node:test";
import { pageBoxes, passagesFor } from "../src/app/documents/passages.ts";

const block = (text, fields = {}) => ({ text, kind: "paragraph", box: null, ...fields });
const page = (...regions) => ({ regions, markdown: "" });

test("only official matches align, preserving indices through blank regions and reordered output", () => {
  const first = block("Opening", { box: [0, 0, 1, 0.25] });
  const a = block("Opening", { referenceIndex: 0, confidence: 0 });
  const b = block("Other text", { referenceIndex: 2, similarity: 0.5 });
  const data = {
    reference: page(first, block("  "), block("Closing")),
    one: page(b, block("Closing"), a),
    two: page(block("Opening"), block("Unlinked")),
  };
  const before = structuredClone(data);
  const passages = passagesFor(data);
  assert.deepEqual(passages, [
    { text: "Closing", box: null, readings: { one: b }, sourceIndices: { reference: 2, one: 0 } },
    { text: "Opening", box: first.box, readings: { one: a }, sourceIndices: { reference: 0, one: 2 } },
  ]);
  assert.deepEqual(data, before);
});

test("a short, well-covered comparison starts the cycle without dropping other passages", () => {
  const long = "Long text ".repeat(20);
  const output = page(block(long, { referenceIndex: 0 }), block("Short text", { referenceIndex: 1 }));
  const passages = passagesFor({
    reference: page(block(long), block("Short text"), block("No match")),
    one: output,
    two: output,
  });
  assert.deepEqual(
    passages.map((p) => p.text),
    ["Short text", "No match", long],
  );
  assert.deepEqual(passages[1].readings, {});
  assert.deepEqual(passagesFor({ reference: page() }), []);
});

test("overlays use only verified boxes from the selected source, including figures and unpaired blocks", () => {
  const figure = [0, 0, 1, 0.2];
  const truth = [0, 0.3, 1, 0.5];
  const output = [0.1, 0.3, 0.8, 0.55];
  const extra = [0, 0.6, 0.5, 0.9];
  const data = {
    reference: page(block("", { kind: "figure", box: figure }), block("Name", { box: truth })),
    one: page(block("Name", { box: output, referenceIndex: 1 }), block("Unpaired", { box: extra })),
    two: page(block("Name", { box: extra }), block("Name", { referenceIndex: 1 })),
    three: page(block("Name")),
  };
  const [passage] = passagesFor(data);
  const reference = {
    boxes: [
      { box: figure, active: false },
      { box: truth, active: true },
    ],
    total: 2,
  };
  assert.deepEqual(pageBoxes(data, passage), reference);
  assert.deepEqual(pageBoxes(data, passage, "reference"), reference);
  assert.deepEqual(pageBoxes(data, passage, "one"), {
    boxes: [
      { box: output, active: true },
      { box: extra, active: false },
    ],
    total: 2,
  });
  assert.deepEqual(pageBoxes(data, passage, "two"), { boxes: [{ box: extra, active: false }], total: 2 });
  assert.deepEqual(pageBoxes(data, passage, "three"), { boxes: [], total: 1 });
  assert.deepEqual(pageBoxes(data, passage, "missing"), { boxes: [], total: 0 });
  assert.deepEqual(
    pageBoxes(data, undefined).boxes.map((b) => b.active),
    [false, false],
  );
});
