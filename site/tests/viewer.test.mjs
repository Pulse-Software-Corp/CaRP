import assert from "node:assert/strict";
import test from "node:test";
import { compareRegions, isBlockError } from "../src/app/documents/records.ts";

test("only scored references link boxes, even when reading order differs", () => {
  const first = { text: "A" };
  const second = { text: "B" };
  const third = { text: "C" };
  const extra = { text: "B", box: null };
  const a = { text: "a", referenceIndex: 0 };
  const c = { text: "c", referenceIndex: 2 };
  const page = {
    reference: { regions: [first, second, third] },
    one: { regions: [c, extra, a] },
    two: { regions: [extra] },
  };
  assert.deepEqual(compareRegions(page, "one"), [
    { truth: first, output: a },
    { truth: second },
    { truth: third, output: c },
    { output: extra },
  ]);
  assert.deepEqual(compareRegions(page, "two"), [
    { truth: first },
    { truth: second },
    { truth: third },
    { output: extra },
  ]);
  assert.deepEqual(compareRegions(undefined, "one"), []);
});

test("block errors require a recorded similarity strictly below the paper cutoff", () => {
  assert.equal(isBlockError({ confidence: 0.1 }), false);
  assert.equal(isBlockError({ similarity: 0.95 }), false);
  assert.equal(isBlockError({ similarity: 0.94999 }), true);
  assert.equal(isBlockError({ similarity: 0 }), true);
});
