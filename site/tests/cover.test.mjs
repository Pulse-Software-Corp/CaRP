import assert from "node:assert/strict";
import test from "node:test";
import results from "../src/data/results.json" with { type: "json" };
import { loadCalibration, models, loadSeries, minCostPerPage, maxCostPerPage } from "../src/components/cover/data.ts";
import { at, calibrationBucket, costSignFills, parserKey, rankRows, ribbonColor, stepPaths, toggleParser } from "../src/components/cover/figureSeries.ts";

const [calibration, series] = await Promise.all([loadCalibration(), loadSeries()]);

test("ribbon pins and plot styles keep their parser across scoring units", () => {
  const keys = (rows) => rows.map(({ id }) => parserKey(id));
  assert.deepEqual(keys(models.words), keys(models.blocks));
  assert.deepEqual(keys(series.words), keys(series.blocks));
  assert.deepEqual(keys(series.words), keys(series.similarity));
});

test("ribbons use the Pulse per-page price and the language model costs from Table 3", () => {
  const prices = { gpt: "0.1109", claude: "0.3170", kimi: "0.1856", deepseek: "0.0122", nemotron: "0.0136" };
  for (const [unit, rows] of Object.entries(models)) {
    const amounts = rows.map((row) => row.costPerPage);
    assert.equal(Math.min(...amounts), minCostPerPage);
    assert.equal(Math.max(...amounts), maxCostPerPage);
    const costs = rows.map(({ id, costPerPage }) => [id, costPerPage?.toFixed(4) ?? null]);
    assert.deepEqual(Object.fromEntries(costs), { ...prices, [unit === "words" ? "ocr" : "pulse"]: "0.0150" });
  }
});

test("cost signs range linearly from one to five across the observed prices", () => {
  assert.deepEqual(costSignFills(0, 1, 9), [0, 0, 0, 0, 0]);
  assert.deepEqual(costSignFills(1, 1, 9), [1, 0, 0, 0, 0]);
  assert.deepEqual(costSignFills(4, 1, 9), [1, 1, 0.5, 0, 0]);
  assert.deepEqual(costSignFills(5, 1, 9), [1, 1, 1, 0, 0]);
  assert.deepEqual(costSignFills(9, 1, 9), [1, 1, 1, 1, 1]);
  assert.deepEqual(costSignFills(1, 1, 1), [1, 0, 0, 0, 0]);
});

test("Pulse and Claude keep their ribbon colors across scoring units", () => {
  for (const rows of Object.values(models)) {
    const colors = rows.map(({ id }) => ribbonColor(id));
    assert.equal(new Set(colors).size, rows.length);
    assert.ok(!colors.includes("var(--dim)"));
  }
  assert.equal(ribbonColor("ocr"), "var(--blue)");
  assert.equal(ribbonColor("pulse"), "var(--blue)");
  assert.equal(ribbonColor("claude"), "#5a7992");
});

test("cutoff comparisons follow the same two providers across words and blocks", () => {
  const pair = toggleParser(toggleParser([], "ocr", true), "gpt", true);
  for (const level of ["words", "blocks"]) {
    const matches = series[level].filter(({ id }) => pair.includes(parserKey(id)));
    assert.equal(matches.length, 2);
    assert.ok(matches.some(({ id }) => id === (level === "words" ? "ocr" : "pulse")));
  }
  assert.deepEqual(toggleParser(pair, "pulse", true), ["gpt"]);
  assert.deepEqual(toggleParser(pair, "claude", true), ["gpt", "claude"]);
  assert.deepEqual(toggleParser(["gpt"], "claude", false), ["claude"]);
});

test("all ranked models have calibration or similarity data for their scoring unit", () => {
  assert.deepEqual(Object.keys(calibration.providers).sort(), models.words.map((m) => m.id).sort());
  assert.deepEqual(series.similarity.map((s) => s.id), models.blocks.map((m) => m.id));
  for (const { points } of series.similarity) {
    const pass = at(points, 0.95).right.value;
    const exact = at(points, 1).right.value;
    assert.ok(Number.isFinite(pass) && Number.isFinite(exact) && exact <= pass && pass <= 1);
  }
});

function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-7, `${actual} does not match ${expected}`);
}

test("word and block scores reproduce the 95% confidence cutoff in Figure 4", () => {
  for (const unit of ["words", "blocks"]) {
    for (const model of models[unit]) {
      const curve = series[unit].find(({ id }) => id === model.id);
      const point = at(curve.points, 0.95);
      assert.equal(point.retained, model.kept);
      assert.equal(Math.round(point.left.value * point.retained), model.wrong);
      close((100 * point.retained) / model.count, model.retained);
      close(100 * point.left.value, model.hce);
      close(100 * point.right.value, model.missed);
    }
  }
});

test("word calibration bins and the default block threshold match the ranked populations", () => {
  for (const model of models.words) {
    const { challenge, control, all } = calibration.providers[model.id];
    assert.equal(challenge.count + control.count, model.count);
    close(all.ece, model.ece);
  }
  for (const model of models.blocks) {
    const { points } = series.similarity.find(({ id }) => id === model.id);
    close(at(points, 0.95).left.value, model.auroc);
  }
});

test("thresholds include equality and step to the next observation between breakpoints", () => {
  for (const curve of Object.values(series).flat()) {
    const { points } = curve;
    for (let i = 0; i < points.length; i++) {
      assert.equal(at(points, points[i].x), points[i]);
      if (i) {
        assert.ok(points[i].x > points[i - 1].x);
        assert.equal(at(points, (points[i - 1].x + points[i].x) / 2), points[i]);
      }
    }
  }
});

test("undefined AUROC and empty retained sets never plot as zero", () => {
  const missing = [{ x: 0.5, left: { value: null, lo: null, hi: null } }];
  const identity = (x) => x;
  assert.deepEqual(stepPaths(missing, "left", identity, identity), { line: "", band: "" });
  for (const { points } of series.similarity) {
    assert.equal(at(points, 0).left.value, null);
    assert.equal(at(points, 0).right.value, 1);
  }
  const ocr = series.words.find(({ id }) => id === "ocr");
  assert.equal(at(ocr.points, 1).retained, 0);
  assert.equal(at(ocr.points, 1).left.value, null);
});

test("the visualizations compare the same parsers on a shared subset of the library", () => {
  const { comparison, corpus, parsers } = results;
  assert.equal(comparison.challenge + comparison.control, comparison.documents);
  assert.ok(comparison.documents <= corpus.documents && comparison.pages <= corpus.pages);
  const keys = parsers.map(({ id }) => id === "pulse3" ? "pulse" : id).sort();
  for (const rows of Object.values(models)) {
    assert.deepEqual(rows.map(({ id }) => parserKey(id)).sort(), keys);
    for (const row of rows) {
      assert.ok(row.count <= row.returned);
      close(row.coverage, 100 * row.count / row.returned);
    }
  }
});

test("threshold rankings use the best available score, with stable ties and missing values last", () => {
  const data = [200, 100, 500].map((count) => ({ count }));
  const rows = [
    { retained: 100, left: { value: null }, right: { value: 0.4 } },
    { retained: 90, left: { value: 0.7 }, right: { value: 0.4 } },
    { retained: 150, left: { value: 0.8 }, right: { value: 0.2 } },
  ];
  assert.deepEqual(rankRows(data, rows, "Retained"), [1, 0, 2]);
  assert.deepEqual(rankRows(data, rows, "AUROC"), [2, 1, 0]);
  assert.deepEqual(rankRows(data, rows, "Block pass rate"), [0, 1, 2]);
  assert.deepEqual(rankRows(data, rows, "Error rate"), [1, 2, 0]);
  assert.deepEqual(rankRows(data, rows, "Errors missed"), [2, 0, 1]);
});

test("calibration hovers follow visible marks across axes and neighboring bins", () => {
  const axes = { left: 20, right: 220, top: 10, bottom: 110 };
  const points = [
    { x: 20, y: 110, r: 4, control: true, b: { index: 0 } },
    { x: 80, y: 10, r: 4, control: true, b: { index: 3 } },
    { x: 75, y: 30, r: 3, control: false, b: { index: 2 } },
  ];
  assert.equal(calibrationBucket(points, axes, 18, 112), 0);
  assert.equal(calibrationBucket(points, axes, 80, 7), 3);
  assert.equal(calibrationBucket(points, axes, 78, 10), 3);
  assert.equal(calibrationBucket(points, axes, 78, 30), 2);
  assert.equal(calibrationBucket(points, axes, 110, 55), 4);
  assert.equal(calibrationBucket(points, axes, 220, 55), 9);
  assert.equal(calibrationBucket(points, axes, 18, 80), null);
});
