import type { Point, Series } from "./data";

export function parserKey(id: string) {
  return id === "ocr" ? "pulse" : id;
}

const ribbonColors: Record<string, string> = {
  pulse: "var(--blue)",
  claude: "#5a7992",
  gpt: "#173952",
  deepseek: "#176671",
  kimi: "#746994",
  nemotron: "#995935",
};

export function ribbonColor(id: string) {
  return ribbonColors[parserKey(id)] ?? "var(--dim)";
}

export function costSignFills(cost: number, minCost: number, maxCost: number) {
  const signs = 5;
  const position = maxCost > minCost ? Math.max(0, (cost - minCost) / (maxCost - minCost)) : 0;
  const filled = cost > 0 ? 1 + position * (signs - 1) : 0;
  return Array.from({ length: signs }, (_, i) => Math.max(0, Math.min(1, filled - i)));
}

export function toggleParser(selected: string[], id: string, compare: boolean) {
  const key = parserKey(id);
  if (selected.includes(key)) return selected.filter((item) => item !== key);
  return compare ? [...selected.slice(-1), key] : [key];
}

export function at(points: Point[], x: number) {
  let lo = 0,
    hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].x < x) lo = mid + 1;
    else hi = mid;
  }
  return points[lo];
}

export const bestFirst = {
  AUROC: "descending",
  "Block pass rate": "descending",
  Retained: "descending",
  "Error rate": "ascending",
  "Errors missed": "ascending",
} as const;

export type Ranking = keyof typeof bestFirst;

export function rankRows(data: Series[], rows: Point[], metric: Ranking) {
  const order = data.map((_, i) => i);
  const values = rows.map((row, i) => {
    if (metric === "Retained") return row.retained! / data[i].count!;
    return metric === "AUROC" || metric === "Error rate" ? row.left.value : row.right.value;
  });
  const sign = bestFirst[metric] === "ascending" ? 1 : -1;
  return order.sort((i, j) => {
    const a = values[i], b = values[j];
    if (a == null || b == null) return Number(a == null) - Number(b == null);
    return sign * (a - b);
  });
}

type CalibrationMark = { x: number; y: number; r: number; control: boolean; b: { index: number } };
type PlotBounds = { left: number; right: number; top: number; bottom: number };

export function calibrationBucket(points: CalibrationMark[], axes: PlotBounds, px: number, py: number) {
  let bucket: number | null = null;
  let nearest = Infinity;
  for (const { x, y, r, control, b } of points) {
    const dx = Math.abs(px - x);
    const dy = Math.abs(py - y);
    const distance = Math.hypot(dx, dy);
    const onMark = control ? dx + dy <= 1.17 * r + 1 : distance <= r + 0.5;
    if (onMark && distance < nearest) {
      bucket = b.index;
      nearest = distance;
    }
  }
  if (bucket !== null) return bucket;
  const { left, right, top, bottom } = axes;
  if (px < left || px > right || py < top || py > bottom || right <= left) return null;
  return Math.min(9, Math.floor((10 * (px - left)) / (right - left)));
}

type Scale = (value: number) => number;

export function stepPaths(points: Point[], side: "left" | "right", X: Scale, Y: Scale) {
  let line = "",
    band = "",
    upper = "";
  const lower: string[] = [];
  let previous = X(points[0].x);
  let connected = false;

  function closeBand() {
    if (lower.length) band += upper + lower.reverse().join("") + "Z";
    lower.length = 0;
    upper = "";
  }

  for (const row of points) {
    const { value, lo, hi } = row[side];
    const x = X(row.x);
    if (value != null) line += (connected ? "V" : "M" + previous + " ") + Y(value) + "H" + x;
    if (value == null || lo == null || hi == null) closeBand();
    else {
      upper += (lower.length ? "V" : "M" + previous + " ") + Y(hi) + "H" + x;
      lower.push("V" + Y(lo) + "H" + previous);
    }
    connected = value != null;
    previous = x;
  }
  closeBand();
  return { line, band };
}
