import argparse
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "src/data/results.json"


def refresh(results, intervals):
    with intervals.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["cohort"] == "all"]
    names = {model["id"]: model["name"] for model in results["parsers"]}
    if sorted(r["provider"] for r in rows) != sorted(names):
        raise ValueError("Expected exactly one overall estimate for each ranked parser")
    rankings = []
    for row in rows:
        if any(
            int(row[k]) != results.get("comparison", results["corpus"])[k] for k in ("documents", "pages")
        ):
            raise ValueError("The document or page counts differ from this release")
        score = float(row["estimate"])
        if not 0 <= score <= 100:
            raise ValueError("Expected a document grade between 0 and 100")
        key = row["provider"]
        rankings.append({"id": key, "name": names[key], "parseQuality": score})
    return {**results, "parsers": sorted(rankings, key=lambda r: -r["parseQuality"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh the document rankings.")
    parser.add_argument("intervals", type=Path)
    updated = refresh(json.loads(RESULTS.read_bytes()), parser.parse_args().intervals)
    RESULTS.write_text(json.dumps(updated, indent=2, allow_nan=False) + "\n", encoding="utf-8")
