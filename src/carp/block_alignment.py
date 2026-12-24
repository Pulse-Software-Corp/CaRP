import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import chain, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from carp.confidence_evaluation import LabeledConfidence, _InputValidator, _unique_object
from carp.scoring.pulse.geometry import Rectangle, area, iou, overlap, union
from carp.study.blocks import (
    LEGACY_POLICY,
    NON_TEXT,
    TABLE_TAGS,
    _marker_positions,
    _merge_reading,
    label_page,
    normalized,
)

TARGET = "machine_reference_block_character_similarity"
TARGETS = {"strict": TARGET, "strict-plus-prose-merges": TARGET + "_with_prose_merges"}
_PROSE = {"Text", "Title", "Section-header", "List-item", "Caption", "Footnote", "Page-header", "Page-footer"}


@dataclass(frozen=True)
class _Region:
    identifier: str
    page: int
    category: str
    text: str
    bbox: Rectangle | None
    uncertain: bool = False

    def element(self) -> dict:
        box = None
        if self.bbox:
            x, y, right, bottom = self.bbox
            box = [x, y, right, y, right, bottom, x, bottom]
        content = "" if self.category.casefold() in NON_TEXT else self.text
        return dict(
            category=self.category, content=content, bbox=box, uncertain=self.uncertain, _literal_links=True
        )


def _region(record: dict, id_field: str) -> _Region:
    expected = {id_field, "page", "category", "text", "bbox"}
    optional = {"confidence"} if id_field == "unit_id" else {"uncertain"}
    if not isinstance(record, dict) or expected - record.keys() or record.keys() - expected - optional:
        raise ValueError(f"Invalid {id_field} record fields")
    identifier, page = record[id_field], record["page"]
    if not isinstance(identifier, str) or not identifier.strip() or type(page) is not int or page < 1:
        raise ValueError(f"{id_field} needs a nonempty identifier and a positive integer page")
    category, text = record["category"], record["text"]
    if not isinstance(category, str) or not category.strip() or not isinstance(text, str):
        raise ValueError("category must be a nonempty string and text must be a string")
    category = category.strip().capitalize()
    uncertain = record.get("uncertain", False)
    if type(uncertain) is not bool:
        raise ValueError("uncertain must be boolean")
    box = record["bbox"]
    if box is not None:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in box)
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            raise ValueError("bbox must be a normalized positive-area xyxy rectangle or null")
        box = tuple(box)
    return _Region(identifier, page, category, text, box, uncertain)


def _pages(values: list[int]) -> set[int]:
    if not isinstance(values, list) or any(type(page) is not int or page < 1 for page in values):
        raise ValueError("Page sets must be explicit lists of positive integers")
    return set(values)


def _competes(box: Rectangle, other: Rectangle) -> bool:
    return overlap(box, other) / min(area(box), area(other)) > 0.2


def _prose_element(region: _Region) -> dict | None:
    if region.category not in _PROSE or region.uncertain or TABLE_TAGS.search(region.text):
        return None
    return region.element()


def _ordered_prose(prediction: _Region, references: list[_Region]) -> list[_Region]:
    if not 2 <= len(references) <= 5:
        return []
    ordered = sorted(references, key=lambda r: r.bbox[1])
    boxes = [r.bbox for r in ordered]
    if any(overlap(prediction.bbox, b) / area(b) < 0.8 for b in boxes):
        return []
    for upper, lower in pairwise(boxes):
        common_width = min(upper[2], lower[2]) - max(upper[0], lower[0])
        narrow_width = min(upper[2] - upper[0], lower[2] - lower[0])
        short_height = min(upper[3] - upper[1], lower[3] - lower[1])
        if common_width < 0.7 * narrow_width or upper[3] - lower[1] > 0.1 * short_height:
            return []
    return ordered


def _prose_merge(prediction, members, claims, references, predictions):
    if any(claims[r.identifier] > 1 for r in members):
        return None
    ordered = _ordered_prose(prediction, members)
    if not ordered:
        return None
    envelope = union(r.bbox for r in ordered)
    if iou(prediction.bbox, envelope) < 0.6:
        return None
    member_ids = {r.identifier for r in ordered}
    if any(r.identifier not in member_ids and _competes(envelope, r.bbox) for r in references):
        return None
    if any(p is not prediction and _competes(envelope, p.bbox) for p in predictions):
        return None
    output = _prose_element(prediction)
    elements = [_prose_element(r) for r in ordered]
    if output is None or not all(elements):
        return None
    texts = [normalized(r, reference=r) for r in elements]
    if not all(texts):
        return None
    positions = [_marker_positions(r) for r in elements]
    score, *_ = _merge_reading(elements, output, range(len(elements)), texts, positions)
    return [r.identifier for r in ordered], score


def _page_matches(predictions, references, *, geometry_eligible, policy):
    strict = label_page(
        [r.element() for r in references],
        [p.element() for p in predictions],
        geometry_eligible=geometry_eligible,
        policy=LEGACY_POLICY,
    )
    neighbors = defaultdict(list)
    claims = Counter()
    if (
        geometry_eligible
        and policy == "strict-plus-prose-merges"
        and all(region.bbox is not None for region in chain(predictions, references))
    ):
        for pred in predictions:
            for ref in references:
                if _competes(pred.bbox, ref.bbox):
                    neighbors[pred.identifier].append(ref)
                    claims[ref.identifier] += 1

    for pred, row in zip(predictions, strict, strict=True):
        index = row["reference_index"]
        ids = [] if index is None else [references[index].identifier]
        reason, score = row["reason"], row["correctness"]
        if index is None and pred.identifier in neighbors:
            merged = _prose_merge(pred, neighbors[pred.identifier], claims, references, predictions)
            if merged:
                ids, score = merged
                reason = "merged_prose"
        yield pred.identifier, dict(page=pred.page, reason=reason, reference_ids=ids, correctness=score)


def label_block_document(document: dict, *, policy: str = "strict") -> dict:
    if policy not in TARGETS:
        raise ValueError(f"Unknown block policy: {policy}")
    required = {
        "document_id",
        "provider",
        "signal",
        "cohort",
        "coordinate_system",
        "annotated_pages",
        "geometry_pages",
        "references",
        "blocks",
    }
    optional = {"cluster_id", "strata", "score_semantics"}
    if not isinstance(document, dict) or required - document.keys() or document.keys() - required - optional:
        raise ValueError("Invalid block document fields")
    if document["coordinate_system"] != "normalized_xyxy":
        raise ValueError("Both collections must use normalized_xyxy coordinates in the same page frame")
    if not all(isinstance(document[k], list) for k in ("references", "blocks")):
        raise ValueError("references and blocks must be lists")
    annotated, geometry = _pages(document["annotated_pages"]), _pages(document["geometry_pages"])
    if not geometry <= annotated:
        raise ValueError("geometry_pages must be a subset of annotated_pages")
    common = {k: document[k] for k in ("provider", "document_id", "signal", "cohort")}
    common.update(
        target=TARGETS[policy],
        target_kind="graded",
        granularity="block",
        correctness_threshold=0.95,
        score_semantics=document.get("score_semantics", "ranking"),
        cluster_id=document.get("cluster_id"),
        strata=document.get("strata", {}),
    )
    LabeledConfidence(**common, unit_id="metadata-validation", confidence=None, correctness=None)
    by_page, references = defaultdict(list), defaultdict(list)
    ref_ids = set()
    for record in document["references"]:
        ref = _region(record, "region_id")
        key = (ref.page, ref.identifier)
        if key in ref_ids or ref.page not in annotated:
            raise ValueError("Reference IDs must be unique within their annotated page")
        ref_ids.add(key)
        references[ref.page].append(ref)
    scores = {}
    for record in document["blocks"]:
        pred = _region(record, "unit_id")
        if pred.identifier in scores or "confidence" not in record:
            raise ValueError("Blocks need unique unit IDs and explicit confidence, including null")
        scores[pred.identifier] = record["confidence"]
        by_page[pred.page].append(pred)
    evidence = {}
    for page, preds in by_page.items():
        evidence.update(
            _page_matches(preds, references[page], geometry_eligible=page in geometry, policy=policy)
        )
    labels = [
        asdict(
            LabeledConfidence(
                **common, unit_id=uid, confidence=score, correctness=evidence[uid]["correctness"]
            )
        )
        for uid, score in scores.items()
    ]
    return {
        "document": common,
        "labels": labels,
        "evidence": [dict(unit_id=uid, **evidence[uid]) for uid in scores],
    }


def label_block_file(source: Path, output_dir: Path, *, policy: str = "strict") -> dict:
    if policy not in TARGETS:
        raise ValueError(f"Unknown block policy: {policy}")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as tmp:
        files = Path(tmp) / "result"
        files.mkdir()
        report = _write_block_file(source, files, policy)
        files.rename(output_dir)
    return report


def _write_block_file(source: Path, output_dir: Path, policy: str) -> dict:
    validator, documents = _InputValidator(), set()
    counts = Counter(documents=0, blocks=0, known_outcomes=0, scored=0, merged_prose=0)
    digest = hashlib.sha256()
    with (
        source.open("rb") as stream,
        (output_dir / "labels.jsonl").open("w", encoding="utf-8") as labels,
        (output_dir / "evidence.jsonl").open("w", encoding="utf-8") as evidence,
    ):
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                result = label_block_document(
                    json.loads(raw, object_pairs_hook=_unique_object), policy=policy
                )
                common = result["document"]
                identity = {k: common[k] for k in ("document_id", "provider", "signal")}
                key = tuple(identity.values())
                if key in documents:
                    raise ValueError("Duplicate provider/document/signal input")
                documents.add(key)
                validator.add(
                    LabeledConfidence(
                        **common, unit_id="metadata-validation", confidence=None, correctness=None
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Line {number}: {exc}") from exc
            counts["documents"] += 1
            for row, match in zip(result["labels"], result["evidence"], strict=True):
                labels.write(json.dumps(row, allow_nan=False) + "\n")
                evidence.write(json.dumps(dict(**identity, policy=policy, **match), allow_nan=False) + "\n")
                counts["blocks"] += 1
                counts["known_outcomes"] += row["correctness"] is not None
                counts["scored"] += row["correctness"] is not None and row["confidence"] is not None
                counts["merged_prose"] += match["reason"] == "merged_prose"
    if not documents:
        raise ValueError("Input contains no documents")
    report = {
        "policy": policy,
        "base_policy": LEGACY_POLICY,
        "target": TARGETS[policy],
        "status": "complete",
        "input_sha256": digest.hexdigest(),
        "counts": dict(counts),
    }
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
