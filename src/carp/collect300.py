import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import pypdfium2 as pdfium
import requests

from carp.config import provider_for
from carp.runner import load_manifest, run_manifest, write_json

REPOSITORY = "pulse-ai/CaRP-300"
DATASET_REVISION = "297a5664851e7d33caf0485ac92e783fedf5a41f"
ANNOTATION_HASHES = "9dc170c998d7bc92c57857a05758de48e932d271e649ac90c7bcb90a48e97525"
DEFAULT_PROFILES = ("deepseek_v4_1_flash", "kimi_k3_1_pro", "nemotron_3_5_super_vl")
ALLOWED_PROFILES = (*DEFAULT_PROFILES, "kimi_k3_2_flash")


def snapshot_layout(revision: str) -> str | None:
    return "paired" if revision == DATASET_REVISION else None


def _paired_inputs(files, pdfs, save, snapshot):
    keys = sorted(PurePosixPath(name).stem for name in pdfs)
    if pdfs != {f"pdfs/{key}.pdf" for key in keys} or {
        name for name in files if name.startswith("annotations/")
    } != {f"annotations/{key}.json" for key in keys}:
        raise ValueError("The paired release requires one annotation per PDF.")
    for name in ("README.md", "LICENSE"):
        if name in files:
            save(name)
    rows = []
    checksum = hashlib.sha256()
    for key in keys:
        data = save(f"annotations/{key}.json")
        checksum.update(f"{hashlib.sha256(data).hexdigest()}  {key}.json\n".encode())
        record = json.loads(data)
        if (
            record["example_id"] != key
            or record["pdf"] != f"pdfs/{key}.pdf"
            or record["page_count"] != len(record["pages"])
            or record["cohort"] not in {"challenge", "control"}
            or not record["attribution"]
        ):
            raise ValueError("Invalid paired annotation identity, metadata or page count.")
        rows.append(
            dict(
                example_id=key,
                path=record["pdf"],
                sha256=record["sha256"],
                pages=record["page_count"],
                cohort=record["cohort"],
            )
        )
    if checksum.hexdigest() != ANNOTATION_HASHES:
        raise ValueError("Unexpected SHA-256 for paired annotations.")
    roster = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    (snapshot / "inputs.jsonl").write_bytes(roster)
    return rows, dict(
        annotation_hashes_sha256=checksum.hexdigest(),
        source_manifest_sha256=hashlib.sha256(roster).hexdigest(),
        id_policy="Locally derived from annotations, sorted by example_id and verified against PDF stems",
    )


def prepare(
    output: Path,
    revision: str = DATASET_REVISION,
    *,
    pdf_cache: Path | None = None,
    hf_token_file: Path | None = None,
) -> Path:
    if output.exists():
        raise ValueError("Preparation requires a new directory; existing data is never overwritten.")
    token = hf_token_file.read_text().strip() if hf_token_file else os.getenv("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    api = f"https://huggingface.co/api/datasets/{REPOSITORY}"
    info = requests.get(f"{api}/revision/{quote(revision, safe='')}", headers=headers, timeout=60)
    info.raise_for_status()
    commit = info.json()["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Dataset API returned no immutable commit SHA.")
    if re.fullmatch(r"[0-9a-f]{40}", revision) and commit != revision:
        raise ValueError("Dataset API returned a different commit than requested.")
    files = {}
    url = f"{api}/tree/{commit}?recursive=true&limit=1000"
    while url:
        response = requests.get(url, headers=headers, timeout=60)
        response.raise_for_status()
        for item in response.json():
            if item["type"] == "file":
                name = item["path"]
                if name in files:
                    raise ValueError("Repeated path in dataset tree.")
                files[name] = item
        url = response.links.get("next", {}).get("url")
        if url and not url.startswith(f"{api}/tree/{commit}?"):
            raise ValueError("Unexpected dataset pagination URL.")
    pdfs = {name for name in files if name.lower().endswith(".pdf")}
    if len(pdfs) != 300:
        raise ValueError(f"Expected exactly 300 PDFs; repository contains {len(pdfs)}. Inspect its layout.")
    for name in pdfs:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or str(path) != name:
            raise ValueError("Unsafe repository path.")

    snapshot = output / "snapshot"
    output.mkdir(mode=0o700, parents=True)
    source = {"repository": REPOSITORY, "commit": commit}
    write_json(output / "_preparation.json", {"status": "incomplete", **source})

    def save(name: str, expected: str | None = None) -> bytes:
        item = files[name]
        if (
            pdf_cache is not None
            and (name in pdfs or name.startswith("annotations/"))
            and (pdf_cache / name).is_file()
        ):
            data = (pdf_cache / name).read_bytes()
        else:
            url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{commit}/{quote(name, safe='/')}"
            response = requests.get(url, headers=headers, timeout=180)
            response.raise_for_status()
            data = response.content
        digest = hashlib.sha256(data).hexdigest()
        lfs = item.get("lfs", {}).get("oid")
        if (
            len(data) != item["size"]
            or (expected is not None and digest != expected)
            or (lfs and digest != lfs)
        ):
            raise ValueError(f"Dataset file verification failed: {name}")
        if not lfs and "oid" in item:
            blob = b"blob %d\0" % len(data) + data
            if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != item["oid"]:
                raise ValueError(f"Dataset Git blob verification failed: {name}")
        destination = snapshot / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return data

    if snapshot_layout(commit) != "paired":
        raise ValueError("The dataset revision does not match the benchmark.")
    rows, provenance = _paired_inputs(files, pdfs, save, snapshot)
    if len(rows) != 300 or {row["path"] for row in rows} != pdfs:
        raise ValueError("The published input manifest must cover every PDF exactly once.")
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Published example IDs are not unique.")
    for row in rows:
        name = row["path"]
        data = save(name, row["sha256"])
        if not data.startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF signature: {name}")
        with pdfium.PdfDocument(data) as pdf:
            if not len(pdf) or len(pdf) != row["pages"]:
                raise ValueError(f"Page count mismatch for {name}")
        row["file"] = f"snapshot/{name}"

    manifest = output / "inputs.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    load_manifest(manifest)
    write_json(
        output / "_preparation.json",
        {
            **source,
            "status": "completed",
            "documents": rows,
            "pages": sum(row["pages"] for row in rows),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            **provenance,
        },
    )
    return manifest


def collect(
    manifest: Path, output: Path, profiles=DEFAULT_PROFILES, workers: int = 1, pilot: int = 0
) -> dict:
    rows = load_manifest(manifest)
    if len(rows) != 300:
        raise ValueError("The full input manifest must contain exactly 300 documents.")
    preparation = json.loads((manifest.parent / "_preparation.json").read_text())
    if (
        preparation.get("status") != "completed"
        or preparation.get("repository") != REPOSITORY
        or preparation.get("commit") != DATASET_REVISION
        or preparation.get("manifest_sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest()
    ):
        raise ValueError("Manifest must match completed frozen CaRP-300 preparation.")
    expected = {row["example_id"]: row["sha256"] for row in preparation["documents"]}
    if {row["example_id"]: row["sha256"] for row in rows} != expected:
        raise ValueError("Dataset contents differ from the frozen preparation hashes.")
    if workers < 1 or not 0 <= pilot <= 300 or not profiles or len(set(profiles)) != len(profiles):
        raise ValueError("Invalid workers, pilot size, or repeated profiles.")
    if any(name not in ALLOWED_PROFILES for name in profiles):
        raise ValueError("Unsupported collection profile.")
    for name in profiles:
        provider_for(name)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    selected = output / "inputs.jsonl"
    selected.write_text("".join(json.dumps(row) + "\n" for row in (rows[:pilot] if pilot else rows)))
    result = {
        "dataset_commit": preparation["commit"],
        "pilot": bool(pilot),
        "documents": pilot or 300,
        "runs": {},
    }
    write_json(output / "_suite.json", {**result, "status": "running"})
    for name in profiles:
        try:
            summary = run_manifest(name, selected, output / name, workers=workers)
            result["runs"][name] = summary
        except Exception as error:
            result["runs"][name] = {"error_type": type(error).__name__}
        write_json(output / "_suite.json", {**result, "status": "running"})
    failed = any(run.get("error_type") or run.get("failed", 0) for run in result["runs"].values())
    result["status"] = "failed" if failed else "completed"
    write_json(output / "_suite.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare CaRP-300 from Hugging Face or run billable hosted vision requests."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Download and freeze dataset; no inference")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--revision", default=DATASET_REVISION, help="Dataset revision (default: %(default)s)")
    prep.add_argument("--hf-token-file", type=Path, help="Read a Hugging Face login from this file")
    prep.add_argument(
        "--pdf-cache", type=Path, help="Local mirror containing pdfs/ and optionally annotations/"
    )
    run = sub.add_parser("run", help="Collect billable hosted model runs")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--pilot", type=int, default=0, help="First N documents only; 0 runs all 300")
    run.add_argument("--profiles", nargs="+", choices=ALLOWED_PROFILES, default=list(DEFAULT_PROFILES))
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.output, args.revision, pdf_cache=args.pdf_cache, hf_token_file=args.hf_token_file))
        return 0
    result = collect(args.manifest, args.output, args.profiles, args.workers, args.pilot)
    print(json.dumps(result, indent=2))
    return int(result["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
