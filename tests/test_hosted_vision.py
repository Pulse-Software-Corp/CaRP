import hashlib
import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from pypdf import PdfWriter

from carp import collect300
from carp.config import PROFILES, pipeline_for, provider_for
from carp.providers.llm_contract import PAGE_SCHEMA, SYSTEM_PROMPT


@pytest.mark.parametrize("name", collect300.ALLOWED_PROFILES)
def test_hosted_request_uses_shared_contract_and_only_final_answer(name, monkeypatch):
    monkeypatch.setenv(PROFILES[name][2], "offline-test-key")
    provider = provider_for(name)
    body = provider._request("image", 100, 200)
    assert body["model"] == pipeline_for(name).config["model"]
    assert body["max_tokens"] == 128000 and body["stream"] is False
    assert body["messages"][0]["content"].startswith(SYSTEM_PROMPT)
    assert body["messages"][1]["content"][0]["image_url"]["url"] == "data:image/png;base64,image"
    if name.startswith("deepseek"):
        assert body["response_format"] == {"type": "json_object"}
        assert json.dumps(PAGE_SCHEMA, separators=(",", ":")) in body["messages"][0]["content"]
    else:
        assert body["response_format"]["json_schema"]["schema"] == PAGE_SCHEMA
    response = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": '{"blocks": []}',
                    "reasoning_content": "not JSON",
                },
            }
        ]
    }
    assert provider._text(response) == '{"blocks": []}'
    for reason in ["length", "content_filter", "tool_calls", None]:
        invalid = deepcopy(response)
        invalid["choices"][0]["finish_reason"] = reason
        with pytest.raises(ValueError):
            provider._text(invalid)
    for message in [
        {"content": " "},
        {"content": "{}", "refusal": "denied"},
        {"content": "{}", "tool_calls": [{}]},
    ]:
        with pytest.raises(ValueError):
            provider._text({"choices": [{"finish_reason": "stop", "message": message}]})


def test_prepare_freezes_revision_checks_count_and_hashes(monkeypatch, tmp_path):
    commit = "a" * 40
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buffer = BytesIO()
    writer.write(buffer)
    pdf = buffer.getvalue()
    digest = hashlib.sha256(pdf).hexdigest()
    rows = [
        {
            "path": f"pdfs/D{i}.pdf",
            "example_id": f"D{i}",
            "sha256": digest,
            "pages": 1,
            "cohort": "control",
        }
        for i in reversed(range(300))
    ]
    files = {row["path"]: pdf for row in rows}
    files["LICENSE"] = b"license"
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        response = Mock(links={})
        if "/revision/" in url:
            response.json.return_value = {"sha": commit, "private": True}
        elif "/tree/" in url:
            checksum = hashlib.sha256()
            for row in sorted(rows, key=lambda r: r["path"]):
                key = Path(row["path"]).stem
                ann = dict(
                    example_id=row["example_id"],
                    pdf=row["path"],
                    sha256=digest,
                    page_count=row["pages"],
                    cohort=row["cohort"],
                    attribution={"title": "Credit"},
                    pages=[{}] * row["pages"],
                )
                data = json.dumps(ann).encode()
                files[f"annotations/{key}.json"] = data
                checksum.update(f"{hashlib.sha256(data).hexdigest()}  {key}.json\n".encode())
            monkeypatch.setattr(collect300, "ANNOTATION_HASHES", checksum.hexdigest())
            response.json.return_value = [
                {
                    "type": "file",
                    "path": name,
                    "size": len(data),
                    "lfs": {"oid": hashlib.sha256(data).hexdigest()},
                }
                for name, data in files.items()
            ]
        else:
            response.content = files[url.split(f"/resolve/{commit}/")[1]]
        return response

    monkeypatch.setattr(collect300.requests, "get", get)
    with pytest.raises(ValueError, match="different commit"):
        collect300.prepare(tmp_path / "data")
    assert calls.pop().endswith(f"/revision/{collect300.DATASET_REVISION}")
    assert not (tmp_path / "data").exists()
    monkeypatch.setattr(collect300, "DATASET_REVISION", commit)
    manifest = collect300.prepare(tmp_path / "data", revision=commit)
    loaded = collect300.load_manifest(manifest)
    assert len(loaded) == 300 and loaded[0]["example_id"] == "D0"
    assert all(commit in url for url in calls[1:])
    metadata = json.loads((manifest.parent / "_preparation.json").read_text())
    assert metadata["commit"] == commit and metadata["status"] == "completed"
    assert metadata["pages"] == 300 and metadata["documents"][0]["cohort"] == "control"
    assert (
        metadata["source_manifest_sha256"]
        == hashlib.sha256((manifest.parent / "snapshot/inputs.jsonl").read_bytes()).hexdigest()
    )
    assert (manifest.parent / "snapshot/LICENSE").read_bytes() == b"license"
    with pytest.raises(ValueError, match="new directory"):
        collect300.prepare(manifest.parent)
    name = rows[0]["path"]
    files.pop(name)
    with pytest.raises(ValueError, match="exactly 300"):
        collect300.prepare(tmp_path / "bad-count", revision=commit)
    files[name] = pdf
    rows[0]["pages"] = 2
    with pytest.raises(ValueError, match="Page count mismatch"):
        collect300.prepare(tmp_path / "bad-pages", revision=commit)
    rows[0]["pages"] = 1
    cached = tmp_path / "cached" / name
    cached.parent.mkdir(parents=True)
    cached.write_bytes(pdf[:-1] + b"X")
    with pytest.raises(ValueError, match="file verification failed"):
        collect300.prepare(tmp_path / "bad-cache", revision=commit, pdf_cache=tmp_path / "cached")
    rows[0]["example_id"] = rows[1]["example_id"]
    with pytest.raises(ValueError, match="identity"):
        collect300.prepare(tmp_path / "duplicate", revision=commit)


def test_all_credentials_are_checked_before_collection(monkeypatch, tmp_path):
    rows = [{"example_id": f"D{i}", "file": "/unused.pdf", "sha256": "digest"} for i in range(300)]
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("frozen")
    import hashlib

    (tmp_path / "_preparation.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "repository": collect300.REPOSITORY,
                "commit": collect300.DATASET_REVISION,
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "documents": rows,
            }
        )
    )
    monkeypatch.setattr(collect300, "load_manifest", lambda _: rows)
    inference = Mock()
    monkeypatch.setattr(collect300, "run_manifest", inference)
    monkeypatch.setattr(collect300, "provider_for", Mock(side_effect=[Mock(), ValueError("missing key")]))
    with pytest.raises(ValueError, match="missing key"):
        collect300.collect(manifest, tmp_path / "run")
    assert not (tmp_path / "run").exists()
    inference.assert_not_called()


@pytest.mark.parametrize("finish,expected", [("stop", "completed"), ("length", "received")])
def test_received_response_is_checkpointed_even_when_truncated(monkeypatch, finish, expected):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-key")
    provider = provider_for("deepseek_v4_1_flash")
    response = Mock(status_code=200, headers={})
    response.json.return_value = {
        "model": "returned-version",
        "usage": {"completion_tokens": 7},
        "choices": [{"finish_reason": finish, "message": {"content": '{"blocks": []}'}}],
    }
    monkeypatch.setattr("carp.providers.llm.requests.post", Mock(return_value=response))
    saved = []
    provider.on_page = lambda page: saved.append(deepcopy(page))
    page = {"page_number": 1, "image": {"width": 100, "height": 200}}
    if finish == "length":
        with pytest.raises(ValueError):
            provider._parse_page("image", page)
    else:
        provider._parse_page("image", page)
    assert saved[0]["status"] == "received"
    assert page["status"] == expected
    assert saved[0]["response"]["model"] == "returned-version"
    assert saved[0]["response"]["usage"]["completion_tokens"] == 7


def test_suite_runs_every_profile_and_reports_failures(monkeypatch, tmp_path):
    import hashlib

    rows = [{"example_id": f"D{i}", "file": "/unused.pdf", "sha256": "digest"} for i in range(300)]
    manifest = tmp_path / "inputs.jsonl"
    manifest.write_text("frozen")
    (tmp_path / "_preparation.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "repository": collect300.REPOSITORY,
                "commit": collect300.DATASET_REVISION,
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "documents": rows,
            }
        )
    )
    monkeypatch.setattr(collect300, "load_manifest", lambda _: rows)
    monkeypatch.setattr(collect300, "provider_for", Mock())
    inference = Mock(
        side_effect=[{"completed": 2, "failed": 0}, ValueError("failed"), {"completed": 1, "failed": 1}]
    )
    monkeypatch.setattr(collect300, "run_manifest", inference)
    result = collect300.collect(manifest, tmp_path / "run", pilot=2)
    assert result["status"] == "failed" and inference.call_count == 3
    assert (tmp_path / "run").stat().st_mode & 0o077 == 0
    assert result["documents"] == 2 and result["pilot"]
    assert len((tmp_path / "run" / "inputs.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "run" / "_suite.json").read_text())["status"] == "failed"
    rows[0]["sha256"] = "tampered"
    with pytest.raises(ValueError, match="hashes"):
        collect300.collect(manifest, tmp_path / "tampered")


def test_paired_annotations_derive_only_input_metadata(tmp_path, monkeypatch):
    pdfs = {"pdfs/x.pdf", "pdfs/b.pdf"}
    files = {"LICENSE": b"license"}
    for key in ("x", "b"):
        data = dict(
            example_id=key,
            pdf=f"pdfs/{key}.pdf",
            sha256="a" * 64,
            page_count=1,
            cohort="challenge",
            attribution={"title": "Credit"},
            pages=[{"regions": [{"text": "private annotation"}]}],
        )
        files[f"annotations/{key}.json"] = json.dumps(data).encode()
    hashes = "".join(
        f"{hashlib.sha256(files[f'annotations/{k}.json']).hexdigest()}  {k}.json\n" for k in ("b", "x")
    )
    monkeypatch.setattr(collect300, "ANNOTATION_HASHES", hashlib.sha256(hashes.encode()).hexdigest())
    reads = []

    def save(key):
        reads.append(key)
        return files[key]

    rows, audit = collect300._paired_inputs(files, pdfs, save, tmp_path)
    assert [r["example_id"] for r in rows] == ["b", "x"] and "LICENSE" in reads
    manifest = (tmp_path / "inputs.jsonl").read_bytes()
    assert b"private annotation" not in manifest and b"Credit" not in manifest
    assert audit["source_manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
    files["annotations/x.json"] += b" "
    with pytest.raises(ValueError, match="SHA-256"):
        collect300._paired_inputs(files, pdfs, save, tmp_path)
    files["annotations/x.json"] = files["annotations/b.json"]
    with pytest.raises(ValueError, match="identity"):
        collect300._paired_inputs(files, pdfs, save, tmp_path)
    files.pop("annotations/x.json")
    with pytest.raises(ValueError, match="one annotation"):
        collect300._paired_inputs(files, pdfs, save, tmp_path)


def test_prepare_cli_defaults_to_paired_release(tmp_path, monkeypatch):
    prepare = Mock(return_value=tmp_path / "inputs.jsonl")
    monkeypatch.setattr(collect300, "prepare", prepare)
    monkeypatch.setattr("sys.argv", ["collect300", "prepare", "--output", str(tmp_path)])
    assert collect300.main() == 0
    assert collect300.snapshot_layout(collect300.DATASET_REVISION) == "paired"
    assert prepare.call_args.args == (tmp_path, collect300.DATASET_REVISION)


def test_only_the_pinned_release_is_accepted():
    for unknown in ("a" * 40, "main", None):
        assert collect300.snapshot_layout(unknown) is None
