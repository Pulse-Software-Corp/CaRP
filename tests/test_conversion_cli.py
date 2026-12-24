import hashlib
import json
import sys

import pytest

from carp.cli import main
from carp.scoring.pulse.api import grade_parse
from carp.scoring.pulse.conversion import convert_file


def test_annotation_cli_preserves_transcribed_stamp_for_scoring(tmp_path, monkeypatch, capsys):
    source = tmp_path / "annotation.json"
    reference = tmp_path / "reference.json"
    prediction = tmp_path / "prediction.json"
    annotation = {
        "regions": [{"id": "mark", "category": "stamp", "text": "SAMPLE", "bbox": [100, 100, 500, 200]}]
    }
    source.write_text(json.dumps(annotation))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "carp",
            "convert",
            "pulse",
            "--format",
            "annotations",
            "--input",
            str(source),
            "--output",
            str(reference),
            "--page",
            "2",
        ],
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["elements"] == 1
    converted = json.loads(reference.read_text())
    assert converted["conversion"]["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert converted["elements"][0]["page"] == 2
    prediction.write_text(
        json.dumps(
            {
                "elements": [
                    {
                        "category": "Text",
                        "content": "SAMPLE",
                        "page": 2,
                        "bbox": [0.1, 0.1, 0.5, 0.1, 0.5, 0.2, 0.1, 0.2],
                    }
                ]
            }
        )
    )
    assert grade_parse(reference, prediction)["words"] == 1
    assert json.loads(source.read_text()) == annotation


def test_conversion_refuses_existing_output(tmp_path):
    source = tmp_path / "input.json"
    source.write_text('{"elements": []}')
    output = tmp_path / "output.json"
    output.write_text("keep me")
    with pytest.raises(ValueError, match="new path"):
        convert_file("pulse", source, output)
    assert output.read_text() == "keep me"


def test_conversion_rejects_provider_page_override(tmp_path):
    source = tmp_path / "input.json"
    source.write_text('{"elements": []}')
    output = tmp_path / "output.json"
    with pytest.raises(ValueError, match="single-page"):
        convert_file("pulse", source, output, page=3)
    assert not output.exists()
