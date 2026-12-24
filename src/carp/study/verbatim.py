import html
import os
from importlib.metadata import version


def verbatim(prediction: str, ground_truth: str, *, level: str) -> int | None:
    if level not in ("word", "block"):
        raise ValueError("Expected word or block")
    if os.environ.get("OPB_RAISE_SCORER_ERRORS") != "1":
        raise ValueError("Set OPB_RAISE_SCORER_ERRORS=1 before importing the upstream scorer")
    if version("omni-parse-bench") != "1.12.1":
        raise ValueError("Expected omni-parse-bench 1.12.1")
    from omni_parse_bench.reading import markdown, views
    from omni_parse_bench.scorers import unit_tests

    def visible(text):
        rendered = markdown._renderer().renderInline(text) if level == "word" else markdown.to_html(text)
        return views.text(rendered, alt=False).strip()

    specification = dict(
        id="a",
        test_type="verbatim",
        output_type="html",
        derivation="computed",
        tags=[],
        settings={},
        args={"content": {"text": visible(ground_truth), "max_diffs": 0}},
    )
    try:
        tests = unit_tests.tests.parse("pair", {"tests": [specification]})
    except ValueError:
        return None
    markup = "<p>" + html.escape(visible(prediction), quote=False) + "</p>"
    verdict = unit_tests.score({"html": markup}, tests)[0].result
    if verdict not in {"pass", "fail"}:
        raise RuntimeError(f"Unexpected Omni Parse Bench result {verdict!r}")
    return int(verdict == "pass")
