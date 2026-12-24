import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from carp import benchmark
from carp.block_alignment import label_block_file
from carp.confidence_evaluation import (
    DEFAULT_BIN_EDGES,
    DEFAULT_FALSE_ALARM_RATES,
    DEFAULT_THRESHOLDS,
    evaluate_file,
)
from carp.confidence_report import render_report
from carp.config import OPENROUTER, PROFILES, UPSTREAM_REVISION, pipeline_for
from carp.runner import export_confidence, load_manifest, run_manifest
from carp.scoring.pulse.conversion import SOURCE_FORMATS, convert_file
from carp.scoring.registry import SCORERS, run_score
from carp.word_alignment_io import label_file


def _floats(value: str) -> tuple[float, ...]:
    try:
        return tuple(float(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a comma-separated list of numbers") from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CaRP collects parser predictions and evaluates saved outputs."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("profiles", help="Print resolved public configurations without making API calls")
    study = subparsers.add_parser("benchmark", help="Score the CaRP-300 datasets offline")
    study.add_argument("--benchmark", type=Path, required=True, help="Local CaRP-300 directory")
    study.add_argument("--results", type=Path, required=True, help="Local CaRP-300-Results directory")
    study.add_argument("--output", type=Path, required=True, help="New directory for CSV reports")
    study.add_argument(
        "--study",
        choices=("main", "paired"),
        default="paired",
        help="Original comparison (300 PDFs) or paired comparison (298 shared PDFs, default)",
    )
    study.add_argument("--workers", type=int, default=4)
    study.add_argument("--metrics", choices=("documents", "confidence", "both"), default="documents")
    validate = subparsers.add_parser("validate", help="Validate and hash a local input manifest offline")
    validate.add_argument("--manifest", required=True, type=Path)
    run = subparsers.add_parser("run", help="Submit a new run to one provider (billable API calls)")
    run.add_argument(
        "--pipeline",
        choices=[name for name in PROFILES if name not in OPENROUTER],
        required=True,
        help="Use python -m carp.openrouter300 for budgeted OpenRouter collection.",
    )
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--resume-from", type=Path, help="Source run for LLM page recovery")
    run.add_argument(
        "--max-output-tokens", type=int, help="LLM output tokens per page (default and maximum 128000)"
    )
    run.add_argument(
        "--request-timeout", type=int, help="LLM read timeout in seconds (default 1800, range 1 to 3600)"
    )
    export = subparsers.add_parser(
        "confidence", help="Export confidence signals from a saved raw result offline"
    )
    export.add_argument("--pipeline", choices=PROFILES, required=True)
    export.add_argument("--raw", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    convert = subparsers.add_parser("convert", help="Convert saved inputs to scorer elements offline")
    converters = convert.add_subparsers(dest="conversion_target", required=True)
    pulse_conversion = converters.add_parser("pulse", help="Prepare Pulse scorer element JSON")
    pulse_conversion.add_argument("--format", choices=SOURCE_FORMATS, required=True)
    pulse_conversion.add_argument("--input", required=True, type=Path)
    pulse_conversion.add_argument("--output", required=True, type=Path)
    pulse_conversion.add_argument("--page", type=int, help="Page number for a single-page annotation")
    evaluate = subparsers.add_parser(
        "evaluate-confidence", help="Evaluate explicitly labeled confidence units offline (no provider calls)"
    )
    evaluate.add_argument("--input", required=True, type=Path, help="Aligned, labeled confidence JSONL")
    evaluate.add_argument("--output", required=True, type=Path, help="New JSON report path")
    evaluate.add_argument("--html", type=Path, help="Optional new self-contained HTML report path")
    evaluate.add_argument("--bin-edges", type=_floats, default=DEFAULT_BIN_EDGES)
    evaluate.add_argument("--high-thresholds", type=_floats, default=DEFAULT_THRESHOLDS)
    evaluate.add_argument("--false-alarm-rates", type=_floats, default=DEFAULT_FALSE_ALARM_RATES)
    evaluate.add_argument(
        "--stratify", action="append", default=[], help="Stratum key; repeat for separate views"
    )
    evaluate.add_argument(
        "--bootstrap-samples", type=int, default=0, help="0 disables CIs; otherwise at least 20"
    )
    evaluate.add_argument("--seed", type=int, default=0, help="Cluster bootstrap seed")
    align = subparsers.add_parser(
        "align-words", help="Label native words using Pulse text alignment offline (no provider calls)"
    )
    align.add_argument(
        "--input", required=True, type=Path, help="Document JSONL with references and native words"
    )
    align.add_argument(
        "--output-dir", required=True, type=Path, help="New directory for labels and alignment evidence"
    )
    align.add_argument("--workers", type=int, default=1, help="Concurrent document alignment processes")
    diagnostic = align.add_mutually_exclusive_group()
    diagnostic.add_argument(
        "--check-attribution",
        action="store_true",
        help="Report ambiguous word edits as unknown in a separate diagnostic target",
    )
    diagnostic.add_argument(
        "--local",
        action="store_true",
        help="Evaluate local transcripts and agreement at checked word boxes separately",
    )
    blocks = subparsers.add_parser(
        "align-blocks", help="Evaluate block confidence with geometry-only correspondence"
    )
    blocks.add_argument("--input", required=True, type=Path)
    blocks.add_argument("--output-dir", required=True, type=Path)
    blocks.add_argument("--policy", choices=("strict", "strict-plus-prose-merges"), default="strict")
    score = subparsers.add_parser("score", help="Evaluate saved predictions offline")
    scorers = score.add_subparsers(dest="scorer", required=True)
    for name, scorer in SCORERS.items():
        backend = scorers.add_parser(name, help=scorer.description, description=scorer.description)
        backend.add_argument("--truth", required=True, type=Path, help="Reference file or dataset directory")
        backend.add_argument(
            "--predictions", required=True, type=Path, help="Saved prediction file or directory"
        )
        backend.add_argument(
            "--report-dir", required=True, type=Path, help="Parent directory for scorer reports"
        )
        if scorer.add_options is not None:
            scorer.add_options(backend)
    args = parser.parse_args()
    if args.command == "profiles":
        result = {
            "parsebench_revision": UPSTREAM_REVISION,
            "pipelines": [pipeline_for(p).model_dump(mode="json") for p in PROFILES],
        }
    elif args.command == "benchmark":
        try:
            result = benchmark.run(
                args.benchmark, args.results, args.output, args.workers, args.metrics, args.study
            )
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    elif args.command == "validate":
        result = {"documents": load_manifest(args.manifest)}
    elif args.command == "confidence":
        payload = json.loads(args.raw.read_text())
        result = export_confidence(args.pipeline, payload.get("raw_output", payload), args.output)
    elif args.command == "convert":
        try:
            result = convert_file(args.format, args.input, args.output, page=args.page)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.command == "align-words":
        try:
            result = label_file(
                args.input,
                args.output_dir,
                workers=args.workers,
                check_attribution=args.check_attribution,
                local=args.local,
            )
        except (TypeError, ValueError, OSError) as error:
            parser.error(str(error))
    elif args.command == "align-blocks":
        try:
            result = label_block_file(args.input, args.output_dir, policy=args.policy)
        except (TypeError, ValueError, OSError) as error:
            parser.error(str(error))
    elif args.command == "evaluate-confidence":
        try:
            outputs = [args.output] + ([args.html] if args.html else [])
            if len({path.resolve() for path in outputs}) != len(outputs):
                raise ValueError("JSON and HTML outputs must be different paths")
            if any(path.exists() for path in outputs):
                raise ValueError("Report outputs must be new paths")
            report = evaluate_file(
                args.input,
                bin_edges=args.bin_edges,
                high_thresholds=args.high_thresholds,
                false_alarm_rates=args.false_alarm_rates,
                stratify=tuple(args.stratify),
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed,
            )
            json_text = json.dumps(report, indent=2, allow_nan=False) + "\n"
            html_text = render_report(report) if args.html else None
            for path in outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json_text)
            if args.html:
                with args.html.open("x", encoding="utf-8") as stream:
                    stream.write(html_text)
            result = {
                "input_records": report["input_records"],
                "groups": len(report["groups"]),
                "output": str(args.output),
                "html": str(args.html) if args.html else None,
            }
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.command == "score":
        options = vars(args).copy()
        for key in ("command", "scorer", "truth", "predictions", "report_dir"):
            del options[key]
        try:
            with redirect_stdout(sys.stderr):
                result = run_score(args.scorer, args.truth, args.predictions, args.report_dir, **options)
        except (OSError, ValueError) as error:
            print(error, file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130
        print(f"Report written to {args.report_dir / args.scorer / 'report.json'}", file=sys.stderr)
        print(json.dumps(result, indent=2))
        return int(bool(result["failed"] or result["skipped"]))
    else:
        result = run_manifest(
            args.pipeline,
            args.manifest,
            args.output,
            args.workers,
            resume_from=args.resume_from,
            max_output_tokens=args.max_output_tokens,
            request_timeout=args.request_timeout,
        )
    print(json.dumps(result, indent=2))
    return 1 if args.command == "run" and result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
