from html import escape


def _value(value, *, percent=False) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{100 * value:.2f}%" if percent else f"{value:.4f}"


def _table(headings: list[str], rows: list[list[str]]) -> str:
    header = "".join(f"<th>{escape(value)}</th>" for value in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _interval(group: dict, path: str) -> str:
    interval = group["uncertainty"]["intervals"].get(path)
    if not interval or interval["lower"] is None:
        return "—"
    return f"{interval['lower']:.3f}–{interval['upper']:.3f} ({interval['valid_replicates']} draws)"


def _reliability(group: dict) -> str:
    bins = group["metrics"]["calibration"]["bins"]
    probabilistic = group["score_semantics"] != "ranking"
    title = "Reliability diagram" if probabilistic else "Score versus mean correctness (ranking signal)"
    marks = []
    if probabilistic:
        marks.append('<path d="M50 270 L290 30" stroke="#8ca0b5" stroke-dasharray="5 5"/>')
    for index, row in enumerate(bins):
        if not row["count"]:
            continue
        x = 50 + 240 * row["mean_confidence"]
        y = 270 - 240 * row["mean_correctness"]
        ci = group["uncertainty"]["intervals"].get(f"calibration.bins.{index}.mean_correctness", {})
        if ci.get("lower") is not None:
            upper_y = 270 - 240 * ci["upper"]
            lower_y = 270 - 240 * ci["lower"]
            marks.append(f'<path d="M{x} {upper_y} V{lower_y}" stroke="#2c639f" stroke-width="2"/>')
        tooltip = escape(
            f"n={row['count']}; mean score={row['mean_confidence']:.4f}; "
            f"mean correctness={row['mean_correctness']:.4f}"
        )
        marks.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#2c639f"><title>{tooltip}</title></circle>')
    return (
        f'<svg viewBox="0 0 350 325" role="img" aria-label="{escape(title)}">'
        f'<title>{escape(title)}</title><path d="M50 30 V270 H290" stroke="#526579" fill="none"/>'
        '<text x="46" y="287">0</text><text x="285" y="287">1</text>'
        '<text x="31" y="274">0</text><text x="31" y="35">1</text>'
        '<text x="110" y="310">Mean confidence</text>'
        '<text x="-200" y="16" transform="rotate(-90)">Mean correctness</text>' + "".join(marks) + "</svg>"
    )


def render_report(report: dict) -> str:
    sections = []
    for group in report["groups"]:
        metrics = group["metrics"]
        discrimination = metrics["discrimination"]
        calibration = metrics["calibration"]
        coverage = group["coverage"]
        identity = " · ".join(
            str(group[k]) for k in ("provider", "signal", "granularity", "target", "cohort")
        )
        stratum = ", ".join(f"{k}={v}" for k, v in group["stratum"].items()) or "All supplied strata"
        if group["target_kind"] == "binary":
            error_definition = "Error: correctness = 0."
        elif group["correctness_threshold"] is not None:
            error_definition = f"Error: correctness < {group['correctness_threshold']:g}."
        else:
            error_definition = "No binary error threshold supplied; error-detection metrics are unavailable."
        summary_rows = [
            ["AUROC ↑", _value(discrimination["auroc"]), _interval(group, "discrimination.auroc")],
            [
                "Within-document macro AUROC ↑",
                _value(discrimination["within_document"]["macro_auroc"]),
                _interval(group, "discrimination.within_document.macro_auroc"),
            ],
            [
                "Error Average Precision ↑",
                _value(discrimination["error_average_precision"]),
                _interval(group, "discrimination.error_average_precision"),
            ],
            [
                "Error prevalence (AP reference)",
                _value(discrimination["error_prevalence"]),
                _interval(group, "discrimination.error_prevalence"),
            ],
            ["ECE ↓", _value(calibration["ece"]), _interval(group, "calibration.ece")],
            [
                "Squared calibration error ↓",
                _value(calibration["squared_calibration_error"]),
                _interval(group, "calibration.squared_calibration_error"),
            ],
            [
                "Brier ↓" if group["target_kind"] == "binary" else "MSE ↓",
                _value(calibration["mse"]),
                _interval(group, "calibration.mse"),
            ],
            [
                "Constant-mean baseline MSE",
                _value(calibration["constant_baseline_mse"]),
                _interval(group, "calibration.constant_baseline_mse"),
            ],
            [
                "Provider-relative skill (diagnostic)",
                _value(calibration["skill"]),
                _interval(group, "calibration.skill"),
            ],
        ]
        bin_rows = []
        for index, row in enumerate(calibration["bins"]):
            boundary = "]" if row["upper_inclusive"] else ")"
            bin_rows.append(
                [
                    f"[{row['lower']:g}, {row['upper']:g}{boundary}",
                    str(row["count"]),
                    _value(row["mean_confidence"]),
                    _value(row["mean_correctness"]),
                    _value(row["error_count"]),
                    _value(row["signed_gap"]),
                    _interval(group, f"calibration.bins.{index}.mean_correctness"),
                ]
            )
        threshold_rows = [
            [
                _value(r["threshold"]),
                str(r["count"]),
                _value(r["fraction_of_scored"], percent=True),
                _value(r["incorrect_count"]),
                _value(r["error_rate"], percent=True),
                _value(r["share_of_all_errors"], percent=True),
            ]
            for r in metrics["high_confidence"]
        ]
        recall_rows = [
            [
                _value(r["max_false_alarm_rate"], percent=True),
                "flag none" if r["threshold"] is None else f"confidence ≤ {r['threshold']:g}",
                _value(r["error_recall"], percent=True),
                _value(r["actual_false_alarm_rate"], percent=True),
                str(r["flagged_errors"]),
                str(r["flagged_correct"]),
            ]
            for r in discrimination["error_recall_at_fpr"]
        ]
        eligible = discrimination["within_document"]["eligible_documents"]
        all_docs = discrimination["within_document"]["total_documents"]
        reason = " ".join(str(v) for v in (discrimination.get("reason"), calibration.get("reason")) if v)
        sections.append(
            f"<section><h2>{escape(identity)}</h2><p>{escape(stratum)} · "
            f"Target: {escape(group['target_kind'])} · "
            f"Score semantics: {escape(group['score_semantics'])}. {escape(error_definition)}</p>"
            f"<p>{coverage['documents']:,} supplied documents; {coverage['predicted_units']:,} predictions; "
            f"{coverage['scored_predictions']:,} scored; "
            f"{coverage['predictions_missing_confidence']:,} missing confidence; "
            f"{coverage['unlabeled_predictions']:,} unlabeled; "
            f"{coverage['reported_omitted_reference_units']:,} reported omissions. "
            f"Accuracy/mean correctness over all labeled predictions: "
            f"{_value(coverage['mean_correctness_all_labeled_predictions'], percent=True)}. "
            f"Within-document AUROC covers {eligible}/{all_docs} scored documents.</p>"
            f'<p class="note">{escape(reason)} Uncertainty: {escape(group["uncertainty"]["status"])}. '
            "Missing or undefined values are shown as —. Brier and relative skill are supplementary; "
            "provider error sets and baselines differ.</p>"
            + _table(["Metric", "Estimate", "95% interval"], summary_rows)
            + "<h3>Confidence bins</h3><p>Positive signed gap means overconfidence. "
            "Empty bins are retained; identical scores are never split.</p>"
            + _reliability(group)
            + _table(
                [
                    "Range",
                    "Words/units",
                    "Mean confidence",
                    "Mean correctness",
                    "Errors",
                    "Signed gap",
                    "Correctness 95% interval",
                ],
                bin_rows,
            )
            + "<h3>Error detection at attainable thresholds</h3>"
            + _table(
                [
                    "Maximum false alarms",
                    "Flagging rule",
                    "Error recall",
                    "Actual false alarms",
                    "Errors flagged",
                    "Correct units flagged",
                ],
                recall_rows,
            )
            + "<h3>High-confidence errors</h3>"
            + _table(
                [
                    "Confidence ≥",
                    "Units",
                    "Share of scored units",
                    "Errors",
                    "Errors / high-confidence units",
                    "High-confidence errors / all errors",
                ],
                threshold_rows,
            )
            + "</section>"
        )
    notes = " ".join(report["notes"])
    digest = escape(report.get("input_sha256", "not supplied"))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Confidence evaluation</title><style>"
        "*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#243447;"
        "font:15px/1.55 system-ui,sans-serif}main{max-width:1250px;margin:auto;padding:30px 20px}"
        "section{background:white;border:1px solid #dce3ec;border-radius:8px;padding:22px;margin:24px 0}"
        "h1{font-size:30px}h2{font-size:20px;overflow-wrap:anywhere}h3{margin-top:25px}"
        "table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:9px;"
        "border-bottom:1px solid #e2e8ef}th{background:#f1f5f9}.scroll{overflow-x:auto}"
        ".note,footer{color:#53677d;font-size:13px}svg{width:350px;max-width:100%;display:block}"
        "svg text{font:12px system-ui,sans-serif;fill:#465b70}code{overflow-wrap:anywhere}"
        "</style></head><body><main><h1>Confidence evaluation</h1>"
        f"<p>{report['input_records']:,} input records · {len(report['groups'])} separate groups</p>"
        f"<p>{escape(notes)}</p>"
        + "".join(sections)
        + f"<footer>Input SHA-256: <code>{digest}</code>. Full distributions, coverage, bin counts and "
        "bootstrap diagnostics are retained in the accompanying JSON report.</footer></main></body></html>"
    )
