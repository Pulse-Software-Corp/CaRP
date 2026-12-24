import re
from collections import Counter

from carp.scoring.pulse.text.clean import text as clean_text

BLANK = re.compile(r"(?<!\S)\[_{3,}\](?!\S)")
_DATE = re.compile(r"(?:^| )((?:DD MM|MM DD) YYYY|YYYY MM DD|Day Month Year)$")


def _date_rows(lines, indices, field, fields):
    match = _DATE.search(field)
    if not match:
        return []
    expected = match[1].split()
    if any(part in fields for part in expected):
        return []
    seen = []
    for n, i in enumerate(indices):
        row = lines[i].split()
        if len(row) % 2 or not all(BLANK.fullmatch(blank) for blank in row[1::2]):
            return []
        seen.extend(row[::2])
        if seen == expected:
            return indices[: n + 1]
        if seen != expected[: len(seen)]:
            return []
    return []


def project(lines, fields):
    remaining = Counter(fields)
    indices = [i for i, line in enumerate(lines) if line.strip()]
    changed = False
    for n, i in enumerate(indices):
        if not lines[i].strip():
            continue
        raw = lines[i].strip()
        label = clean_text(BLANK.sub("", raw)).strip()
        if not label or not any(c.isalnum() for c in label):
            continue
        if remaining[label] == 1 and not BLANK.search(raw):
            rows = _date_rows(lines, indices[n + 1 : n + 4], label, remaining)
            if not rows and n + 1 < len(indices) and BLANK.fullmatch(lines[indices[n + 1]].strip()):
                rows = [indices[n + 1]]
            if rows:
                for j in rows:
                    lines[j] = ""
                remaining[label] -= 1
                changed = True
            continue
        if raw.count("[") != 1 or not BLANK.fullmatch(raw.split()[-1]):
            continue
        rows = [i]
        for k in range(n + 1, len(indices)):
            if remaining[label] or not any(f.startswith(label + " ") for f in remaining):
                break
            j = indices[k]
            next_line = lines[j].strip()
            if not next_line or next_line.count("[") != 1 or not BLANK.fullmatch(next_line.split()[-1]):
                break
            label += " " + clean_text(BLANK.sub("", next_line)).strip()
            rows.append(j)
        if remaining[label] == 1:
            for j in rows:
                lines[j] = BLANK.sub("", lines[j])
            remaining[label] -= 1
            changed = True
    return changed
