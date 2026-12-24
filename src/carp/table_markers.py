import re
from dataclasses import replace

from carp.scoring.pulse.text import styles

_CELL = re.compile(r"(</?t[hd]\b[^<>]*>)", re.I)
_CELL_MARKER = re.compile(
    r"(?<=[^\W_])(?P<suffix>\*{1,3})(?=<br\s*/?>|</(?:em|strong|i|b)\s*>)"
    r"|(?<=\d)<sup>(?P<raised>\*{1,3})</sup>(?=<br\s*/?>)",
    re.I,
)


def cell_markup(inner: str) -> str:
    if "*" not in inner or "<" not in inner:
        return inner

    previous = 0
    written = styles.Written()

    def literal(match):
        nonlocal previous
        between = re.sub(r"</?(?:em|strong|i|b)\s*>", "\u200b", inner[previous : match.start()], flags=re.I)
        styles.write_marked(written, between + "\u200b", str)
        previous = match.end()
        suffix = match["suffix"]
        if suffix and written.open & styles.ASTERISKS[len(suffix)]:
            styles.write_marked(written, suffix, str)
            return suffix
        return r"\*" * len(suffix or match["raised"])

    return _CELL_MARKER.sub(literal, inner)


def _table(text):
    if "*" not in text:
        return text
    parts = _CELL.split(text)
    for i in range(1, len(parts), 2):
        if not parts[i].startswith("</"):
            parts[i + 1] = cell_markup(parts[i + 1])
    return "".join(parts)


def comparison_regions(regions):
    copies = []
    for region in regions:
        if region.category.casefold() == "table":
            readings = [_table(text) for text in (region.text, *region.alternatives)]
            if len({text.strip() for text in readings}) == len(readings):
                region = replace(region, text=readings[0], alternatives=tuple(readings[1:]))
        copies.append(region)
    return copies
