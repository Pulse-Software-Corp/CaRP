import re
from collections.abc import Collection

_FORMAT = r"(?:</?(?:strong|em|b|i|u|span)\b[^>]*>|\s)"
_STARS = r"(?:\\?\*|•)+|⁂"
_PAIR = re.compile(rf"^{_FORMAT}*(?:⁂|\\?\*[ \t]*\\?\*(?=\s|$|</))", re.I)
_SPACED = re.compile(rf"^({_FORMAT}*)\\?\*[ \t]+\\?\*(?=\s|$|</)", re.I)
_MARK = re.compile(rf"<sup\b[^>]*>\s*({_STARS})\s*</sup>|\^({_STARS})|({_STARS})", re.I)
_LEFT = re.compile(rf"^{_FORMAT}*$", re.I)
_RIGHT = re.compile(rf"^{_FORMAT}*[.,;:!?]?{_FORMAT}*$", re.I)
_SKIP = {"table", "math", "formula", "equation", "figure", "image", "chart", "picture", "code"}


def _markers(text: str):
    for match in _MARK.finditer(text):
        a, b = match.span()
        raw = match[1] or match[2] or match[3]
        count = 2 if raw == "⁂" else len(raw.replace("\\", ""))
        left, right = text[:a], text[b:]
        if _LEFT.fullmatch(left) or left in {"**", "***"} and raw.startswith(("\\", "•")):
            position = "prefix"
        else:
            position = "suffix" if _RIGHT.fullmatch(right) else "internal"
        explicit = bool(match[1] or match[2])
        if position != "prefix":
            if not re.search(r"(?<![.\w])(?:[^\W\d_]{2,}|\d+)$", left):
                continue
            if right and right[0] not in " \t\r\n.,;:!?<":
                continue
        if not explicit and raw.startswith("*"):
            if position == "prefix" and right and not right[0].isspace():
                if re.search(r"(?<![\s*])" + re.escape(raw) + r"(?![\w*])", right):
                    continue
            if position != "prefix" and re.search(r"(?:^|\s)\*+[^*\s][^*]*$", left):
                continue
        yield a, b, count, position, explicit


def marker_positions(text: str, category: str) -> frozenset[str]:
    category = category.casefold().replace("_", " ")
    if category in _SKIP or not any(ch in text for ch in "*•⁂"):
        return frozenset()
    pair = _PAIR.match(text)
    asterism = pair and ("⁂" in pair[0] or category not in {"footnote", "page footnote"})
    return (frozenset({"asterism", "prefix"}) if asterism else frozenset()) | frozenset(
        position
        for _, _, _, position, explicit in _markers(text)
        if explicit or (category in {"footnote", "page footnote"} and position == "prefix")
    )


def has_marker(text: str, category: str) -> bool:
    return bool(marker_positions(text, category))


def normalize_markers(
    text: str, *, marker: str = "*", positions: Collection[str] = ("prefix", "suffix", "internal")
) -> str:
    if text.startswith(("**\\*", "**•", "**⁂", "**<sup>")) and text.endswith("**"):
        text = "<strong>" + text[2:-2] + "</strong>"
    elif (
        text.startswith(("*\\*", "*•", "*⁂", "*<sup>", "**"))
        and text.endswith("*")
        and not text.endswith("**")
    ):
        text = "<em>" + text[1:-1] + "</em>"
    if "asterism" in positions:
        text = _SPACED.sub(r"\1**", text)
    pieces = []
    end = 0
    for a, b, count, position, _ in _markers(text):
        if position in positions:
            pieces.extend((text[end:a], " " + marker * count + " "))
            end = b
    if not pieces:
        return text
    return ("".join(pieces) + text[end:]).strip()
