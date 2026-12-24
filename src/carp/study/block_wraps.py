import re

from carp.prose_dashes import LITERAL_MARKUP
from carp.scoring.pulse.text.clean import text as clean_text
from carp.study.nested_blocks import _PROSE, _role

_START = r"""(?<![^\s("'“‘\[])"""
_END = r"""(?=[.,;:!?)"'”’\]]*(?:\s|$))"""
_WORD = r"([^\W\d_]{2,})"
_WRAP = re.compile(_START + _WORD + r"[-‐\xad][ \t]*\r?\n[ \t]*" + _WORD + _END)


def _literal(item):
    return (
        item.get("_literal_dashes")
        or _role(item) not in _PROSE
        or (item.get("source_category") or "").casefold() in {"table", "code", "formula", "math", "equation"}
        or LITERAL_MARKUP.search(item.get("content") or "")
        or re.search(r"<(?:table|td|th|tr)\b", item.get("content") or "", re.I)
    )


def _repair(parts, value, peer):
    edits = {}
    for part in parts:
        for match in _WRAP.finditer(part.get("content") or ""):
            left, right = match.groups()
            spelling = clean_text(match[0])
            pattern = re.compile(_START + left + r"(?:- ?| )?" + right + _END)
            here = list(pattern.finditer(value))
            there = pattern.findall(peer)
            if len(here) != 1 or here[0][0] != spelling or len(there) != 1:
                continue
            if there[0] in {left + right, left + "-" + right}:
                edits[here[0].span()] = there[0]
    for (start, end), word in sorted(edits.items(), reverse=True):
        value = value[:start] + word + value[end:]
    return value


def compare(references, predictions, target, text):
    if target == text:
        return target, text
    parts = [*references, *predictions]
    if not any("\n" in (p.get("content") or "") for p in parts) or any(map(_literal, parts)):
        return target, text
    return _repair(references, target, text), _repair(predictions, text, target)
