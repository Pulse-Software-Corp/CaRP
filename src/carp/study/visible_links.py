import re

_INLINE = re.compile(
    r"!?\[(?P<label>(?:\\[^\r\n]|[^\\\[\]\r\n])++)\]\([ \t]*+"
    r"(?:<(?P<angle>[^\s<>]++)>|"
    r"(?P<plain>(?:[^\\()\s<>]|\([^()\s<>]*+\)|\\[()])++))"
    r"""(?:[ \t]++(?:"[^"\r\n]*+"|'[^'\r\n]*+'))?[ \t]*+\)"""
)
_AUTO = re.compile(r"<([^\s<>]++)>")
_DOMAIN_PART = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_WEB = re.compile(
    rf"https?://{_DOMAIN_PART}(?:\.{_DOMAIN_PART})*(?::[0-9]{{1,5}})?(?:[/?#][^\s<>\"]*+)?", re.I
)
_EMAIL = re.compile(rf"[\w.+%-]++@(?:{_DOMAIN_PART}\.)+{_DOMAIN_PART}", re.I)
_LABEL_ESCAPE = re.compile(r"""\\([!"#$%&'()+,./:;<=>?@\[\]^{|}-])""")

_START = re.compile(r"\\.|`++|!?\[|<")
_TAG = re.compile(r"""<([a-zA-Z][\w:-]*)(?:\s(?:[^<>"']|"[^"]*+"|'[^']*+')*+)?/?>""")
_CODE_EXAMPLE = re.compile(r"<(?=code>)", re.I)
_END_CODE = {tag: re.compile(rf"</{tag}\s*>", re.I) for tag in ("pre", "code")}


def _destination(value: str) -> bool:
    if value[:7].lower() == "mailto:":
        return bool(_EMAIL.fullmatch(value[7:].partition("?")[0]))
    return bool(_WEB.fullmatch(value))


def visible_links(text: str, *, prose: bool = True) -> str:
    if "<" not in text and "](" not in text:
        return text

    out = []
    start = pos = 0
    while token := _START.search(text, pos):
        pos = token.end()
        first = token[0][0]
        if first == "\\":
            continue
        if first == "`":
            end = text.find(token[0], pos)
            if end < 0:
                break
            span = text[pos:end]
            if (
                prose
                and len(token[0]) <= 2
                and "\n" not in span
                and _CODE_EXAMPLE.search(span)
                and not _END_CODE["code"].search(span)
            ):
                out.extend((text[start:pos], _CODE_EXAMPLE.sub("&lt;", span)))
                start = end
            pos = end + len(token[0])
            continue
        if first == "<":
            if tag := _TAG.match(text, token.start()):
                pos = tag.end()
                if closing := _END_CODE.get(tag[1].lower()):
                    end = closing.search(text, pos)
                    if end is None:
                        break
                    pos = end.end()
                continue
            match = _AUTO.match(text, token.start())
            if not match or not (_destination(match[1]) or _EMAIL.fullmatch(match[1])):
                continue
            label = match[1]
        else:
            match = _INLINE.match(text, token.start())
            if not match:
                continue
            pos = match.end()
            if (
                first == "!"
                or not match["label"].strip()
                or not (
                    _destination(match["angle"] or match["plain"])
                    or (prose and match[0].endswith("](#)") and any(c.isalnum() for c in match["label"]))
                )
            ):
                continue
            label = _LABEL_ESCAPE.sub(r"\1", match["label"])
        out.extend((text[start : token.start()], label))
        start = pos = match.end()
    return "".join((*out, text[start:])) if out else text
