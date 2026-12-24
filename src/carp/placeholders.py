import re
from dataclasses import replace
from itertools import groupby

_ARGUMENT = re.compile(
    r"""(?P<prefix>[$(]|=[ \t]*|(?P<quote>["']))&lt;"""
    r"""(?=(?P<name>[^\W\d_]\w*)(?: \w+)*>(?(quote)(?P=quote)|(?=$|[\s,.;:)\]}*])))"""
)
_ADDRESS = re.compile(r"&lt;(?=https?://[^\s<>&]+>)")
_CLOSING_TAG = re.compile(r"(?:&lt;|<)/(\w+)\s*(?:>|&gt;)")
_MARKUP = frozenset(
    "a abbr b big blockquote br center cite code div em font h1 h2 h3 h4 h5 h6 hr i img kbd label li "
    "mark ol p pre q small span strong sub sup table td th tr tt u ul".split()
)


_ESCAPED = re.compile("&lt;")


def _openers(text):
    tags = _MARKUP.union(name.casefold() for name in _CLOSING_TAG.findall(text))
    return {
        m.end() - len("&lt;"): "< " for m in _ARGUMENT.finditer(text) if m["name"].casefold() not in tags
    } | {m.start(): "<" for m in _ADDRESS.finditer(text)}


def _project(text, openers, start=0):
    return _ESCAPED.sub(lambda m: openers.get(start + m.start(), m[0]), text)


def visible_arguments(text):
    return _project(text, _openers(text)) if "&lt;" in text else text


def native_arguments(words):
    if not any("&lt;" in word.text for word in words):
        return words
    native = list(words)
    for _, group in groupby(range(len(words)), key=lambda i: (words[i].page, words[i].source_region_id)):
        indices = list(group)
        if not any("&lt;" in words[i].text for i in indices):
            continue
        openers = _openers(" ".join(words[i].text for i in indices))
        offset = 0
        for i in indices:
            text = words[i].text
            if "&lt;" in text:
                native[i] = replace(words[i], text=_project(text, openers, offset))
            offset += len(text) + 1
    return native
