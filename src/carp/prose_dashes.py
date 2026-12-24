import re

PLAIN_FRACTION = re.compile(r"(?<![\w./])(\d+)[ \t]*frac([1-9])([1-9])(?!\w)")
LITERAL_MARKUP = re.compile(r"\x60|−|<\s*(?:code|pre|math)\b|\\[([]|\$[^$]+\$", re.I)
_TOKEN = re.compile(r"\S+")
_DOUBLE = re.compile(r"(?<!-)--(?!-)")
_LITERAL = re.compile(r"[/@_=\x60\\]|\w+\.\w{2,}(?=[:?#.,;!)\]]|$)|\bxn--", re.I)


def _separator(match):
    token = match[0]
    if "--" not in token or _LITERAL.search(token):
        return token
    if token.startswith("--") and not (token[2:3].isupper() and "--" in token[3:]):
        return token

    def collapse(run):
        i = run.start()
        left = token[i - 1] if i else ""
        if i > 1 and left in ".,;:!?":
            left = token[i - 2]
        right = token[run.end() : run.end() + 1]
        if left.isalpha() or ((left.isdigit() or not i) and right.isalpha()):
            return "-"
        return "--"

    return _DOUBLE.sub(collapse, token)


def fold_dashes(text):
    return _TOKEN.sub(_separator, text) if "--" in text else text


def fold_dots(text):
    if "·" not in text:
        return text

    def stop(match):
        token = match[0]
        if "·" not in token or _LITERAL.search(token):
            return token
        if token == "·":
            left = text[: match.start()].rstrip(" \t")
            if not left and text.strip() != token:
                return token
            if left and not re.search(r"[^\W\d_]{2}$", left):
                return token
            return "."
        parts = token.rstrip(",;:!?").split("·")
        if not all(part.isalpha() for part in parts[:-1]):
            return token
        if parts[-1] and not (
            len(parts) > 2 and parts[-1].isalpha() and token.isupper() and len(parts[0]) > 1
        ):
            return token
        return token.replace("·", ".")

    return _TOKEN.sub(stop, text)
