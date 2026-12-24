from __future__ import annotations

import re
from array import array
from bisect import bisect_left
from typing import Final

from carp.scoring.pulse.edit_distance import CLAIMED, OTHER, aligned, codes
from carp.scoring.pulse.geometry import Rectangle
from carp.scoring.pulse.matching.coordinates import cover
from carp.scoring.pulse.matching.marks import SPACE
from carp.scoring.pulse.matching.stream import BETWEEN, Span, Stream
from carp.scoring.pulse.text.tokens import BESIDE_CHARACTER, THAI_MARKS, closed_up

MATCH_BAR: Final = 0.5
SHORT_BLOCK: Final = 12
EXACT_BLOCK: Final = 6
TINY_BLOCK: Final = 4
_THAI_MARK: Final = re.compile(f"[{THAI_MARKS}]")
SECOND_LOOK_MATCHES: Final = 2
PLACES: Final = 5
LOOSE: Final = 0.25
OWN_PAGE_CLOSE: Final = 0.25
LEFT_OUT: Final = "\x00"
INSIDE: Final = "HW"
WHOLE: Final = "NW"
FROM_START: Final = "SHW"

Found = tuple[int, int, int]


class Kept:
    def __init__(self, left: array[int], low: int, first: int, last: int) -> None:
        self._left, self._low, self._first, self._last = left, low, first, last

    def place(self, code: int) -> int:
        low, high = self._first, self._last
        while low < high:
            middle = (low + high) // 2
            if self._left[middle] - self._low - (middle - self._first) <= code:
                low = middle + 1
            else:
                high = middle
        return code + low - self._first

    def code(self, place: int) -> int:
        before = bisect_left(self._left, place + self._low, self._first, self._last)
        return place - (before - self._first)


Candidate = tuple[int, int, int, float]


def _coded(needle: str, haystack: str) -> tuple[str, str]:
    numbered = codes(needle)
    query = "".join(numbered[char] for char in needle)
    return query, "".join(numbered.get(char, OTHER) for char in haystack)


def distance_inside(needle: str, haystack: str) -> int:
    coded = _coded(closed_up(needle), closed_up(haystack))
    return aligned(*coded, mode=INSIDE).edits


def places_inside(needle: str, haystack: str, allowed: float) -> list[Span]:
    places = _located(*_coded(closed_up(needle), closed_up(haystack)), allowed)[1]
    if not places:
        return places
    left = array("L", (found.start() for found in BESIDE_CHARACTER.finditer(haystack)))
    kept = Kept(left, 0, 0, len(left))
    return [(kept.place(first), kept.place(last)) for first, last in places]


def _target(stream: Stream, window: Span, numbered: dict[str, str], mask: bytearray) -> tuple[str, Kept]:
    low, high = window
    text = stream.chars[low:high]
    first, last = bisect_left(stream.left, low), bisect_left(stream.left, high)
    kept = Kept(stream.left, low, first, last)
    if first == last:
        coded = (
            CLAIMED if masked else numbered.get(char, OTHER) for char, masked in zip(text, mask, strict=True)
        )
        return "".join(coded), kept
    over = stream.over[low:high]
    coded = (
        LEFT_OUT if skipped else CLAIMED if masked else numbered.get(char, OTHER)
        for char, masked, skipped in zip(text, mask, over, strict=True)
    )
    return "".join(coded).replace(LEFT_OUT, ""), kept


def _located(query: str, target: str, allowed: float) -> tuple[int, list[Span]]:
    edits = aligned(query, target, mode=INSIDE).edits
    if edits < 0 or edits > allowed:
        return edits, []
    places = aligned(query, target, mode=INSIDE, task="locations").locations
    return edits, [(first, last) for first, last in places if last >= first]


def _compared(needle: str, length: int) -> tuple[str, int]:
    closed = closed_up(needle)
    return closed, length - (len(needle) - len(closed))


def _nothing(stream: Stream, window: Span, at: int) -> bool:
    return at < window[0] or at >= window[1] or not stream.free(at)


def _edge(stream: Stream, window: Span, at: int, step: int, strict: bool) -> bool:
    if _nothing(stream, window, at):
        return True
    if not strict:
        if stream.lettered[at] and not _nothing(stream, window, at + step):
            at += step
        return not (stream.chars[at].isalnum() or _THAI_MARK.match(stream.chars[at]))
    while not _nothing(stream, window, at) and stream.chars[at] == " ":
        at += step
    return _nothing(stream, window, at)


def stands_alone(stream: Stream, window: Span, first: int, last: int, length: int) -> bool:
    strict = length < TINY_BLOCK
    return _edge(stream, window, first - 1, -1, strict) and _edge(stream, window, last + 1, 1, strict)


def _first_bar(length: int, searched: int) -> float:
    if length >= SHORT_BLOCK:
        return MATCH_BAR * searched
    return 1 if length >= EXACT_BLOCK else 0


def candidates(
    stream: Stream, needle: str, window: Span, page: int, box: Rectangle | None, length: int
) -> list[Candidate]:
    low, high = window
    needle, length = _compared(needle, length)
    if high <= low or not needle:
        return []
    numbered, bar = codes(needle), _first_bar(length, len(needle))
    query = "".join(numbered[char] for char in needle)
    mask = bytearray(stream.claimed[low:high])
    listed: list[Candidate] = []
    starts: list[Candidate] = []
    for _ in range(PLACES):
        target, kept = _target(stream, window, numbered, mask)
        edits, places = _located(query, target, bar)
        if edits < 0 or edits > bar or not places:
            break
        round_ = (target, kept, bytes(mask), edits)
        for first, last in ((kept.place(first), kept.place(last)) for first, last in places):
            if any(mask[first : last + 1]):
                continue
            mask[first : last + 1] = b"\x01" * (last + 1 - first)
            span = (low + first, low + last + 1)
            alone = length >= SHORT_BLOCK or stands_alone(stream, window, *_ends(span), length)
            shared = cover(stream, span, page, box) if box is not None and stream.boxes else None
            if alone and not (shared == 0.0 and edits > LOOSE * len(needle)):
                listed.append((*span, edits, shared or 0.0))
            for start in range(span[0] + 1, span[1]):
                if stream.owner[start] != BETWEEN and stream.owner[start - 1] == BETWEEN:
                    got = _from_block_start(stream, window, start, query, round_, (page, box), length)
                    if got and got[:2] not in {place[:2] for place in starts}:
                        starts.append(got)
        if len(listed) >= PLACES:
            break
    every = [*listed, *starts]
    return [*every, *_cuts(stream, needle, window, (page, box), length, every)]


def _from_block_start(
    stream: Stream,
    window: Span,
    start: int,
    query: str,
    round_: tuple[str, Kept, bytes, int],
    where: tuple[int, Rectangle | None],
    length: int,
) -> Candidate | None:
    (target, kept, before, edits), (page, box), at = round_, where, start - window[0]
    read = kept.code(at)
    found = aligned(query, target[read : read + len(query) + edits], mode=FROM_START, task="locations")
    if found.edits != edits:
        return None
    ends = sorted(window[0] + kept.place(read + int(last)) + 1 for _, last in found.locations if last >= 0)
    for end in (end for end in ends if not any(before[at : end - window[0]])):
        alone = length >= SHORT_BLOCK or stands_alone(stream, window, start, end - 1, length)
        shared = cover(stream, (start, end), page, box) if box is not None and stream.boxes else None
        if alone and not (shared == 0.0 and edits > LOOSE * len(query)):
            return start, end, edits, shared or 0.0
    return None


def _cuts(
    stream: Stream,
    needle: str,
    window: Span,
    where: tuple[int, Rectangle | None],
    length: int,
    listed: list[Candidate],
) -> list[Candidate]:
    (page, box), numbered, bar = where, codes(needle), _first_bar(length, len(needle))
    query, seen, cut = "".join(numbered[char] for char in needle), {c[:2] for c in listed}, []
    for start, end, _, _ in listed:
        first, last = stream.owner[start], stream.owner[end - 1]
        if BETWEEN in (first, last) or first == last:
            continue
        front = stream.span[first][1] + 1 if start > stream.span[first][0] else start
        back = stream.span[last][0] - 1 if end < stream.span[last][1] else end
        for span in sorted({(front, end), (start, back), (front, back)}):
            if span[1] <= span[0] or span in seen:
                continue
            target = _target(stream, span, numbered, stream.claimed[span[0] : span[1]])[0]
            edits = aligned(query, target, mode=WHOLE).edits
            alone = length >= SHORT_BLOCK or stands_alone(stream, window, *_ends(span), length)
            shared = cover(stream, span, page, box) if box is not None and stream.boxes else None
            if 0 <= edits <= bar and alone and not (shared == 0.0 and edits > LOOSE * len(needle)):
                cut.append((*span, edits, shared or 0.0))
                seen.add(span)
    return cut


def _ends(span: Span) -> Span:
    return span[0], span[1] - 1


def _second_bar(length: int, searched: int, edits: int) -> bool:
    if length >= SHORT_BLOCK:
        return edits <= MATCH_BAR * searched
    return edits <= MATCH_BAR * searched and searched - edits >= SECOND_LOOK_MATCHES


def _nearest_box(stream: Stream, spans: list[Span], page: int, box: Rectangle, loose: bool) -> list[Span]:
    known = [(shared, span) for span in spans if (shared := cover(stream, span, page, box)) is not None]
    if not known:
        return spans
    best = max(shared for shared, _ in known)
    if best == 0.0:
        return [] if len(known) == len(spans) and loose else spans
    return [span for shared, span in known if shared == best]


def second_look(
    stream: Stream, needle: str, window: Span, page: int, box: Rectangle | None, length: int
) -> Found | None:
    low, high = window
    if high <= low:
        return None
    needle, length = _compared(needle, length)
    numbered, searched = codes(needle), len(needle)
    query = "".join(numbered[char] for char in needle)
    target, kept = _target(stream, window, numbered, stream.claimed[low:high])
    edits, places = _located(query, target, MATCH_BAR * searched)
    if not _second_bar(length, searched, edits):
        return None
    spans = [(low + kept.place(first), low + kept.place(last) + 1) for first, last in places]
    if length < SHORT_BLOCK:
        alone = [span for span in spans if stands_alone(stream, window, *_ends(span), length)]
        if not alone:
            return _whole_blocks(stream, needle, window, spans, (page, box), length)
        spans = alone
    if spans and box is not None and stream.boxes:
        spans = _nearest_box(stream, spans, page, box, edits > LOOSE * searched)
    if not spans:
        return None
    start, end = min(spans, key=lambda span: span[0])
    return start, end, edits


def _whole_blocks(
    stream: Stream,
    needle: str,
    window: Span,
    spans: list[Span],
    where: tuple[int, Rectangle | None],
    length: int,
) -> Found | None:
    (page, box), numbered = where, codes(needle)
    query = "".join(numbered[char] for char in needle)
    found: list[Found] = []
    for start, end in spans:
        first, last = stream.owner[start], stream.owner[end - 1]
        if BETWEEN in (first, last):
            continue
        low, high = stream.span[first][0], stream.span[last][1]
        if low < window[0] or high > window[1] or any(stream.claimed[low:high]):
            continue
        target = _target(stream, (low, high), numbered, bytearray(high - low))[0]
        edits = aligned(query, target, mode=WHOLE).edits
        alone = stands_alone(stream, window, low, high - 1, length)
        if edits >= 0 and _second_bar(length, len(needle), edits) and alone:
            found.append((low, high, edits))
    fewest = min((edits for _, _, edits in found), default=0)
    best = [(low, high) for low, high, edits in found if edits == fewest]
    if best and box is not None and stream.boxes:
        best = _nearest_box(stream, best, page, box, fewest > LOOSE * len(needle))
    if not best:
        return None
    start, end = min(best)
    return start, end, fewest


def taken_in(stream: Stream, needle: str, span: Span, window: Span, length: int) -> Found | None:
    start, end = span
    first, last = stream.owner[start], stream.owner[end - 1]
    if BETWEEN in (first, last):
        return None
    low, high = start, end
    while low > stream.span[first][0] and not stream.claimed[low - 1]:
        low -= 1
    while high < stream.span[last][1] and not stream.claimed[high]:
        high += 1
    needle, length = _compared(needle, length)
    numbered = codes(needle)
    query = "".join(numbered[char] for char in needle)

    def scored(stretch: Span) -> tuple[int, int]:
        target = _target(stream, stretch, numbered, bytearray(stretch[1] - stretch[0]))[0]
        edits = aligned(query, target, mode=WHOLE).edits
        return len(target) - edits, edits

    def fits(stretch: Span, edits: int) -> bool:
        alone = length >= SHORT_BLOCK or stands_alone(stream, window, *_ends(stretch), length)
        return edits >= 0 and _second_bar(length, len(needle), edits) and alone

    (best, own), taken = scored(span), None
    stretches = sorted({(low, end), (start, high), (low, high)} - {span}, key=_shortest_first)
    for stretch in (s for s in stretches if window[0] <= s[0] and s[1] <= window[1]):
        gain, edits = scored(stretch)
        if fits(stretch, edits) and gain > best:
            best, taken = gain, (*stretch, edits)
    kept, across = taken or (start, end, own), None
    for stretch in _past((low, high), kept, _beyond(stream, (low, high), first, last), window):
        edits = scored(stretch)[1]
        right = fits(stretch, edits) and _reads_right(stream, kept, stretch, edits)
        if right and (across is None or edits < across[2]):
            across = (*stretch, edits)
    return across or taken


def _beyond(stream: Stream, reach: Span, first: int, last: int) -> Span:
    (low, high), chars, owner, claimed = reach, stream.chars, stream.owner, stream.claimed
    before, after = low, high
    back = low == stream.span[first][0] and low >= 2 and owner[low - 1] == BETWEEN
    if back and owner[low - 2] != BETWEEN and not claimed[low - 2]:
        held = stream.span[owner[low - 2]]
        if any(claimed[held[0] : held[1]]):
            before = low - 1
            while before > held[0] and not claimed[before - 1]:
                before -= 1
            while before < low - 1 and chars[before] == SPACE:
                before += 1
    on = high == stream.span[last][1] and high + 1 < len(chars) and owner[high] == BETWEEN
    if on and owner[high + 1] != BETWEEN and not claimed[high + 1]:
        held = stream.span[owner[high + 1]]
        if any(claimed[held[0] : held[1]]):
            after = high + 1
            while after < held[1] and not claimed[after]:
                after += 1
            while after > high + 1 and chars[after - 1] == SPACE:
                after -= 1
    return before, after


def _past(reach: Span, kept: Found, beyond: Span, window: Span) -> list[Span]:
    (low, high), (start, end, _), (before, after) = reach, kept, beyond
    back, on = before < low, after > high
    pasts = (((before, end), back), ((start, after), on), ((before, after), back and on))
    widened = [stretch for stretch, past in pasts if past]
    return sorted((s for s in widened if window[0] <= s[0] and s[1] <= window[1]), key=_shortest_first)


def _reads_right(stream: Stream, kept: Found, stretch: Span, edits: int) -> bool:
    start, end, now = kept
    added = stream.read(*stretch) - stream.read(start, end)
    return edits < now and added - (now - edits) <= LOOSE * added


def opens(stream: Stream, needle: str, span: Span, window: Span, length: int) -> bool:
    start, end = span
    first = stream.owner[start]
    if first == BETWEEN:
        return False
    low = stream.span[first][0]
    if low >= start or low < window[0] or any(stream.claimed[low:start]):
        return False
    needle, length = _compared(needle, length)
    numbered = codes(needle)
    query = "".join(numbered[char] for char in needle)
    target = _target(stream, (low, end), numbered, bytearray(end - low))[0]
    edits = aligned(query, target, mode=WHOLE).edits
    alone = length >= SHORT_BLOCK or stands_alone(stream, window, low, end - 1, length)
    return edits >= 0 and _second_bar(length, len(needle), edits) and alone


def _shortest_first(span: Span) -> Span:
    return span[1] - span[0], span[0]


def _nearest(stream: Stream, needle: str, window: Span, relative: float) -> Found | None:
    low, high = window
    if high <= low:
        return None
    needle = closed_up(needle)
    numbered, searched = codes(needle), len(needle)
    query = "".join(numbered[char] for char in needle)
    target, kept = _target(stream, window, numbered, stream.claimed[low:high])
    bar = _first_bar(searched, searched)
    edits, places = _located(query, target, bar)
    if edits > bar:
        return None
    places = [(kept.place(first), kept.place(last)) for first, last in places]
    if searched < SHORT_BLOCK:
        places = [p for p in places if stands_alone(stream, window, low + p[0], low + p[1], searched)]
    if not places:
        return None
    first, last = min(places, key=lambda place: abs(place[0] - relative * (high - low)))
    return low + first, low + last + 1, edits


def among_marks(stream: Stream, needle: str, page: int, relative: tuple[float, float]) -> Found | None:
    own, wide = stream.pages.get(page), stream.window(page)
    first = _nearest(stream, needle, own, relative[1]) if own else None
    if first and first[2] <= OWN_PAGE_CLOSE * len(needle):
        return first
    second = _nearest(stream, needle, wide, relative[0]) if wide else None
    if first and second:
        return first if first[2] <= second[2] else second
    return first or second
