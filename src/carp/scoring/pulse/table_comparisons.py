from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from carp.scoring.pulse.disk_document import DocumentOnDisk
from carp.scoring.pulse.text.cell_words import cell_words
from carp.scoring.pulse.text.tokens import NUMBERS
from carp.scoring.pulse.word_distance import (
    BLOCK,
    Backward,
    Chain,
    Search,
    WordFile,
    Words,
)
from carp.scoring.pulse.word_fit import (
    CHUNK,
    DROPPED,
    START,
    WIDE,
    Fit,
    Known,
    Reading,
    below,
    fit,
    frontier,
    joined,
    onward,
    read,
    unread,
)

TRUTH: Final = 0
OUTPUT: Final = 1
SIDES: Final = (TRUTH, OUTPUT)
NUMBER_WORDS: Final = 0
ALL_WORDS: Final = 1
READINGS: Final = (NUMBER_WORDS, ALL_WORDS)
ALONE: Final = -1
FEW_WORDS: Final = 32
NEAR_WORDS: Final = 64

Read = tuple[WordFile, WordFile]
Span = tuple[int, int]


class Runs:
    def __init__(self, tables: int, paired: Sequence[int], *, real: bool) -> None:
        order = sorted(range(len(paired)), key=paired.__getitem__)
        self._starts = array("q", (paired[at] for at in order))
        self._comparisons = array("q", order)
        self._place = array("q", [0]) * len(order)
        for place, comparison in enumerate(order):
            self._place[comparison] = place
        self._tables = tables
        self._after = bytearray(tables)
        self._unit = array("q", [ALONE]) * tables
        for comparison, table in enumerate(paired if real else ()):
            self._unit[table] = comparison

    def join_after(self, table: int) -> None:
        self._after[table] = 1

    def read_with(self, table: int, paired: int) -> None:
        self._unit[table] = self._unit[paired]

    def comparison(self, table: int) -> int:
        before = bisect_right(self._starts, table) - 1
        return self._comparisons[before + 1 if self._after[table] else max(0, before)]

    def tables(self, comparison: int) -> tuple[int, ...]:
        place = self._place[comparison]
        start = self._starts[place] if place else 0
        end = self._starts[place + 1] if place + 1 < len(self._starts) else self._tables
        joined = range(self._starts[place - 1] + 1, start) if place else range(0)
        return (
            *(table for table in joined if self._after[table]),
            *(table for table in range(start, end) if not self._after[table]),
        )

    def pieces(self, comparison: int) -> tuple[int, ...]:
        place = self._place[comparison]
        first = self._starts[place - 1] + 1 if place else 0
        end = self._starts[place + 1] if place + 1 < len(self._starts) else self._tables
        return tuple(table for table in range(first, end) if self._unit[table] == comparison)

    def alone(self) -> Iterator[int]:
        return (table for table, unit in enumerate(self._unit) if unit == ALONE)


@dataclass(frozen=True)
class Comparisons:
    pairs: tuple[tuple[int, int], ...]
    runs: tuple[Runs, Runs]

    def units(self) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
        truth, output = self.runs
        for comparison in range(len(self.pairs)):
            unit = truth.pieces(comparison), output.pieces(comparison)
            if any(unit):
                yield unit
        yield from (((table,), ()) for table in truth.alone())
        yield from (((), (table,)) for table in output.alone())


class _Weighed:
    def __init__(self, ours: Read, theirs: Read) -> None:
        self.ours, self.theirs = ours, theirs
        self._known: dict[tuple[int, bool], Known] = {}
        self._own: dict[int, tuple[Reading, int]] = {}
        self._exact: dict[int, int] = {}
        self._ends: dict[tuple[int, bool], Reading] = {}
        self._before, self._after = WordFile(), WordFile()
        self._lead = START
        self._whole, self._span = START, (0, 0)
        self._count = 0
        self._closed, self._start = 0, 0
        self._tried = 0
        self._search: tuple[Fit, int, int] | None = None
        self._due: int | None = None

    def close(self) -> None:
        for file in (*self.ours, *self.theirs, self._before, self._after):
            file.close()

    def _knows(self, reading: int, *, back: bool = False) -> Known:
        if (reading, back) not in self._known:
            theirs = self.theirs[reading]
            self._known[reading, back] = Known(Backward(theirs) if back else theirs)
        return self._known[reading, back]

    def _apart(self, reading: int) -> tuple[Reading, int]:
        if reading not in self._own:
            own, theirs, known = self.ours[reading], self.theirs[reading], self._knows(reading)
            alone = read(own, theirs, known) or (START[0], DROPPED * len(own))
            least = known.strangers(own)
            least = below(own, theirs, known, alone[1]) if least < alone[1] else least
            self._own[reading] = alone, max(least, _least(len(own), len(theirs)))
        return self._own[reading]

    def _cost(self, reading: int, parts: Sequence[Words], least: int, most: int) -> int:
        ours, theirs = Chain(parts), self.theirs[reading]
        short = len(theirs) - len(ours)
        if least > most:
            return most + 1
        if short > most:
            found = fit(ours, theirs, self._knows(reading), (least, most))
            return most + 1 if found is None else found
        search = Search(ours, theirs)
        while not search.reached and search.least <= most + short:
            search.further()
        return min(search.errors - short, most + 1) if search.reached else most + 1

    def _alone(self, reading: int) -> int:
        if reading not in self._exact:
            one, least = self._apart(reading)
            self._exact[reading] = self._cost(reading, [self.ours[reading]], least, one[1])
        self._own[reading] = self._apart(reading)[0], self._exact[reading]
        return self._exact[reading]

    def _narrow(self, reading: int) -> bool:
        return self._apart(reading)[0][1] <= CHUNK

    def _ended(self, reading: int, *, first: bool) -> Reading:
        if (reading, first) not in self._ends:
            own, theirs = self.ours[reading], self.theirs[reading]
            least = self._exact.get(reading, self._apart(reading)[1])
            ours: Words = Backward(own) if first else own
            other: Words = Backward(theirs) if first else theirs
            found = frontier(ours, other, self._knows(reading, back=first), least, DROPPED * FEW_WORDS)
            self._ends[reading, first], self._exact[reading] = found, found[1]
        return self._ends[reading, first]

    def _few(self, words: WordFile, reading: int, *, first: bool) -> int:
        theirs, known = self.theirs[reading], self._knows(reading)
        own = self._ended(reading, first=first)
        if first:
            mine = frontier(words, theirs, known, 0, DROPPED * len(words))
            found = joined(mine, own, len(theirs))
        else:
            found = onward(words, theirs, known, own)
        return DROPPED * len(words) if found is None else found - own[1]

    def added(self, table: Read, reading: int, *, first: bool, past: int | None = None) -> Span:
        words, own, theirs = table[reading], self.ours[reading], self.theirs[reading]
        count, known = len(words), self._knows(reading)
        if not count:
            return 0, 0
        strange = known.strangers(words)
        alone, least = self._apart(reading)
        if strange >= count:
            free = 0 if first else max(0, len(theirs) - alone[0][0])
            return count, alone[1] - least + count + max(0, count - free)
        most = alone[1] - least + DROPPED * count
        if first:
            low = below(words, theirs, known, most if past is None else past)
            if count <= FEW_WORDS and (past is None or low <= past) and self._narrow(reading):
                exact = self._few(words, reading, first=True)
                return exact, exact
            lead = None if past is not None and low > past else read(words, theirs, known)
            both = read(own, theirs, known, lead) if lead else None
            return low, min(most, both[1] - least) if both else most
        both = read(words, theirs, known, alone)
        if both is None:
            return strange, most
        added = both[1] - alone[1]
        return (below(words, theirs, known, added) if strange < added else strange), both[1] - least

    def added_exactly(self, table: Read, reading: int, *, first: bool) -> int:
        words, own = table[reading], self.ours[reading]
        if len(words) <= FEW_WORDS and self._narrow(reading):
            return self._few(words, reading, first=first)
        alone = self._alone(reading)
        most = alone + DROPPED * len(words)
        return self._cost(reading, [words, own] if first else [own, words], alone, most) - alone

    def joins(self, table: Read, *, first: bool) -> bool:
        words, own, theirs = table[ALL_WORDS], self.ours[ALL_WORDS], self.theirs[ALL_WORDS]
        count, known = len(words), self._knows(ALL_WORDS)
        strange = known.strangers(words)
        if strange >= count:
            return False
        if not self._count:
            self._whole, least = self._apart(ALL_WORDS)
            self._span, self._count = (least, self._whole[1]), len(own)
        unit = [self._before, own, self._after]
        if self._due is not None and not first:
            self._whole, self._due = self._read_at(unit, self._due), None
        tried = [self._before, words, *unit[1:]] if first else [*unit, words]
        size, room = self._count + count, self._span[1] + count - 1
        least = max(self._span[0] + strange, _least(size, len(theirs)))
        if least >= self._span[1] + count:
            return False
        after = self._lead if first else self._whole
        lead = whole = read(words, theirs, known, after, room)
        if lead and first:
            whole = read(Chain(unit[1:]), theirs, known, lead, room)
        narrow = self._span[1] + count - self._closed <= CHUNK
        if narrow and (not whole or whole[1] >= self._span[0] + count):
            self._span = max(self._span[0], self._parts(first=first)), self._span[1]
        if lead and whole and whole[1] < self._span[0] + count:
            added = lead[1] - after[1]
            low = below(words, theirs, known, added) if strange < added else strange
            span, due = (max(least, self._span[0] + low), whole[1]), None
        elif narrow and self._parts_with(words, tried, self._span[1] + count - 1, first=first) is None:
            return False
        else:
            cost = self._cost(ALL_WORDS, unit, *self._span)
            self._span = cost, cost
            found = self._cost(ALL_WORDS, tried, max(least, cost + strange), cost + count - 1)
            self._closed, self._start, self._tried, self._search = 0, 0, 0, None
            if found >= cost + count:
                dearer = not first and cost <= CHUNK and self._whole[1] != cost
                self._due = cost if dearer else self._due
                return False
            lead = read(Chain(tried[:2]), theirs, known) if first else lead
            whole, span, due = self._whole, (found, found), found
            if found > CHUNK:
                whole, due = ((len(theirs) + 1,) * (WIDE + 1), found), None
        self._lead = (lead or whole) if first else self._lead
        self._search = None if first else self._search
        _copy(words, self._before if first else self._after)
        self._whole, self._count, self._span, self._due = whole, size, span, due
        return True

    def _read_at(self, parts: Sequence[Words], cost: int) -> Reading:
        ours, theirs, known = Chain(parts), self.theirs[ALL_WORDS], self._knows(ALL_WORDS)
        found = read(ours, theirs, known)
        return found if found and found[1] == cost else frontier(ours, theirs, known, cost, WIDE)

    def _parts(self, *, first: bool) -> int:
        ours = Chain([self._before, self.ours[ALL_WORDS], self._after])
        place = len(self._before) if first else len(ours)
        first_cut = max(self._start + NEAR_WORDS, place - 2 * NEAR_WORDS)
        cuts = range(first_cut, place - NEAR_WORDS + 1, max(1, NEAR_WORDS // 8))
        most = self._span[1] - self._closed
        if cuts and len(ours) - self._start >= 2 * self._tried:
            *closed, whole = self._anywhere(ours, self._start, (*cuts, len(ours)), most)
            ends = [len(ours) - cut for cut in reversed(cuts)]
            rest = self._anywhere(Backward(ours), 0, ends, whole, back=True)[::-1]
            tight = [at for at in range(len(cuts)) if closed[at] + rest[at] == whole]
            self._tried = 0 if tight else len(ours) - self._start
            if not tight:
                return self._closed + whole
            at = tight[-1]
            self._closed, self._start, self._search = self._closed + closed[at], cuts[at], None
            return self._closed + rest[at]
        found = self._held(most).ended()
        return self._closed + (most + 1 if found is None else found[1])

    def _parts_with(self, words: WordFile, tried: Sequence[Words], most: int, *, first: bool) -> int | None:
        most -= self._closed
        if first:
            ours = Chain(tried)
            (found,) = self._anywhere(ours, self._start, (len(ours),), most)
            return None if found > most else self._closed + found
        held = self._held(most).ended()
        if held is None:
            return None
        ends = tuple(held[0].tolist()), held[1]
        cost = onward(words, self.theirs[ALL_WORDS], self._knows(ALL_WORDS), ends)
        return None if cost is None or cost > most else self._closed + cost

    def _held(self, most: int) -> Fit:
        ours = Chain([self._before, self.ours[ALL_WORDS], self._after])
        if self._search is None or self._search[2] < most:
            reach = max(most, min(2 * most, CHUNK))
            begun = unread(self.theirs[ALL_WORDS], self._knows(ALL_WORDS), reach)
            self._search = begun, self._start, reach
        search, upto, reach = self._search
        search.read(ours, upto, len(ours))
        self._search = search, len(ours), reach
        return search

    def _anywhere(
        self, ours: Words, start: int, stops: Sequence[int], most: int, *, back: bool = False
    ) -> list[int]:
        theirs: Words = Backward(self.theirs[ALL_WORDS]) if back else self.theirs[ALL_WORDS]
        search = unread(theirs, self._knows(ALL_WORDS, back=back), most)
        found = []
        for stop in stops:
            search.read(ours, start, stop)
            ended, start = search.ended(), stop
            found.append(most + 1 if ended is None else ended[1])
        return found


def _least(ours: int, theirs: int) -> int:
    return DROPPED * max(0, ours - theirs)


def _copy(words: WordFile, into: WordFile) -> None:
    for first in range(0, len(words), BLOCK):
        into.add_records(words.read(first, min(BLOCK, len(words) - first)))


def compared(
    documents: tuple[DocumentOnDisk, DocumentOnDisk],
    tables: tuple[Sequence[int], Sequence[int]],
    pairs: tuple[tuple[int, int], ...],
) -> Comparisons:
    counts = len(tables[TRUTH]), len(tables[OUTPUT])
    starts = pairs or (((0, 0),) if any(counts) else ())
    runs = (
        Runs(counts[TRUTH], [ours for ours, _ in starts], real=bool(pairs)),
        Runs(counts[OUTPUT], [theirs for _, theirs in starts], real=bool(pairs)),
    )
    for side in SIDES if pairs else ():
        _decide(side, documents, tables, pairs, runs[side])
    return Comparisons(starts, runs)


def _decide(
    side: int,
    documents: tuple[DocumentOnDisk, DocumentOnDisk],
    tables: tuple[Sequence[int], Sequence[int]],
    pairs: tuple[tuple[int, int], ...],
    runs: Runs,
) -> None:
    partner = {pair[side]: pair[OUTPUT - side] for pair in pairs}
    starts = sorted(partner)
    held: dict[int, _Weighed] = {}

    def weighed(table: int) -> _Weighed:
        if table not in held:
            ours = _read(documents[side], tables[side][table])
            theirs = _read(documents[OUTPUT - side], tables[OUTPUT - side][partner[table]])
            held[table] = _Weighed(ours, theirs)
        return held[table]

    try:
        for table in range(len(tables[side])):
            if table in partner:
                continue
            place = bisect_right(starts, table)
            beside = starts[max(0, place - 1) : place + 1]
            for gone in [paired for paired in held if paired not in beside]:
                held.pop(gone).close()
            own = _read(documents[side], tables[side][table])
            try:
                after = False, False
                if 0 < place < len(starts):
                    after = _joins_after(weighed(beside[0]), lambda after=beside[1]: weighed(after), own)
                if after[NUMBER_WORDS]:
                    runs.join_after(table)
                paired = beside[1] if after[ALL_WORDS] else beside[0]
                if weighed(paired).joins(own, first=table < paired):
                    runs.read_with(table, paired)
            finally:
                for file in own:
                    file.close()
    finally:
        for pair in held.values():
            pair.close()


def _joins_after(before: _Weighed, after: Callable[[], _Weighed], table: Read) -> tuple[bool, bool]:
    here = [before.added(table, reading, first=False) for reading in READINGS]
    if not any(most for _, most in here):
        return False, False
    there = after()

    def sign(reading: int, span: Span) -> int:
        found = _sign(span, here[reading])
        if found is None:
            exact = there.added_exactly(table, reading, first=True)
            exact -= before.added_exactly(table, reading, first=False)
            found = (exact > 0) - (exact < 0)
        return found

    numbers = there.added(table, NUMBER_WORDS, first=True, past=here[NUMBER_WORDS][1])
    words = there.added(table, ALL_WORDS, first=True, past=here[ALL_WORDS][1])
    if numbers[0] >= here[NUMBER_WORDS][1] and words[0] >= here[ALL_WORDS][1]:
        return False, False
    fewer = sign(NUMBER_WORDS, numbers)
    return fewer < 0, fewer < 0 or (not fewer and sign(ALL_WORDS, words) < 0)


def _sign(there: Span, here: Span) -> int | None:
    if there[1] < here[0] or there[0] > here[1]:
        return -1 if there[1] < here[0] else 1
    return 0 if there[0] == there[1] == here[0] == here[1] else None


def _read(document: DocumentOnDisk, number: int) -> Read:
    block = document.block(number)
    numbers, every = WordFile(), WordFile()
    for word, owner in cell_words(block.raw):
        if owner == NUMBERS:
            numbers.add(word)
        if block.ticked is None:
            every.add(word)
    if block.ticked is not None:
        for word, _ in cell_words(block.ticked):
            every.add(word)
    return numbers, every
