import sqlite3
import threading
import time
from contextlib import closing
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

SCALE = 10**9
CONTEXT = 1_048_576
MAX_CEILING = 140


def units(value) -> int:
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid billing amount.")
    return int((amount * SCALE).to_integral_value(rounding=ROUND_CEILING))


class Budget:
    def __init__(
        self,
        path: Path,
        balance,
        ceiling=None,
        *,
        reauthorize=False,
        max_in_flight=36,
        reviewed_unbilled: frozenset[int] = frozenset(),
        reviewed_errors: frozenset[tuple[int, str]] = frozenset(),
    ):
        if not 1 <= max_in_flight <= 36:
            raise ValueError("Specify 1 to 36 in-flight page requests.")
        self.reviewed_unbilled = reviewed_unbilled
        self.reviewed_errors = reviewed_errors
        self.max_in_flight = max_in_flight
        self.next_start = 0.0
        self.path = path
        self.changed = threading.Condition()
        self.pending = set()
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, model TEXT, document TEXT, page INTEGER, tokens INTEGER,
                hold INTEGER, cost INTEGER, generation TEXT, finish TEXT, status INTEGER,
                created TEXT DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("CREATE TABLE IF NOT EXISTS limits (id INTEGER PRIMARY KEY, cap INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS funding (id INTEGER PRIMARY KEY, cap INTEGER)")
            db.execute("BEGIN IMMEDIATE")
            paid = db.execute("SELECT COALESCE(SUM(cost),0) FROM calls").fetchone()[0]
            prior = db.execute("SELECT cap FROM limits WHERE id=1").fetchone()
            authorized = prior[0] if prior else units(100)
            requested = authorized if ceiling is None else units(ceiling)
            funded = paid + units(balance)
            cap = min(units(MAX_CEILING), requested)
            if reauthorize:
                if ceiling is None or min(cap, funded) < requested:
                    raise ValueError("Cannot raise the cap above available funding or the experiment limit.")
                if db.execute("SELECT 1 FROM calls WHERE cost IS NULL LIMIT 1").fetchone():
                    raise ValueError("Cannot change the cap with unresolved submissions.")
            else:
                cap = min(cap, authorized)
            db.execute(
                "INSERT INTO limits VALUES (1,?) ON CONFLICT(id) DO UPDATE SET cap = excluded.cap",
                (cap,),
            )
            db.execute(
                "INSERT INTO funding VALUES (1,?) ON CONFLICT(id) DO UPDATE SET cap = excluded.cap",
                (funded,),
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, route: dict, document: str, page: int, tokens: int) -> int:
        hold = units(
            (CONTEXT * Decimal(str(route["prompt"])) + tokens * Decimal(str(route["completion"]))) / 1_000_000
        )
        with self.changed:
            while True:
                if len(self.pending) >= self.max_in_flight:
                    self.changed.wait()
                    continue
                delay = self.next_start - time.monotonic()
                if delay > 0:
                    self.changed.wait(delay)
                    continue
                with closing(self.connect()) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    prior = db.execute(
                        """SELECT tokens,finish,cost,id,generation,status FROM calls
                           WHERE model=? AND document=? AND page=?
                           ORDER BY id DESC LIMIT 1""",
                        (route["model"], document, page),
                    ).fetchone()
                    if prior:
                        old_limit, finish, paid, ticket, generation, status = prior
                        extension = finish == "length" and paid is not None and tokens > old_limit
                        cleared = (
                            ticket in self.reviewed_unbilled
                            and finish == "reviewed_unbilled"
                            and paid == 0
                            and generation is None
                            and status in (None, 429)
                        )
                        failed_free = (
                            status == 200
                            and finish == "error"
                            and paid == 0
                            and generation
                            and (ticket, generation) in self.reviewed_errors
                        )
                        if not (extension or cleared or failed_free):
                            raise ValueError("Duplicate or ambiguous submission blocked.")
                    cap = db.execute(
                        "SELECT MIN(limits.cap, funding.cap) FROM limits JOIN funding USING(id) WHERE id=1"
                    ).fetchone()[0]
                    spent = db.execute("SELECT COALESCE(SUM(COALESCE(cost,hold)),0) FROM calls").fetchone()[0]
                    if spent + hold <= cap:
                        ticket = db.execute(
                            "INSERT INTO calls (model,document,page,tokens,hold) VALUES (?,?,?,?,?)",
                            (route["model"], document, page, tokens, hold),
                        ).lastrowid
                        self.next_start = time.monotonic() + 0.5
                        self.pending.add(ticket)
                        return ticket
                if not self.pending:
                    raise ValueError("Insufficient budget for another worst-case request.")
                self.changed.wait()

    def finish(self, ticket: int, page: dict) -> None:
        with self.changed:
            try:
                response = page.get("response") or {}
                cost = (response.get("usage") or {}).get("cost")
                choice = (response.get("choices") or [{}])[0]
                with closing(self.connect()) as db, db:
                    db.execute(
                        "UPDATE calls SET cost=?, generation=?, finish=?, status=? WHERE id=?",
                        (
                            units(cost) if cost is not None else None,
                            response.get("id"),
                            choice.get("finish_reason"),
                            page.get("http_status"),
                            ticket,
                        ),
                    )
            finally:
                self.pending.remove(ticket)
                self.changed.notify_all()
