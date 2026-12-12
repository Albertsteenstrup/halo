"""Fifth fresh DualDB-SQL set: domains textile_mill, quarry_operations, fire_rescue and contact_center, kept out of
every other split.

They use the same 13-task mix as the other domains, with their own schemas, question wording, SQL and date windows.
Each task lists trap queries, so an item is kept only on data where every dropped filter, every moved window edge and
every listed wrong query changes the result on at least one database.
"""

from __future__ import annotations

from competition_ft._domain_utils import (
    DomainSchema,
    RenderedTask,
    TaskSpec,
    add_days,
    join_inserts,
    make_inserts,
    pick_variant,
    rand_date,
    seeded_rng,
)

# Date strings that no earlier question uses; each variant of a task takes the next window.
V5_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-02-13", "2025-01-18"),
    ("2024-06-10", "2025-04-26"),
    ("2024-09-24", "2025-07-11"),
    ("2025-01-14", "2025-09-26"),
)

V5_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-04-15", "2024-09-27"),
    ("2024-10-21", "2025-03-15"),
    ("2025-04-28", "2025-09-19"),
    ("2025-06-23", "2025-11-08"),
)

# An earlier period and a later one, for the tasks that compare two periods.
V5_PERIOD_PAIRS: tuple[tuple[tuple[str, str], tuple[str, str]], ...] = (
    (("2024-02-06", "2024-07-26"), ("2024-08-12", "2025-02-02")),
    (("2024-04-22", "2024-09-14"), ("2024-10-07", "2025-03-28")),
    (("2024-07-08", "2024-12-20"), ("2025-01-27", "2025-06-13")),
    (("2024-09-16", "2025-02-07"), ("2025-03-03", "2025-08-22")),
)

# Window edges of every kind, so that a generator can put one row exactly on an edge.
V5_EDGE_DATES: tuple[str, ...] = tuple(
    sorted(
        {d for pair in V5_WINDOWS + V5_SHORT_WINDOWS for d in pair}
        | {d for pp in V5_PERIOD_PAIRS for p in pp for d in p}
    )
)

# Replaces a predicate to drop it from a trap query.
_ANY = "1 = 1"


def _swaps(sql: str, *pairs: tuple[str, str]) -> tuple[str, ...]:
    """One trap query per (old, new) pair: `sql` with every `old` replaced by `new`."""
    for old, _ in pairs:
        if old not in sql:
            raise ValueError(f"trap text {old!r} is not in the query")
    return tuple(sql.replace(old, new) for old, new in pairs)


def _between(column: str, first: str, last: str) -> str:
    return f"{column} BETWEEN '{first}' AND '{last}'"


def _strictly_between(column: str, first: str, last: str) -> str:
    """The same range with both limits left out, the trap for an inclusive range."""
    return f"{column} > '{first}' AND {column} < '{last}'"


# =============================================================================
# TEXTILE MILL
# =============================================================================

_TEXTILE_DDL = """CREATE TABLE weaving_halls (
    hall_id INTEGER PRIMARY KEY,
    hall_code TEXT NOT NULL,
    building TEXT NOT NULL,
    loom_count INTEGER NOT NULL,
    is_humid_controlled INTEGER NOT NULL
);

CREATE TABLE weavers (
    weaver_id INTEGER PRIMARY KEY,
    badge_ref TEXT NOT NULL,
    skill_grade TEXT NOT NULL,
    contract_type TEXT NOT NULL,
    joined_year INTEGER NOT NULL,
    mentor_id INTEGER REFERENCES weavers(weaver_id)
);

CREATE TABLE fabric_orders (
    order_id INTEGER PRIMARY KEY,
    lead_weaver_id INTEGER NOT NULL REFERENCES weavers(weaver_id),
    order_code TEXT NOT NULL,
    fabric_type TEXT NOT NULL,
    meters_ordered REAL NOT NULL,
    placed_date TEXT NOT NULL,
    order_status TEXT NOT NULL
);

CREATE TABLE loom_shifts (
    shift_id INTEGER PRIMARY KEY,
    hall_id INTEGER NOT NULL REFERENCES weaving_halls(hall_id),
    order_id INTEGER NOT NULL REFERENCES fabric_orders(order_id),
    shift_date TEXT NOT NULL,
    scheduled_hours REAL NOT NULL,
    idle_hours REAL,
    shift_result TEXT NOT NULL
);

CREATE TABLE cloth_rolls (
    roll_id INTEGER PRIMARY KEY,
    shift_id INTEGER NOT NULL REFERENCES loom_shifts(shift_id),
    roll_code TEXT NOT NULL,
    width_cm INTEGER NOT NULL,
    length_m REAL NOT NULL,
    quality_grade TEXT NOT NULL,
    tension_index REAL
);

CREATE TABLE hall_stoppages (
    stoppage_id INTEGER PRIMARY KEY,
    hall_id INTEGER NOT NULL REFERENCES weaving_halls(hall_id),
    stopped_date TEXT NOT NULL,
    cause_class TEXT NOT NULL,
    hours_down REAL NOT NULL,
    resumed_date TEXT
);

CREATE TABLE roll_checks (
    check_id INTEGER PRIMARY KEY,
    roll_id INTEGER NOT NULL REFERENCES cloth_rolls(roll_id),
    weaver_id INTEGER NOT NULL REFERENCES weavers(weaver_id),
    checked_date TEXT NOT NULL,
    minutes REAL NOT NULL,
    method TEXT NOT NULL
);"""

_TEXTILE_FABRICS = ("denim", "twill", "satin", "jacquard", "canvas")
_TEXTILE_LAST_DAY = "2025-11-28"


def _textile_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 5101)
    # Hall 6 is a sample hall that never ran a shift.
    hall_rows = [
        (1, f"WH-1{seed % 6}", "North Annex", 48, 1),
        (2, f"WH-2{seed % 6}", "North Annex", 32, 0),
        (3, f"WH-3{seed % 6}", "River Shed", 64, 1),
        (4, f"WH-4{seed % 6}", "River Shed", 24, 0),
        (5, f"WH-5{seed % 6}", "Old Mill", 40, 0),
        (6, f"WH-6{seed % 6}", "Old Mill", 12, 1),
    ]
    # Weavers 1 to 3 have no mentor; 13 to 16 lead no order; 14 to 16 check no roll.
    weaver_rows = []
    for wid in range(1, 17):
        mentor = None if wid <= 3 else rng.randint(1, 3 if wid <= 8 else 8)
        grade = (
            "master" if wid <= 3 else rng.choice(("apprentice", "apprentice", "journeyman", "journeyman", "master"))
        )
        weaver_rows.append(
            (
                wid,
                f"WV{seed % 11:02d}-{wid:03d}",
                grade,
                rng.choice(("permanent", "permanent", "seasonal", "agency")),
                rng.randint(1998, 2024),
                mentor,
            )
        )

    order_rows = []
    for oid in range(1, 21):
        roll = rng.random()
        status = "delivered" if roll < 0.55 else ("in_production" if roll < 0.8 else "cancelled")
        order_rows.append(
            (
                oid,
                rng.randint(1, 12),
                f"FO{seed % 8}-{oid:03d}",
                rng.choice(_TEXTILE_FABRICS),
                rng.choice((1200.0, 2500.0, 4000.0, 6500.0, 9000.0)),
                rand_date(rng, "2023-08-01", "2025-04-30"),
                status,
            )
        )
    # Order 1 was delivered early; orders 19 and 20 are only quoted, inside the question windows.
    first = order_rows[0]
    order_rows[0] = (*first[:5], "2023-08-21", "delivered")
    for oid, placed in ((19, "2024-11-04"), (20, "2025-05-19")):
        row = order_rows[oid - 1]
        order_rows[oid - 1] = (*row[:5], placed, "quoted")
    # Canvas is never tension-tested.
    order_fabric = {row[0]: row[3] for row in order_rows}

    hall_weights = {1: 20, 2: 12, 3: 24, 4: 14, 5: 10}
    halls = tuple(hall_weights)
    weights = tuple(hall_weights.values())
    shift_rows = []
    roll_rows = []
    shift_dates = {}

    def add_shift(order: tuple, shift_date: str, hours: float) -> None:
        sid = len(shift_rows) + 1
        roll = rng.random()
        result = "finished" if roll < 0.68 else ("partial" if roll < 0.9 else "aborted")
        idle = rng.choice((None, None, 0.0, 0.0, 0.0)) if rng.random() < 0.6 else round(rng.uniform(0.5, 3.5), 1)
        shift_rows.append((sid, rng.choices(halls, weights=weights)[0], order[0], shift_date, hours, idle, result))
        shift_dates[sid] = shift_date
        if result == "aborted":
            return
        for _ in range(rng.randint(0, 2) if result == "partial" else rng.randint(2, 5)):
            roll = rng.random()
            grade = "A" if roll < 0.45 else ("B" if roll < 0.8 else "C")
            tension = (
                None if order_fabric[order[0]] == "canvas" or rng.random() < 0.2 else round(rng.uniform(0.5, 9.5), 2)
            )
            roll_rows.append(
                (
                    len(roll_rows) + 1,
                    sid,
                    f"RL{seed % 7}-{len(roll_rows) + 1:04d}",
                    rng.choice((110, 140, 150, 180)),
                    round(rng.uniform(30.0, 200.0), 1),
                    grade,
                    tension,
                )
            )

    active = [row for row in order_rows if row[6] in ("delivered", "in_production")]
    for order in active:
        hours = rng.choice((8.0, 10.0, 12.0))
        for _ in range(rng.randint(7, 14)):
            add_shift(
                order, rand_date(rng, add_days(order[5], 5), min(add_days(order[5], 420), _TEXTILE_LAST_DAY)), hours
            )
        # Some orders ran a shift exactly 30 and 90 days after they were placed.
        for offset in (30, 90):
            if rng.random() < 0.5 and add_days(order[5], offset) <= _TEXTILE_LAST_DAY:
                add_shift(order, add_days(order[5], offset), hours)
    # A few shifts sit exactly on a window edge.
    for edge in rng.sample(V5_EDGE_DATES, 8):
        eligible = [row for row in active if add_days(row[5], 5) <= edge]
        if eligible:
            order = rng.choice(eligible)
            add_shift(order, edge, rng.choice((8.0, 10.0, 12.0)))

    stoppage_rows = []
    for hall_id in range(1, 6):
        for _ in range(rng.randint(6, 12)):
            stopped = rand_date(rng, "2024-01-08", _TEXTILE_LAST_DAY)
            roll = rng.random()
            cause = (
                "mechanical"
                if roll < 0.35
                else ("yarn_break" if roll < 0.7 else ("power" if roll < 0.9 else "safety"))
            )
            resumed = add_days(stopped, rng.randint(1, 12))
            if resumed > _TEXTILE_LAST_DAY or rng.random() < 0.12:
                resumed = None
            stoppage_rows.append(
                (len(stoppage_rows) + 1, hall_id, stopped, cause, round(rng.uniform(1.0, 36.0), 1), resumed)
            )
    # Hall 1 stopped twice on one day, and a stop sits on a window edge.
    twin = rng.choice([row for row in stoppage_rows if row[1] == 1])
    stoppage_rows.append((len(stoppage_rows) + 1, 1, twin[2], "power", 5.5, None))
    for edge in rng.sample(V5_EDGE_DATES, 4):
        stoppage_rows.append((len(stoppage_rows) + 1, rng.randint(1, 5), edge, "mechanical", 4.0, None))

    check_rows = []
    shift_of_roll = {row[0]: row[1] for row in roll_rows}
    # Weavers 1 to 5 check all along; each of the weavers 6 to 13 checks only during one spell of 2 to 4 months.
    for roll in roll_rows:
        if rng.random() < 0.7:
            continue
        checked = add_days(shift_dates[shift_of_roll[roll[0]]], rng.randint(1, 100))
        if checked > _TEXTILE_LAST_DAY:
            continue
        check_rows.append(
            (
                len(check_rows) + 1,
                roll[0],
                rng.choices(range(1, 6), weights=(8, 8, 6, 6, 5))[0],
                checked,
                round(rng.uniform(3.0, 60.0), 1),
                "light_table" if rng.random() < 0.6 else "hand_feel",
            )
        )
    for weaver_id in range(6, 14):
        spell_start = rand_date(rng, "2024-02-01", "2025-07-15")
        spell_end = min(add_days(spell_start, rng.randint(60, 110)), _TEXTILE_LAST_DAY)
        for _ in range(rng.randint(3, 8)):
            checked = rand_date(rng, spell_start, spell_end)
            rolls = [r for r in roll_rows if shift_dates[shift_of_roll[r[0]]] < checked]
            check_rows.append(
                (
                    len(check_rows) + 1,
                    rng.choice(rolls)[0],
                    weaver_id,
                    checked,
                    round(rng.uniform(3.0, 60.0), 1),
                    "light_table" if rng.random() < 0.6 else "hand_feel",
                )
            )

    # Light checkers, 6 to 13, also check on a window edge.
    for edge in rng.sample(V5_EDGE_DATES, 12):
        rolls = [r for r in roll_rows if shift_dates[shift_of_roll[r[0]]] < edge]
        check_rows.append(
            (
                len(check_rows) + 1,
                rng.choice(rolls)[0],
                rng.randint(6, 13),
                edge,
                round(rng.uniform(3.0, 60.0), 1),
                "hand_feel",
            )
        )

    return join_inserts(
        [
            make_inserts(
                "weaving_halls", ["hall_id", "hall_code", "building", "loom_count", "is_humid_controlled"], hall_rows
            ),
            make_inserts(
                "weavers",
                ["weaver_id", "badge_ref", "skill_grade", "contract_type", "joined_year", "mentor_id"],
                weaver_rows,
            ),
            make_inserts(
                "fabric_orders",
                [
                    "order_id",
                    "lead_weaver_id",
                    "order_code",
                    "fabric_type",
                    "meters_ordered",
                    "placed_date",
                    "order_status",
                ],
                order_rows,
            ),
            make_inserts(
                "loom_shifts",
                ["shift_id", "hall_id", "order_id", "shift_date", "scheduled_hours", "idle_hours", "shift_result"],
                shift_rows,
            ),
            make_inserts(
                "cloth_rolls",
                ["roll_id", "shift_id", "roll_code", "width_cm", "length_m", "quality_grade", "tension_index"],
                roll_rows,
            ),
            make_inserts(
                "hall_stoppages",
                ["stoppage_id", "hall_id", "stopped_date", "cause_class", "hours_down", "resumed_date"],
                stoppage_rows,
            ),
            make_inserts(
                "roll_checks", ["check_id", "roll_id", "weaver_id", "checked_date", "minutes", "method"], check_rows
            ),
        ]
    )


def _textile_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_rolls = pick_variant((10, 9, 10, 8), v)
        min_len = pick_variant((108, 105, 110, 106), v)
        window = _between("s.shift_date", w0, w1)
        gold = (
            f"SELECT h.building, r.width_cm, COUNT(r.roll_id) AS roll_count, ROUND(AVG(r.length_m), 1) AS mean_length_m\n"
            f"FROM cloth_rolls r\n"
            f"JOIN loom_shifts s ON s.shift_id = r.shift_id\n"
            f"JOIN weaving_halls h ON h.hall_id = s.hall_id\n"
            f"WHERE r.quality_grade IN ('A', 'B') AND {window}\n"
            f"GROUP BY h.building, r.width_cm\n"
            f"HAVING COUNT(r.roll_id) >= {min_rolls} AND AVG(r.length_m) >= {min_len}\n"
            f"ORDER BY mean_length_m DESC, h.building ASC, r.width_cm ASC;"
        )
        return RenderedTask(
            question=(
                f"Take the cloth rolls graded 'A' or 'B' whose loom shift has a shift_date from {w0} to {w1}, both "
                f"days included. Group them by the building of the hall and the width_cm of the roll, and keep only "
                f"the groups that hold at least {min_rolls} rolls and whose average length_m, before rounding, is "
                f"{min_len} or more. Return building, width_cm, roll_count and mean_length_m (the average length_m "
                f"rounded to 1 decimal). Sort by mean_length_m as shown, longest first, then by building A to Z, "
                f"then by width_cm from small to large."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("r.quality_grade IN ('A', 'B')", _ANY),
                (window, _ANY),
                (window, _strictly_between("s.shift_date", w0, w1)),
                (f"COUNT(r.roll_id) >= {min_rolls} AND ", ""),
                (f" AND AVG(r.length_m) >= {min_len}", ""),
            ),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        status = pick_variant(("delivered", "in_production", "delivered", "in_production"), v)
        window = _between("s.shift_date", w0, w1)
        gold = (
            f"SELECT CASE WHEN s.shift_date <= date(o.placed_date, '+30 days') THEN 'up_to_30'\n"
            f"            WHEN s.shift_date <= date(o.placed_date, '+90 days') THEN '31_to_90'\n"
            f"            ELSE 'over_90' END AS age_bucket,\n"
            f"       COUNT(s.shift_id) AS shift_count, SUM(s.scheduled_hours) AS scheduled_total\n"
            f"FROM loom_shifts s\n"
            f"JOIN fabric_orders o ON o.order_id = s.order_id\n"
            f"WHERE o.order_status = '{status}' AND {window}\n"
            f"GROUP BY age_bucket\n"
            f"ORDER BY CASE age_bucket WHEN 'up_to_30' THEN 1 WHEN '31_to_90' THEN 2 ELSE 3 END;"
        )
        return RenderedTask(
            question=(
                f"Use the loom shifts of fabric orders with the order_status '{status}' that have a shift_date from "
                f"{w0} to {w1} (limits included). The age of a shift is the number of days between the placed_date "
                f"of its order and the shift_date. Sort each shift into one bucket: 'up_to_30' for an age of 30 days "
                f"or less, '31_to_90' for 31 to 90 days, 'over_90' for more than 90 days. For each bucket that has "
                f"shifts return age_bucket, shift_count and scheduled_total (the sum of scheduled_hours), the "
                f"buckets in the order up_to_30, 31_to_90, over_90."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"o.order_status = '{status}'", _ANY),
                (window, _ANY),
                (window, _strictly_between("s.shift_date", w0, w1)),
                ("s.shift_date <= date(o.placed_date, '+30 days')", "s.shift_date < date(o.placed_date, '+30 days')"),
                ("s.shift_date <= date(o.placed_date, '+90 days')", "s.shift_date < date(o.placed_date, '+90 days')"),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_looms = pick_variant((30, 36, 42, 26), v)
        window = _between("p.stopped_date", w0, w1)
        gold = (
            f"SELECT p.cause_class, COUNT(p.stoppage_id) AS stop_count, COUNT(DISTINCT p.hall_id) AS halls_hit,\n"
            f"       MIN(p.stopped_date) AS first_stop, MAX(p.stopped_date) AS last_stop,\n"
            f"       ROUND(SUM(p.hours_down), 1) AS hours_total\n"
            f"FROM hall_stoppages p\n"
            f"JOIN weaving_halls h ON h.hall_id = p.hall_id\n"
            f"WHERE h.loom_count >= {min_looms} AND {window}\n"
            f"GROUP BY p.cause_class;"
        )
        return RenderedTask(
            question=(
                f"Look at the hall stoppages whose stopped_date lies from {w0} to {w1} (both ends count) in halls "
                f"with a loom_count of {min_looms} or more. For each cause_class give stop_count (stoppages), "
                f"halls_hit (how many different halls had at least one), first_stop and last_stop (the earliest and "
                f"the latest stopped_date) and hours_total (the sum of hours_down, 1 decimal). Columns in this "
                f"order: cause_class, stop_count, halls_hit, first_stop, last_stop, hours_total."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (f"h.loom_count >= {min_looms}", _ANY),
                (window, _ANY),
                (window, _strictly_between("p.stopped_date", w0, w1)),
                ("COUNT(DISTINCT p.hall_id)", "COUNT(p.hall_id)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        window = _between("s.shift_date", s0, s1)
        gold = (
            f"SELECT h.hall_id, h.hall_code, COUNT(s.shift_id) AS finished_shifts,\n"
            f"       COALESCE(MAX(s.shift_date), 'none') AS last_finished\n"
            f"FROM weaving_halls h\n"
            f"LEFT JOIN loom_shifts s ON s.hall_id = h.hall_id AND s.shift_result = 'finished' AND {window}\n"
            f"GROUP BY h.hall_id, h.hall_code\n"
            f"ORDER BY finished_shifts DESC, h.hall_id ASC;"
        )
        return RenderedTask(
            question=(
                f"List every weaving hall, also a hall that ran nothing. finished_shifts is the number of its loom "
                f"shifts with the shift_result 'finished' and a shift_date from {s0} to {s1} (limits included), and "
                f"last_finished is the latest shift_date among those shifts, or the text 'none' when the hall has no "
                f"such shift. Return hall_id, hall_code, finished_shifts, last_finished, with the highest "
                f"finished_shifts first and the lower hall_id first among equals."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("s.shift_result = 'finished'", _ANY),
                (window, _ANY),
                ("s.hall_id = h.hall_id AND s.shift_result", "s.hall_id = h.hall_id\nWHERE s.shift_result"),
                ("COALESCE(MAX(s.shift_date), 'none')", "MAX(s.shift_date)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        (a0, a1), (b0, b1) = pick_variant(V5_PERIOD_PAIRS, v)
        first = _between("c.checked_date", a0, a1)
        second = _between("c.checked_date", b0, b1)
        head = "SELECT w.weaver_id, w.badge_ref\nFROM weavers w\nJOIN roll_checks c ON c.weaver_id = w.weaver_id\n"
        gold = f"{head}WHERE {first}\nEXCEPT\n{head}WHERE {second};"
        return RenderedTask(
            question=(
                f"Find the weavers who checked at least one cloth roll with a checked_date from {a0} to {a1} but "
                f"did not check any roll with a checked_date from {b0} to {b1} (limits of both periods included). "
                f"Return weaver_id and badge_ref, one row per weaver."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("EXCEPT", "INTERSECT"),
                ("EXCEPT", "UNION"),
                (second, _ANY),
            )
            + (f"{head}WHERE {second}\nEXCEPT\n{head}WHERE {first};",),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        gold = (
            f"SELECT o.fabric_type, COUNT(r.roll_id) AS rolls_total,\n"
            f"       SUM(CASE WHEN r.quality_grade = 'A' THEN 1 ELSE 0 END) AS grade_a,\n"
            f"       SUM(CASE WHEN r.quality_grade = 'B' THEN 1 ELSE 0 END) AS grade_b,\n"
            f"       SUM(CASE WHEN r.quality_grade = 'C' THEN 1 ELSE 0 END) AS grade_c,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN r.quality_grade = 'C' THEN 1 ELSE 0 END) / COUNT(r.roll_id), 1) "
            f"AS reject_pct\n"
            f"FROM cloth_rolls r\n"
            f"JOIN loom_shifts s ON s.shift_id = r.shift_id\n"
            f"JOIN fabric_orders o ON o.order_id = s.order_id\n"
            f"WHERE {window}\n"
            f"GROUP BY o.fabric_type\n"
            f"ORDER BY o.fabric_type ASC;"
        )
        return RenderedTask(
            question=(
                f"For every fabric_type that has cloth rolls from loom shifts dated {w0} to {w1} (inclusive), count "
                f"the rolls by quality grade. Return fabric_type, rolls_total (all its rolls), grade_a, grade_b and "
                f"grade_c (the number of rolls with that quality_grade) and reject_pct, the grade 'C' rolls as a "
                f"percentage of rolls_total rounded to 1 decimal. Order by fabric_type, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.shift_date", w0, w1)),
                ("100.0 *", "100 *"),
                (
                    "WHEN r.quality_grade = 'C' THEN 1 ELSE 0 END) / COUNT",
                    "WHEN r.quality_grade = 'B' THEN 1 ELSE 0 END) / COUNT",
                ),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        placed = _between("placed_date", w0, w1)
        checked = _between("checked_date", w0, w1)
        gold = (
            f"WITH oc AS (\n"
            f"    SELECT lead_weaver_id, COUNT(order_id) AS n_orders FROM fabric_orders WHERE {placed} "
            f"GROUP BY lead_weaver_id\n"
            f"),\n"
            f"cc AS (\n"
            f"    SELECT weaver_id, COUNT(check_id) AS n_checks FROM roll_checks WHERE {checked} GROUP BY weaver_id\n"
            f"),\n"
            f"mc AS (\n"
            f"    SELECT mentor_id, COUNT(weaver_id) AS n_mentees FROM weavers GROUP BY mentor_id\n"
            f")\n"
            f"SELECT w.badge_ref, COALESCE(oc.n_orders, 0) AS orders_led, COALESCE(cc.n_checks, 0) AS checks_made,\n"
            f"       COALESCE(mc.n_mentees, 0) AS mentees\n"
            f"FROM weavers w\n"
            f"LEFT JOIN oc ON oc.lead_weaver_id = w.weaver_id\n"
            f"LEFT JOIN cc ON cc.weaver_id = w.weaver_id\n"
            f"LEFT JOIN mc ON mc.mentor_id = w.weaver_id\n"
            f"ORDER BY w.badge_ref ASC;"
        )
        fanned_out = (
            f"SELECT w.badge_ref, COUNT(o.order_id) AS orders_led, COUNT(c.check_id) AS checks_made,\n"
            f"       COUNT(m.weaver_id) AS mentees\n"
            f"FROM weavers w\n"
            f"LEFT JOIN fabric_orders o ON o.lead_weaver_id = w.weaver_id AND o.{placed}\n"
            f"LEFT JOIN roll_checks c ON c.weaver_id = w.weaver_id AND c.{checked}\n"
            f"LEFT JOIN weavers m ON m.mentor_id = w.weaver_id\n"
            f"GROUP BY w.weaver_id, w.badge_ref\n"
            f"ORDER BY w.badge_ref ASC;"
        )
        return RenderedTask(
            question=(
                f"Give one row per weaver, ordered by badge_ref ascending, with three separate counts: orders_led "
                f"(the fabric orders the weaver leads whose placed_date is from {w0} to {w1}, inclusive), "
                f"checks_made (the roll checks of the weaver with a checked_date in that same range) and mentees "
                f"(the weavers whose mentor_id is this weaver, with no date limit). No count may be inflated by "
                f"another, and a weaver with nothing gets 0. Columns: badge_ref, orders_led, checks_made, mentees."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (placed, _ANY), (checked, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        gold = (
            f"WITH ot AS (\n"
            f"    SELECT o.order_id, o.fabric_type, SUM(r.length_m) AS a_meters\n"
            f"    FROM fabric_orders o\n"
            f"    JOIN loom_shifts s ON s.order_id = o.order_id\n"
            f"    JOIN cloth_rolls r ON r.shift_id = s.shift_id\n"
            f"    WHERE r.quality_grade = 'A' AND {window}\n"
            f"    GROUP BY o.order_id, o.fabric_type\n"
            f"),\n"
            f"av AS (\n"
            f"    SELECT order_id, fabric_type, a_meters, AVG(a_meters) OVER (PARTITION BY fabric_type) AS type_avg\n"
            f"    FROM ot\n"
            f")\n"
            f"SELECT order_id, fabric_type, ROUND(a_meters, 1) AS grade_a_m, ROUND(type_avg, 1) AS type_avg_m\n"
            f"FROM av\n"
            f"WHERE a_meters > type_avg\n"
            f"ORDER BY fabric_type ASC, a_meters DESC, order_id ASC;"
        )
        return RenderedTask(
            question=(
                f"For each fabric order, add up the length_m of its grade 'A' cloth rolls from loom shifts dated "
                f"{w0} to {w1} (both days included); orders without such a roll are ignored. Compare each order "
                f"with the average of those sums over the orders of the same fabric_type. Return the orders whose "
                f"sum is strictly above that average: order_id, fabric_type, grade_a_m (the order's sum, 1 "
                f"decimal) and type_avg_m (the fabric_type average, 1 decimal). Comparisons and sorting use the "
                f"unrounded values: fabric_type A to Z, then the larger sum first, then the lower order_id."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("r.quality_grade = 'A' AND ", ""),
                (window, _ANY),
                ("WHERE a_meters > type_avg", "WHERE a_meters >= type_avg"),
                ("OVER (PARTITION BY fabric_type)", "OVER ()"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("p.stopped_date", w0, w1)
        order = "PARTITION BY hall_id ORDER BY stopped_date, stoppage_id"
        gold = (
            f"WITH st AS (\n"
            f"    SELECT p.stoppage_id, p.hall_id, p.stopped_date, p.hours_down\n"
            f"    FROM hall_stoppages p\n"
            f"    WHERE {window}\n"
            f")\n"
            f"SELECT hall_id, stopped_date,\n"
            f"       julianday(stopped_date) - julianday(LAG(stopped_date) OVER ({order})) AS days_since_previous,\n"
            f"       ROUND(SUM(hours_down) OVER ({order} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 1) "
            f"AS cumulative_hours\n"
            f"FROM st\n"
            f"ORDER BY hall_id ASC, stopped_date ASC, stoppage_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Consider only the hall stoppages with a stopped_date from {w0} to {w1} (limits included). Within "
                f"each hall, order them by stopped_date and, for the same date, by stoppage_id. Show hall_id, "
                f"stopped_date, days_since_previous (the days from the previous stoppage of the same hall in this "
                f"selection to this one, NULL for the first of the hall) and cumulative_hours (the running total of "
                f"hours_down of the hall up to and including this stoppage, 1 decimal). Sort the output by "
                f"hall_id, stopped_date and stoppage_id, all ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("p.stopped_date", w0, w1)),
                ("LAG(stopped_date) OVER (PARTITION BY hall_id ORDER BY", "LAG(stopped_date) OVER (ORDER BY"),
                ("SUM(hours_down) OVER (PARTITION BY hall_id ORDER BY", "SUM(hours_down) OVER (ORDER BY"),
            ),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        gold = (
            f"WITH bg AS (\n"
            f"    SELECT h.building, r.quality_grade, SUM(r.length_m) AS grade_m\n"
            f"    FROM cloth_rolls r\n"
            f"    JOIN loom_shifts s ON s.shift_id = r.shift_id\n"
            f"    JOIN weaving_halls h ON h.hall_id = s.hall_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY h.building, r.quality_grade\n"
            f")\n"
            f"SELECT building, quality_grade, ROUND(grade_m, 1) AS grade_meters,\n"
            f"       ROUND(100.0 * grade_m / SUM(grade_m) OVER (PARTITION BY building), 2) AS building_share_pct\n"
            f"FROM bg\n"
            f"ORDER BY building ASC, quality_grade ASC;"
        )
        return RenderedTask(
            question=(
                f"Sum the length_m of the cloth rolls from loom shifts dated {w0} through {w1} (limits included) "
                f"for each pair of hall building and quality_grade. Next to each total show how large it is as a "
                f"percentage of the total of its own building, over all grades. Return building, quality_grade, "
                f"grade_meters (the pair's total, 1 decimal) and building_share_pct (2 decimals), sorted by "
                f"building A to Z and then by quality_grade A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.shift_date", w0, w1)),
                ("OVER (PARTITION BY building)", "OVER ()"),
            ),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        buggy = (
            f"SELECT h.hall_id, h.hall_code, SUM(s.idle_hours) AS idle_total\n"
            f"FROM weaving_halls h\n"
            f"LEFT JOIN loom_shifts s ON s.hall_id = h.hall_id\n"
            f"WHERE s.shift_result = 'partial' AND {window}\n"
            f"GROUP BY h.hall_id, h.hall_code\n"
            f"ORDER BY h.hall_id ASC;"
        )
        gold = (
            f"SELECT h.hall_id, h.hall_code, COALESCE(SUM(s.idle_hours), 0) AS idle_total\n"
            f"FROM weaving_halls h\n"
            f"LEFT JOIN loom_shifts s ON s.hall_id = h.hall_id AND s.shift_result = 'partial' AND {window}\n"
            f"GROUP BY h.hall_id, h.hall_code\n"
            f"ORDER BY h.hall_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below should give each weaving hall its idle_total: the sum of idle_hours over its loom "
                f"shifts with the shift_result 'partial' and a shift_date from {w0} to {w1} (inclusive). Every hall "
                f"has to be listed; a hall without such a shift, or one whose shifts record no idle_hours, shows 0. "
                f"The query drops halls and returns NULL. Fix it and return hall_id, hall_code, idle_total in "
                f"ascending hall_id order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("s.shift_result = 'partial'", _ANY),
                (window, _ANY),
                ("COALESCE(SUM(s.idle_hours), 0)", "SUM(s.idle_hours)"),
            ),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        buggy = (
            f"SELECT h.building, SUM(s.scheduled_hours) AS scheduled_total, COUNT(r.roll_id) AS roll_count\n"
            f"FROM weaving_halls h\n"
            f"JOIN loom_shifts s ON s.hall_id = h.hall_id\n"
            f"JOIN cloth_rolls r ON r.shift_id = s.shift_id\n"
            f"WHERE s.shift_result != 'aborted' AND {window}\n"
            f"GROUP BY h.building\n"
            f"ORDER BY h.building ASC;"
        )
        gold = (
            f"SELECT h.building, SUM(s.scheduled_hours) AS scheduled_total,\n"
            f"       SUM((SELECT COUNT(*) FROM cloth_rolls r WHERE r.shift_id = s.shift_id)) AS roll_count\n"
            f"FROM weaving_halls h\n"
            f"JOIN loom_shifts s ON s.hall_id = h.hall_id\n"
            f"WHERE s.shift_result != 'aborted' AND {window}\n"
            f"GROUP BY h.building\n"
            f"ORDER BY h.building ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below overstates scheduled_total. Over the loom shifts that are not 'aborted' and have a "
                f"shift_date from {w0} to {w1} (both included), each building's scheduled_total has to add the "
                f"scheduled_hours of every shift exactly once, however many rolls the shift produced, and a shift "
                f"without any roll still counts its hours. roll_count is the number of cloth rolls from those "
                f"shifts. Repair the query and return building, scheduled_total, roll_count in building order, A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("s.shift_result != 'aborted'", _ANY),
                (window, _ANY),
                (
                    "SUM((SELECT COUNT(*) FROM cloth_rolls r WHERE r.shift_id = s.shift_id))",
                    "SUM((SELECT COUNT(*) FROM cloth_rolls r WHERE r.shift_id = s.shift_id AND r.quality_grade != 'C'))",
                ),
            ),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.shift_date", w0, w1)
        buggy = (
            f"SELECT o.fabric_type, COUNT(*) AS measured_rolls, ROUND(SUM(r.tension_index) / COUNT(*), 2) AS mean_tension\n"
            f"FROM cloth_rolls r\n"
            f"JOIN loom_shifts s ON s.shift_id = r.shift_id\n"
            f"JOIN fabric_orders o ON o.order_id = s.order_id\n"
            f"WHERE {window}\n"
            f"GROUP BY o.fabric_type\n"
            f"ORDER BY o.fabric_type ASC;"
        )
        gold = (
            f"SELECT o.fabric_type, COUNT(r.tension_index) AS measured_rolls, ROUND(AVG(r.tension_index), 2) AS mean_tension\n"
            f"FROM cloth_rolls r\n"
            f"JOIN loom_shifts s ON s.shift_id = r.shift_id\n"
            f"JOIN fabric_orders o ON o.order_id = s.order_id\n"
            f"WHERE {window}\n"
            f"GROUP BY o.fabric_type\n"
            f"ORDER BY o.fabric_type ASC;"
        )
        return RenderedTask(
            question=(
                f"For the cloth rolls from loom shifts dated {w0} to {w1} (limits included), the query below should "
                f"report per fabric_type how many rolls have a tension_index and their mean tension_index, 2 "
                f"decimals. It counts every roll and divides by that count, so unmeasured rolls pull the mean down. "
                f"measured_rolls must count only rolls with a tension_index, and mean_tension must average only "
                f"those (empty when none is measured). A fabric_type with rolls in the range stays listed. Fix it; "
                f"return fabric_type, measured_rolls, mean_tension in fabric_type order, A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.shift_date", w0, w1)),
                (f"WHERE {window}", f"WHERE {window} AND r.tension_index IS NOT NULL"),
            ),
        )

    return [
        TaskSpec(
            "m1_building_width_rolls",
            "moderate",
            "join_having",
            True,
            "Group A and B rolls by building and width; filter the groups with HAVING on count and average.",
            m1,
        ),
        TaskSpec(
            "m2_shift_age_bucket",
            "moderate",
            "date_arithmetic",
            True,
            "Bucket each shift by its age with date(placed_date, '+N days') or a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_cause_stop_spread",
            "moderate",
            "filter_agg",
            False,
            "COUNT(DISTINCT hall_id) with MIN and MAX of the date; filter on the hall's loom_count.",
            m3,
        ),
        TaskSpec(
            "h1_hall_finished_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the shift filters in the LEFT JOIN ON clause; COALESCE the latest date to 'none'.",
            h1,
        ),
        TaskSpec(
            "h2_weavers_early_not_late",
            "hard",
            "left_join_antijoin",
            False,
            "Weavers of the first period except the weavers of the second (EXCEPT or an anti-join).",
            h2,
        ),
        TaskSpec(
            "h3_fabric_grade_pivot",
            "hard",
            "conditional_agg",
            True,
            "SUM(CASE ...) once per grade, plus the percentage of grade C.",
            h3,
        ),
        TaskSpec(
            "h4_weaver_orders_checks_mentees",
            "hard",
            "preagg_fanout",
            True,
            "Count orders, checks and mentees per weaver in three subqueries, then LEFT JOIN them.",
            h4,
        ),
        TaskSpec(
            "x1_type_orders_above_average",
            "extra_hard",
            "window_cte",
            True,
            "Sum meters per order first, then compare with AVG() OVER (PARTITION BY fabric_type).",
            x1,
        ),
        TaskSpec(
            "x2_hall_stop_gap_running",
            "extra_hard",
            "window_lag_running",
            True,
            "LAG and a running SUM, both partitioned by hall and ordered by date and id.",
            x2,
        ),
        TaskSpec(
            "x3_building_grade_share",
            "extra_hard",
            "share_of_total",
            True,
            "Sum meters per building and grade, divide by SUM() OVER (PARTITION BY building).",
            x3,
        ),
        TaskSpec(
            "b1_hall_idle_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the shift filters from WHERE into the LEFT JOIN ON and COALESCE the sum.",
            b1,
        ),
        TaskSpec(
            "b2_building_hours_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count rolls per shift (subquery or pre-aggregation) so scheduled_hours is added once.",
            b2,
        ),
        TaskSpec(
            "b3_fabric_tension_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(r.tension_index) and AVG(r.tension_index) instead of COUNT(*).",
            b3,
        ),
    ]


# =============================================================================
# QUARRY OPERATIONS
# =============================================================================

_QUARRY_DDL = """CREATE TABLE quarry_benches (
    bench_id INTEGER PRIMARY KEY,
    bench_code TEXT NOT NULL,
    pit_name TEXT NOT NULL,
    elevation_m INTEGER NOT NULL,
    is_blasting_zone INTEGER NOT NULL
);

CREATE TABLE haul_operators (
    operator_id INTEGER PRIMARY KEY,
    badge_no TEXT NOT NULL,
    licence_class TEXT NOT NULL,
    employer TEXT NOT NULL,
    hired_year INTEGER NOT NULL
);

CREATE TABLE haul_trucks (
    truck_id INTEGER PRIMARY KEY,
    fleet_no TEXT NOT NULL,
    model_class TEXT NOT NULL,
    payload_t REAL NOT NULL,
    commissioned_year INTEGER NOT NULL
);

CREATE TABLE blast_plans (
    plan_id INTEGER PRIMARY KEY,
    bench_id INTEGER NOT NULL REFERENCES quarry_benches(bench_id),
    planned_date TEXT NOT NULL,
    explosive_kg REAL NOT NULL,
    plan_status TEXT NOT NULL,
    fired_date TEXT
);

CREATE TABLE ore_loads (
    load_id INTEGER PRIMARY KEY,
    bench_id INTEGER NOT NULL REFERENCES quarry_benches(bench_id),
    operator_id INTEGER NOT NULL REFERENCES haul_operators(operator_id),
    truck_id INTEGER NOT NULL REFERENCES haul_trucks(truck_id),
    load_date TEXT NOT NULL,
    material TEXT NOT NULL,
    tonnes REAL NOT NULL,
    moisture_pct REAL
);

CREATE TABLE assay_samples (
    sample_id INTEGER PRIMARY KEY,
    load_id INTEGER NOT NULL REFERENCES ore_loads(load_id),
    sampled_date TEXT NOT NULL,
    lab TEXT NOT NULL,
    grade_pct REAL,
    verdict TEXT NOT NULL
);

CREATE TABLE bench_closures (
    closure_id INTEGER PRIMARY KEY,
    bench_id INTEGER NOT NULL REFERENCES quarry_benches(bench_id),
    closed_date TEXT NOT NULL,
    reason TEXT NOT NULL,
    hours_closed REAL NOT NULL,
    reopened_date TEXT
);"""

_QUARRY_LAST_DAY = "2025-11-27"
_QUARRY_PIT_MATERIALS = {
    "Northface": ("limestone", "limestone", "granite"),
    "Eastcut": ("sandstone", "gravel", "limestone"),
    "Deep Pit": ("granite", "granite", "gravel"),
}


def _quarry_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 5201)
    # Bench 8 is mothballed: no load, no blast plan and no closure.
    bench_rows = [
        (1, f"QB-1{seed % 7}", "Northface", 210, 1),
        (2, f"QB-2{seed % 7}", "Northface", 195, 0),
        (3, f"QB-3{seed % 7}", "Northface", 180, 1),
        (4, f"QB-4{seed % 7}", "Eastcut", 160, 0),
        (5, f"QB-5{seed % 7}", "Eastcut", 150, 1),
        (6, f"QB-6{seed % 7}", "Deep Pit", 95, 1),
        (7, f"QB-7{seed % 7}", "Deep Pit", 80, 0),
        (8, f"QB-8{seed % 7}", "Deep Pit", 65, 0),
    ]
    pit_of_bench = {row[0]: row[2] for row in bench_rows}
    # Operators 17 and 18 have never hauled a load.
    operator_rows = [
        (
            oid,
            f"HO{seed % 13:02d}{oid:03d}",
            rng.choice(("A", "B", "B", "C")),
            rng.choice(("direct", "direct", "contractor")),
            rng.randint(2002, 2024),
        )
        for oid in range(1, 19)
    ]
    # Truck 8 has never hauled a load.
    truck_rows = [
        (1, f"HT-{seed % 9}1", "rigid_40t", 40.0, 2016),
        (2, f"HT-{seed % 9}2", "rigid_40t", 40.0, 2019),
        (3, f"HT-{seed % 9}3", "rigid_60t", 60.0, 2018),
        (4, f"HT-{seed % 9}4", "rigid_60t", 60.0, 2021),
        (5, f"HT-{seed % 9}5", "articulated", 30.0, 2020),
        (6, f"HT-{seed % 9}6", "articulated", 30.0, 2023),
        (7, f"HT-{seed % 9}7", "rigid_60t", 60.0, 2024),
        (8, f"HT-{seed % 9}8", "rigid_40t", 40.0, 2015),
    ]
    payload = {row[0]: row[3] for row in truck_rows}

    bench_weights = {1: 12, 2: 8, 3: 14, 4: 10, 5: 16, 6: 12, 7: 6}
    benches = tuple(bench_weights)
    weights = tuple(bench_weights.values())
    drafts = []
    for _ in range(430):
        drafts.append(rand_date(rng, "2024-01-08", _QUARRY_LAST_DAY))
    # A few loads sit exactly on a window edge.
    drafts.extend(rng.sample(V5_EDGE_DATES, 10))
    load_rows = []
    for load_date in sorted(drafts):
        bench_id = rng.choices(benches, weights=weights)[0]
        truck_id = rng.randint(1, 7)
        tonnes = round(payload[truck_id] * rng.uniform(0.55, 1.12), 1)
        moisture = None if rng.random() < 0.3 else round(rng.uniform(1.0, 9.0), 1)
        load_rows.append(
            (
                len(load_rows) + 1,
                bench_id,
                rng.randint(1, 16),
                truck_id,
                load_date,
                rng.choice(_QUARRY_PIT_MATERIALS[pit_of_bench[bench_id]]),
                tonnes,
                moisture,
            )
        )

    sample_rows = []
    for load in load_rows:
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            # Gravel is only screened, never graded.
            grade = None if load[5] == "gravel" or rng.random() < 0.15 else round(rng.uniform(20.0, 95.0), 1)
            verdict = (
                "pending" if grade is None else ("pass" if grade >= 60 else ("marginal" if grade >= 45 else "fail"))
            )
            sample_rows.append(
                (
                    len(sample_rows) + 1,
                    load[0],
                    add_days(load[4], rng.randint(0, 4)),
                    "internal" if rng.random() < 0.6 else "external",
                    grade,
                    verdict,
                )
            )

    # A few samples are taken exactly on a window edge.
    for edge in rng.sample(V5_EDGE_DATES, 8):
        loads = [row for row in load_rows if row[4] <= edge and row[5] != "gravel"]
        sample_rows.append(
            (len(sample_rows) + 1, rng.choice(loads)[0], edge, "internal", round(rng.uniform(20.0, 95.0), 1), "pass")
        )

    plan_rows = []
    for bench_id in range(1, 8):
        for _ in range(rng.randint(5, 10)):
            planned = rand_date(rng, "2024-01-08", "2025-11-10")
            roll = rng.random()
            status = "fired" if roll < 0.6 else ("postponed" if roll < 0.85 else "cancelled")
            fired = add_days(planned, rng.randint(0, 9)) if status == "fired" else None
            plan_rows.append(
                (len(plan_rows) + 1, bench_id, planned, rng.choice((450.0, 800.0, 1200.0, 2000.0)), status, fired)
            )
    for edge in rng.sample(V5_EDGE_DATES, 6):
        plan_rows.append((len(plan_rows) + 1, rng.randint(1, 7), edge, 800.0, "fired", add_days(edge, 2)))

    closure_rows = []
    for bench_id in range(1, 8):
        for _ in range(rng.randint(2, 6)):
            closed = rand_date(rng, "2024-01-08", _QUARRY_LAST_DAY)
            roll = rng.random()
            reason = (
                "rockfall"
                if roll < 0.3
                else ("flooding" if roll < 0.5 else ("inspection" if roll < 0.8 else "blast_exclusion"))
            )
            reopened = add_days(closed, rng.randint(1, 8))
            if reopened > _QUARRY_LAST_DAY or rng.random() < 0.1:
                reopened = None
            closure_rows.append(
                (len(closure_rows) + 1, bench_id, closed, reason, round(rng.uniform(2.0, 60.0), 1), reopened)
            )
    for edge in rng.sample(V5_EDGE_DATES, 5):
        closure_rows.append((len(closure_rows) + 1, rng.randint(1, 7), edge, "inspection", 6.0, None))

    return join_inserts(
        [
            make_inserts(
                "quarry_benches", ["bench_id", "bench_code", "pit_name", "elevation_m", "is_blasting_zone"], bench_rows
            ),
            make_inserts(
                "haul_operators", ["operator_id", "badge_no", "licence_class", "employer", "hired_year"], operator_rows
            ),
            make_inserts(
                "haul_trucks", ["truck_id", "fleet_no", "model_class", "payload_t", "commissioned_year"], truck_rows
            ),
            make_inserts(
                "blast_plans",
                ["plan_id", "bench_id", "planned_date", "explosive_kg", "plan_status", "fired_date"],
                plan_rows,
            ),
            make_inserts(
                "ore_loads",
                [
                    "load_id",
                    "bench_id",
                    "operator_id",
                    "truck_id",
                    "load_date",
                    "material",
                    "tonnes",
                    "moisture_pct",
                ],
                load_rows,
            ),
            make_inserts(
                "assay_samples", ["sample_id", "load_id", "sampled_date", "lab", "grade_pct", "verdict"], sample_rows
            ),
            make_inserts(
                "bench_closures",
                ["closure_id", "bench_id", "closed_date", "reason", "hours_closed", "reopened_date"],
                closure_rows,
            ),
        ]
    )


def _quarry_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_ops = pick_variant((13, 12, 13, 12), v)
        min_t = pick_variant((700, 750, 650, 720), v)
        window = _between("l.load_date", w0, w1)
        gold = (
            f"SELECT b.pit_name, l.material, COUNT(DISTINCT l.operator_id) AS operator_count,\n"
            f"       COUNT(l.load_id) AS load_count, ROUND(SUM(l.tonnes), 1) AS tonnes_total\n"
            f"FROM ore_loads l\n"
            f"JOIN quarry_benches b ON b.bench_id = l.bench_id\n"
            f"WHERE {window}\n"
            f"GROUP BY b.pit_name, l.material\n"
            f"HAVING COUNT(DISTINCT l.operator_id) >= {min_ops} AND SUM(l.tonnes) >= {min_t}\n"
            f"ORDER BY tonnes_total DESC, b.pit_name ASC, l.material ASC;"
        )
        return RenderedTask(
            question=(
                f"Over the ore loads hauled from {w0} to {w1} (load_date, both ends inclusive), form one group for "
                f"each pit_name and material, taking the pit from the bench of the load. A group is reported only "
                f"if loads of at least {min_ops} different operators are in it and its tonnes add up to {min_t} or "
                f"more. For the reported groups return pit_name, material, operator_count (different operators), "
                f"load_count, and tonnes_total (the sum of tonnes, 1 decimal). The largest tonnes_total as shown "
                f"comes first; equal totals follow pit_name and then material, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("l.load_date", w0, w1)),
                (f"COUNT(DISTINCT l.operator_id) >= {min_ops} AND ", ""),
                (f" AND SUM(l.tonnes) >= {min_t}", ""),
                (f"COUNT(DISTINCT l.operator_id) >= {min_ops}", f"COUNT(l.operator_id) >= {min_ops}"),
            ),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        material = pick_variant(("limestone", "granite", "gravel", "limestone"), v)
        window = _between("l.load_date", w0, w1)
        gold = (
            f"SELECT CAST(strftime('%w', l.load_date) AS INTEGER) AS weekday_num,\n"
            f"       COUNT(l.load_id) AS load_count, ROUND(SUM(l.tonnes), 1) AS tonnes_total\n"
            f"FROM ore_loads l\n"
            f"JOIN haul_trucks t ON t.truck_id = l.truck_id\n"
            f"WHERE l.material = '{material}' AND t.model_class != 'articulated' AND {window}\n"
            f"GROUP BY weekday_num\n"
            f"ORDER BY weekday_num ASC;"
        )
        return RenderedTask(
            question=(
                f"Count the loads of {material} hauled between {w0} and {w1} (load_date, limits included) by trucks "
                f"whose model_class is not 'articulated', for each day of the week. The day of the week is an "
                f"integer weekday_num from 0 (Sunday) to 6 (Saturday), taken from the load_date. Return "
                f"weekday_num, load_count and tonnes_total (the sum of tonnes, 1 decimal) for every weekday that "
                f"has loads, in ascending weekday_num."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"l.material = '{material}' AND ", ""),
                ("t.model_class != 'articulated' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("l.load_date", w0, w1)),
                ("strftime('%w', l.load_date)", "strftime('%u', l.load_date)"),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        zone = pick_variant((0, 1, 0, 1), v)
        window = _between("a.sampled_date", w0, w1)
        gold = (
            f"SELECT a.lab, l.material, COUNT(a.sample_id) AS samples_taken, COUNT(a.grade_pct) AS samples_graded,\n"
            f"       ROUND(AVG(a.grade_pct), 2) AS mean_grade, MAX(a.grade_pct) AS best_grade\n"
            f"FROM assay_samples a\n"
            f"JOIN ore_loads l ON l.load_id = a.load_id\n"
            f"JOIN quarry_benches b ON b.bench_id = l.bench_id\n"
            f"WHERE b.is_blasting_zone = {zone} AND {window}\n"
            f"GROUP BY a.lab, l.material;"
        )
        return RenderedTask(
            question=(
                f"For the assay samples with a sampled_date from {w0} to {w1} (both days count) that belong to "
                f"loads from benches with is_blasting_zone = {zone}, give one row per lab and material of the "
                f"load: samples_taken (all samples), samples_graded (samples that have a grade_pct), mean_grade "
                f"(average grade_pct, 2 decimals) and best_grade (the highest grade_pct). Columns in this order: "
                f"lab, material, samples_taken, samples_graded, mean_grade, best_grade."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (f"b.is_blasting_zone = {zone} AND ", ""),
                (window, _ANY),
                (window, _strictly_between("a.sampled_date", w0, w1)),
                ("COUNT(a.grade_pct)", "COUNT(a.sample_id)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        material = pick_variant(("granite", "limestone", "gravel", "sandstone"), v)
        window = _between("l.load_date", s0, s1)
        gold = (
            f"SELECT b.bench_id, b.bench_code, COUNT(l.load_id) AS load_count,\n"
            f"       COALESCE(ROUND(AVG(l.tonnes), 1), 0) AS avg_load_t\n"
            f"FROM quarry_benches b\n"
            f"LEFT JOIN ore_loads l ON l.bench_id = b.bench_id AND l.material = '{material}' AND {window}\n"
            f"GROUP BY b.bench_id, b.bench_code\n"
            f"ORDER BY load_count DESC, b.bench_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Show all benches, including benches that hauled no {material}. load_count is the number of ore "
                f"loads of {material} from the bench with a load_date between {s0} and {s1} (inclusive); "
                f"avg_load_t is the mean tonnes of those loads rounded to 1 decimal, and 0 for a bench without "
                f"such a load. Return bench_id, bench_code, load_count, avg_load_t with the highest load_count "
                f"first and the lower bench_id first among equal counts."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"l.material = '{material}'", _ANY),
                (window, _ANY),
                (
                    f"l.bench_id = b.bench_id AND l.material = '{material}'",
                    f"l.bench_id = b.bench_id\nWHERE l.material = '{material}'",
                ),
                ("COALESCE(ROUND(AVG(l.tonnes), 1), 0)", "ROUND(AVG(l.tonnes), 1)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        window = _between("l.load_date", s0, s1)
        gold = (
            f"SELECT o.operator_id, o.badge_no\n"
            f"FROM haul_operators o\n"
            f"WHERE EXISTS (SELECT 1 FROM ore_loads l WHERE l.operator_id = o.operator_id AND {window})\n"
            f"  AND NOT EXISTS (\n"
            f"      SELECT 1 FROM ore_loads l\n"
            f"      JOIN assay_samples a ON a.load_id = l.load_id\n"
            f"      WHERE l.operator_id = o.operator_id AND {window} AND a.verdict = 'fail'\n"
            f"  );"
        )
        return RenderedTask(
            question=(
                f"Which operators hauled at least one load with a load_date from {s0} to {s1} (inclusive) and had "
                f"no load in that period with an assay sample whose verdict is 'fail'? Loads without any sample "
                f"count as clean. Return operator_id and badge_no."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (
                    "WHERE EXISTS (SELECT 1 FROM ore_loads l WHERE l.operator_id = o.operator_id AND "
                    + window
                    + ")\n  AND ",
                    "WHERE ",
                ),
                ("a.verdict = 'fail'", "a.verdict != 'pass'"),
                ("AND " + window + " AND a.verdict", "AND a.verdict"),
                ("AND NOT EXISTS", "AND EXISTS"),
            ),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        wet = pick_variant((5.0, 6.0, 5.5, 6.5), v)
        window = _between("l.load_date", w0, w1)
        over = "SUM(CASE WHEN l.tonnes > t.payload_t THEN 1 ELSE 0 END)"
        gold = (
            f"SELECT t.model_class, COUNT(l.load_id) AS load_count, {over} AS overweight_loads,\n"
            f"       ROUND(100.0 * {over} / COUNT(l.load_id), 1) AS overweight_pct,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN l.moisture_pct >= {wet} THEN 1 ELSE 0 END) / COUNT(l.moisture_pct), 1) "
            f"AS wet_pct\n"
            f"FROM ore_loads l\n"
            f"JOIN haul_trucks t ON t.truck_id = l.truck_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.model_class\n"
            f"ORDER BY t.model_class ASC;"
        )
        return RenderedTask(
            question=(
                f"For each truck model_class look at its loads with a load_date from {w0} to {w1} (inclusive). A "
                f"load is overweight when its tonnes are above the payload_t of its truck. Return model_class, "
                f"load_count, overweight_loads (the overweight loads), overweight_pct (overweight_loads as a "
                f"percentage of load_count, 1 decimal) and wet_pct. wet_pct looks only at the loads that have a "
                f"moisture_pct reading and gives, to 1 decimal, the percentage of them with a moisture_pct of "
                f"{wet} or higher; loads without a reading are left out of it entirely. Sort by model_class, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("l.load_date", w0, w1)),
                ("/ COUNT(l.moisture_pct)", "/ COUNT(l.load_id)"),
                (f"l.moisture_pct >= {wet}", f"l.moisture_pct > {wet}"),
                ("l.tonnes > t.payload_t", "l.tonnes >= t.payload_t"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        hauled = _between("l.load_date", w0, w1)
        closed = _between("c.closed_date", w0, w1)
        gold = (
            f"SELECT b.bench_code,\n"
            f"       COALESCE((SELECT ROUND(SUM(l.tonnes), 1) FROM ore_loads l WHERE l.bench_id = b.bench_id AND {hauled}), 0) "
            f"AS tonnes_hauled,\n"
            f"       COALESCE((SELECT ROUND(SUM(c.hours_closed), 1) FROM bench_closures c WHERE c.bench_id = b.bench_id "
            f"AND {closed}), 0) AS hours_closed\n"
            f"FROM quarry_benches b\n"
            f"ORDER BY b.bench_code ASC;"
        )
        fanned_out = (
            f"SELECT b.bench_code, COALESCE(ROUND(SUM(l.tonnes), 1), 0) AS tonnes_hauled,\n"
            f"       COALESCE(ROUND(SUM(c.hours_closed), 1), 0) AS hours_closed\n"
            f"FROM quarry_benches b\n"
            f"LEFT JOIN ore_loads l ON l.bench_id = b.bench_id AND {hauled}\n"
            f"LEFT JOIN bench_closures c ON c.bench_id = b.bench_id AND {closed}\n"
            f"GROUP BY b.bench_id, b.bench_code\n"
            f"ORDER BY b.bench_code ASC;"
        )
        return RenderedTask(
            question=(
                f"One row for every bench, in ascending bench_code order. tonnes_hauled is the total tonnes of the "
                f"ore loads of the bench with a load_date from {w0} to {w1} (limits included) and hours_closed is "
                f"the total hours_closed of the bench's closures with a closed_date in the same range; both are "
                f"rounded to 1 decimal, 0 when the bench has none, and neither total may be repeated because of "
                f"the other table. Columns: bench_code, tonnes_hauled, hours_closed."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (hauled, _ANY),
                (closed, _ANY),
                (hauled, _strictly_between("l.load_date", w0, w1)),
            )
            + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        level = pick_variant((2, 3, 2, 3), v)
        window = _between("l.load_date", w0, w1)
        gold = (
            f"WITH oc AS (\n"
            f"    SELECT b.pit_name, l.operator_id, COUNT(l.load_id) AS load_count\n"
            f"    FROM ore_loads l\n"
            f"    JOIN quarry_benches b ON b.bench_id = l.bench_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY b.pit_name, l.operator_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT pit_name, operator_id, load_count,\n"
            f"           DENSE_RANK() OVER (PARTITION BY pit_name ORDER BY load_count DESC) AS level_no\n"
            f"    FROM oc\n"
            f")\n"
            f"SELECT pit_name, operator_id, load_count\n"
            f"FROM rk\n"
            f"WHERE level_no = {level}\n"
            f"ORDER BY pit_name ASC, operator_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Count the ore loads of each operator in each pit, using loads with a load_date from {w0} to "
                f"{w1} (both dates included) and the pit of the load's bench. Inside one pit, line up the "
                f"different load counts from the highest down. For each pit return the operators whose count is "
                f"number {level} in that line (number 1 is the highest count), so that all operators with that "
                f"same count are returned. Columns: pit_name, operator_id, load_count, sorted by pit_name and then "
                f"operator_id, ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("l.load_date", w0, w1)),
                ("DENSE_RANK() OVER", "RANK() OVER"),
                ("DENSE_RANK() OVER", "ROW_NUMBER() OVER"),
                ("PARTITION BY pit_name ", ""),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        material = pick_variant(("limestone", "granite", "gravel", "limestone"), v)
        window = _between("l.load_date", w0, w1)
        gold = (
            f"WITH ms AS (\n"
            f"    SELECT substr(l.load_date, 1, 7) AS load_month, SUM(l.tonnes) AS month_t\n"
            f"    FROM ore_loads l\n"
            f"    WHERE l.material = '{material}' AND {window}\n"
            f"    GROUP BY substr(l.load_date, 1, 7)\n"
            f")\n"
            f"SELECT load_month, ROUND(month_t, 1) AS month_tonnes,\n"
            f"       ROUND(LEAD(month_t) OVER (ORDER BY load_month), 1) AS next_month_tonnes,\n"
            f"       ROUND(AVG(month_t) OVER (ORDER BY load_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 1) "
            f"AS moving_avg_3\n"
            f"FROM ms\n"
            f"ORDER BY load_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Total the tonnes of the {material} ore loads with a load_date from {w0} to {w1} (inclusive) for "
                f"each calendar month of the load_date (YYYY-MM). Months without such loads do not appear. For "
                f"each listed month give month_tonnes, next_month_tonnes (the total of the month listed directly "
                f"after it, NULL on the last row) and moving_avg_3 (the mean of its own total and the totals of "
                f"up to two listed months before it). All three figures are rounded to 1 decimal. Columns: "
                f"load_month, month_tonnes, next_month_tonnes, moving_avg_3, earliest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"l.material = '{material}' AND ", ""),
                (window, _ANY),
                ("LEAD(month_t)", "LAG(month_t)"),
                ("2 PRECEDING", "1 PRECEDING"),
            ),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        employer = pick_variant(("direct", "contractor", "direct", "contractor"), v)
        window = _between("l.load_date", w0, w1)
        gold = (
            f"WITH ot AS (\n"
            f"    SELECT l.operator_id, SUM(l.tonnes) AS op_t\n"
            f"    FROM ore_loads l\n"
            f"    JOIN haul_operators o ON o.operator_id = l.operator_id\n"
            f"    WHERE o.employer = '{employer}' AND {window}\n"
            f"    GROUP BY l.operator_id\n"
            f")\n"
            f"SELECT operator_id, ROUND(op_t, 1) AS operator_tonnes,\n"
            f"       ROUND(100.0 * op_t / SUM(op_t) OVER (), 2) AS share_pct,\n"
            f"       ROUND(100.0 * SUM(op_t) OVER (ORDER BY op_t DESC, operator_id ROWS BETWEEN UNBOUNDED PRECEDING "
            f"AND CURRENT ROW) / SUM(op_t) OVER (), 2) AS cumulative_pct\n"
            f"FROM ot\n"
            f"ORDER BY op_t DESC, operator_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Only operators whose employer is '{employer}' take part, and only their loads with a load_date "
                f"from {w0} to {w1} (limits included). Sum the tonnes per operator, then order the operators from "
                f"the largest sum to the smallest (equal sums: lower operator_id first). Return operator_id, "
                f"operator_tonnes (the sum, 1 decimal), share_pct (the operator's sum as a percentage of the sum "
                f"of all taking-part operators, 2 decimals) and cumulative_pct (the share_pct of this operator "
                f"plus the operators listed above it, computed from unrounded sums and rounded to 2 decimals), in "
                f"that order of listing."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"o.employer = '{employer}' AND ", ""),
                (window, _ANY),
                ("ORDER BY op_t DESC, operator_id ROWS", "ORDER BY operator_id ROWS"),
                (
                    "100.0 * op_t / SUM(op_t) OVER ()",
                    "100.0 * op_t / SUM(op_t) OVER (ORDER BY op_t DESC, operator_id)",
                ),
            ),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("p.planned_date", w0, w1)
        buggy = (
            f"SELECT b.bench_id, b.bench_code, COUNT(p.plan_id) AS fired_plans, SUM(p.explosive_kg) AS explosive_kg_total\n"
            f"FROM quarry_benches b\n"
            f"LEFT JOIN blast_plans p ON p.bench_id = b.bench_id\n"
            f"WHERE p.plan_status = 'fired' AND {window}\n"
            f"GROUP BY b.bench_id, b.bench_code\n"
            f"ORDER BY b.bench_id ASC;"
        )
        gold = (
            f"SELECT b.bench_id, b.bench_code, COUNT(p.plan_id) AS fired_plans,\n"
            f"       COALESCE(SUM(p.explosive_kg), 0) AS explosive_kg_total\n"
            f"FROM quarry_benches b\n"
            f"LEFT JOIN blast_plans p ON p.bench_id = b.bench_id AND p.plan_status = 'fired' AND {window}\n"
            f"GROUP BY b.bench_id, b.bench_code\n"
            f"ORDER BY b.bench_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below is supposed to list every bench with fired_plans, the number of its blast plans "
                f"with the plan_status 'fired' and a planned_date from {w0} to {w1} (inclusive), and "
                f"explosive_kg_total, the sum of explosive_kg of those plans. A bench without such a plan must "
                f"still appear, with 0 in both columns, but the query leaves it out. Repair it and return "
                f"bench_id, bench_code, fired_plans, explosive_kg_total in ascending bench_id order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("p.plan_status = 'fired'", _ANY),
                (window, _ANY),
                ("COALESCE(SUM(p.explosive_kg), 0)", "SUM(p.explosive_kg)"),
            ),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("l.load_date", w0, w1)
        buggy = (
            f"SELECT l.material, ROUND(SUM(l.tonnes), 1) AS tonnes_total, COUNT(a.sample_id) AS samples_taken\n"
            f"FROM ore_loads l\n"
            f"JOIN assay_samples a ON a.load_id = l.load_id\n"
            f"WHERE {window}\n"
            f"GROUP BY l.material\n"
            f"ORDER BY l.material ASC;"
        )
        gold = (
            f"WITH sc AS (\n"
            f"    SELECT load_id, COUNT(sample_id) AS n_samples FROM assay_samples GROUP BY load_id\n"
            f")\n"
            f"SELECT l.material, ROUND(SUM(l.tonnes), 1) AS tonnes_total, COALESCE(SUM(sc.n_samples), 0) AS samples_taken\n"
            f"FROM ore_loads l\n"
            f"LEFT JOIN sc ON sc.load_id = l.load_id\n"
            f"WHERE {window}\n"
            f"GROUP BY l.material\n"
            f"ORDER BY l.material ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below gives wrong tonnes_total values. For the ore loads with a load_date from {w0} to "
                f"{w1} (both included), tonnes_total of a material must add the tonnes of every load exactly once, "
                f"however many assay samples it has, and a load with no sample still counts. samples_taken is the "
                f"number of assay samples of those loads, whatever their sampled_date. Correct the query; return "
                f"material, tonnes_total (1 decimal), samples_taken ordered by material, A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), ("LEFT JOIN sc", "JOIN sc")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("a.sampled_date", w0, w1)
        buggy = (
            f"SELECT l.material, COUNT(*) AS graded_samples, ROUND(AVG(COALESCE(a.grade_pct, 0)), 2) AS mean_grade\n"
            f"FROM assay_samples a\n"
            f"JOIN ore_loads l ON l.load_id = a.load_id\n"
            f"WHERE {window}\n"
            f"GROUP BY l.material\n"
            f"ORDER BY l.material ASC;"
        )
        gold = (
            f"SELECT l.material, COUNT(a.grade_pct) AS graded_samples, ROUND(AVG(a.grade_pct), 2) AS mean_grade\n"
            f"FROM assay_samples a\n"
            f"JOIN ore_loads l ON l.load_id = a.load_id\n"
            f"WHERE {window}\n"
            f"GROUP BY l.material\n"
            f"ORDER BY l.material ASC;"
        )
        return RenderedTask(
            question=(
                f"Among the assay samples with a sampled_date from {w0} to {w1} (inclusive), the query below should "
                f"report for each material of the load the number of graded samples and their mean grade_pct. A "
                f"sample whose grade_pct is NULL has no result yet and must be left out of both figures, but the "
                f"query counts it and averages it in as 0. Fix the query. Return material, graded_samples, "
                f"mean_grade (2 decimals) ordered by material from A to Z; a material that has samples in the "
                f"range is always listed."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("a.sampled_date", w0, w1)),
                (f"WHERE {window}", f"WHERE {window} AND a.grade_pct IS NOT NULL"),
            ),
        )

    return [
        TaskSpec(
            "m1_pit_material_groups",
            "moderate",
            "join_having",
            True,
            "Group loads by pit and material; HAVING on COUNT(DISTINCT operator_id) and on SUM(tonnes).",
            m1,
        ),
        TaskSpec(
            "m2_weekday_loads",
            "moderate",
            "date_arithmetic",
            True,
            "Take the weekday with CAST(strftime('%w', load_date) AS INTEGER); filter on the truck's model_class.",
            m2,
        ),
        TaskSpec(
            "m3_lab_material_grades",
            "moderate",
            "filter_agg",
            False,
            "COUNT(a.grade_pct) skips ungraded samples; filter on the bench's is_blasting_zone.",
            m3,
        ),
        TaskSpec(
            "h1_bench_material_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the load filters in the LEFT JOIN ON clause; COALESCE the rounded average to 0.",
            h1,
        ),
        TaskSpec(
            "h2_operators_clean_period",
            "hard",
            "left_join_antijoin",
            False,
            "EXISTS for the loads of the period, NOT EXISTS for a failed sample on those loads.",
            h2,
        ),
        TaskSpec(
            "h3_model_overweight_wet",
            "hard",
            "conditional_agg",
            True,
            "Two conditional sums, each divided by its own count: COUNT(load_id) and COUNT(moisture_pct).",
            h3,
        ),
        TaskSpec(
            "h4_bench_hauled_closed",
            "hard",
            "preagg_fanout",
            True,
            "Total loads and closures per bench in separate subqueries, not in one join.",
            h4,
        ),
        TaskSpec(
            "x1_pit_kth_load_level",
            "extra_hard",
            "window_cte",
            True,
            "Count loads per operator and pit first, then DENSE_RANK within the pit and keep the wanted level.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_lead_moving",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then LEAD and AVG over ROWS BETWEEN 2 PRECEDING AND CURRENT ROW.",
            x2,
        ),
        TaskSpec(
            "x3_operator_cumulative_share",
            "extra_hard",
            "share_of_total",
            True,
            "Share is op_t / SUM() OVER (); the cumulative share needs a running SUM in descending order.",
            x3,
        ),
        TaskSpec(
            "b1_bench_blast_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the plan filters from WHERE into the LEFT JOIN ON and COALESCE the sum.",
            b1,
        ),
        TaskSpec(
            "b2_material_assay_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count samples per load, then LEFT JOIN it to ore_loads.",
            b2,
        ),
        TaskSpec(
            "b3_material_grade_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(a.grade_pct) and AVG(a.grade_pct) instead of COUNT(*) and AVG(COALESCE(...)).",
            b3,
        ),
    ]


# =============================================================================
# FIRE RESCUE
# =============================================================================

_FIRE_DDL = """CREATE TABLE fire_stations (
    station_id INTEGER PRIMARY KEY,
    station_code TEXT NOT NULL,
    district TEXT NOT NULL,
    bays INTEGER NOT NULL,
    is_volunteer INTEGER NOT NULL
);

CREATE TABLE apparatus (
    unit_id INTEGER PRIMARY KEY,
    unit_call TEXT NOT NULL,
    unit_type TEXT NOT NULL,
    station_id INTEGER NOT NULL REFERENCES fire_stations(station_id),
    commissioned_year INTEGER NOT NULL,
    crew_size INTEGER NOT NULL
);

CREATE TABLE responders (
    responder_id INTEGER PRIMARY KEY,
    badge_code TEXT NOT NULL,
    rank_name TEXT NOT NULL,
    home_station_id INTEGER NOT NULL REFERENCES fire_stations(station_id),
    hired_year INTEGER NOT NULL
);

CREATE TABLE incident_reports (
    incident_id INTEGER PRIMARY KEY,
    call_date TEXT NOT NULL,
    incident_type TEXT NOT NULL,
    severity INTEGER NOT NULL,
    district TEXT NOT NULL,
    est_loss_eur REAL,
    closed_date TEXT
);

CREATE TABLE dispatches (
    dispatch_id INTEGER PRIMARY KEY,
    incident_id INTEGER NOT NULL REFERENCES incident_reports(incident_id),
    unit_id INTEGER NOT NULL REFERENCES apparatus(unit_id),
    dispatched_date TEXT NOT NULL,
    response_min REAL,
    outcome TEXT NOT NULL
);

CREATE TABLE crew_attendance (
    attendance_id INTEGER PRIMARY KEY,
    dispatch_id INTEGER NOT NULL REFERENCES dispatches(dispatch_id),
    responder_id INTEGER NOT NULL REFERENCES responders(responder_id),
    duty_role TEXT NOT NULL,
    minutes_on_scene REAL
);

CREATE TABLE unit_downtime (
    downtime_id INTEGER PRIMARY KEY,
    unit_id INTEGER NOT NULL REFERENCES apparatus(unit_id),
    down_date TEXT NOT NULL,
    reason TEXT NOT NULL,
    hours_down REAL NOT NULL,
    returned_date TEXT
);"""

_FIRE_LAST_DAY = "2025-11-26"
_FIRE_TYPES = ("structure_fire", "vehicle_crash", "medical", "alarm", "hazmat", "wildfire")
_FIRE_TYPE_WEIGHTS = (12, 22, 30, 20, 6, 10)


def _fire_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 5301)
    # Station 7 houses no apparatus. Station 5 is the only one in Ridge.
    station_rows = [
        (1, f"FS-1{seed % 4}", "Harbor", 4, 0),
        (2, f"FS-2{seed % 4}", "Harbor", 3, 1),
        (3, f"FS-3{seed % 4}", "Midtown", 5, 0),
        (4, f"FS-4{seed % 4}", "Midtown", 2, 1),
        (5, f"FS-5{seed % 4}", "Ridge", 3, 1),
        (6, f"FS-6{seed % 4}", "Valley", 4, 0),
        (7, f"FS-7{seed % 4}", "Valley", 2, 1),
    ]
    district_of_station = {row[0]: row[2] for row in station_rows}
    unit_specs = (
        ("E1", "engine", 1),
        ("L1", "ladder", 1),
        ("A1", "ambulance", 1),
        ("E2", "engine", 2),
        ("A2", "ambulance", 2),
        ("E3", "engine", 3),
        ("L3", "ladder", 3),
        ("A3", "ambulance", 3),
        ("E4", "engine", 4),
        ("R4", "rescue", 4),
        ("E5", "engine", 5),
        ("A5", "ambulance", 5),
        ("E6", "engine", 6),
        ("L6", "ladder", 6),
        ("A6", "ambulance", 6),
    )
    unit_rows = [
        (uid, f"{call}-{seed % 9}", unit_type, station, rng.randint(2008, 2024), rng.choice((3, 4, 5, 6)))
        for uid, (call, unit_type, station) in enumerate(unit_specs, start=1)
    ]
    # Unit 15 is never dispatched, and ladders and the rescue unit are called out rarely.
    dispatchable = tuple(range(1, 15))
    call_weight = {"engine": 10.0, "ambulance": 8.0, "ladder": 0.7, "rescue": 0.5}
    weight_of_unit = {row[0]: call_weight[row[2]] for row in unit_rows}
    units_by_district: dict[str, list[int]] = {}
    for row in unit_rows[:14]:
        units_by_district.setdefault(district_of_station[row[3]], []).append(row[0])

    # Responders 18 to 20 never attend an incident.
    responder_rows = [
        (
            rid,
            f"FR{seed % 12:02d}-{rid:03d}",
            rng.choice(("firefighter", "firefighter", "paramedic", "lieutenant", "captain")),
            rng.randint(1, 7),
            rng.randint(1999, 2024),
        )
        for rid in range(1, 21)
    ]

    drafts = [rand_date(rng, "2024-01-05", _FIRE_LAST_DAY) for _ in range(330)]
    drafts.extend(rng.sample(V5_EDGE_DATES, 10))
    incident_rows = []
    for call_date in sorted(drafts):
        kind = rng.choices(_FIRE_TYPES, weights=_FIRE_TYPE_WEIGHTS)[0]
        loss = (
            None
            if kind in ("medical", "alarm") or rng.random() < 0.15
            else rng.choice((2000.0, 5000.0, 12000.0, 30000.0, 80000.0, 250000.0))
        )
        closed = add_days(call_date, rng.randint(0, 40))
        if closed > _FIRE_LAST_DAY or rng.random() < 0.12:
            closed = None
        incident_rows.append(
            (
                len(incident_rows) + 1,
                call_date,
                kind,
                rng.choices((1, 2, 3, 4), weights=(30, 35, 25, 10))[0],
                rng.choice(("Harbor", "Midtown", "Midtown", "Ridge", "Valley")),
                loss,
                closed,
            )
        )

    dispatch_rows = []
    attendance_rows = []

    def add_dispatch(incident: tuple, unit_id: int, outcome: str | None = None) -> None:
        did = len(dispatch_rows) + 1
        roll = rng.random()
        outcome = outcome or ("completed" if roll < 0.78 else ("stood_down" if roll < 0.92 else "cancelled_en_route"))
        # A unit that was stood down may already have arrived; a cancelled one never did.
        arrived = rng.random() < (0.95 if outcome == "completed" else (0.5 if outcome == "stood_down" else 0.0))
        response = round(rng.uniform(2.5, 18.0), 1) if arrived else None
        dispatch_rows.append((did, incident[0], unit_id, incident[1], response, outcome))
        # About one completed dispatch in twelve has no crew record.
        if outcome != "completed" or rng.random() < 0.08:
            return
        for slot, responder in enumerate(rng.sample(range(1, 18), rng.randint(2, 4))):
            minutes = None if rng.random() < 0.1 else round(rng.uniform(10.0, 240.0), 1)
            attendance_rows.append(
                (
                    len(attendance_rows) + 1,
                    did,
                    responder,
                    "officer" if slot == 0 else ("driver" if slot == 1 else "crew"),
                    minutes,
                )
            )

    for incident in incident_rows:
        local = units_by_district[incident[4]]
        for _ in range(rng.randint(1, 2) + (1 if incident[3] >= 3 else 0)):
            pool = local if rng.random() < 0.8 else dispatchable
            add_dispatch(incident, rng.choices(pool, weights=[weight_of_unit[u] for u in pool])[0])
    # On the last day of each long window one unit answers two calls.
    for last_day in (w1 for _, w1 in V5_WINDOWS):
        unit = rng.choice(dispatchable)
        for _ in range(2):
            incident = (len(incident_rows) + 1, last_day, "structure_fire", 3, "Midtown", 12000.0, None)
            incident_rows.append(incident)
            add_dispatch(incident, unit, "completed")

    downtime_rows = []
    for unit_id in range(1, 16):
        for _ in range(rng.randint(3, 7)):
            down = rand_date(rng, "2024-01-08", _FIRE_LAST_DAY)
            roll = rng.random()
            reason = (
                "maintenance"
                if roll < 0.45
                else ("breakdown" if roll < 0.75 else ("crew_shortage" if roll < 0.9 else "accident"))
            )
            returned = add_days(down, rng.randint(1, 9))
            if returned > _FIRE_LAST_DAY or rng.random() < 0.1:
                returned = None
            downtime_rows.append(
                (len(downtime_rows) + 1, unit_id, down, reason, round(rng.uniform(2.0, 72.0), 1), returned)
            )
    for edge in rng.sample(V5_EDGE_DATES, 6):
        downtime_rows.append(
            (len(downtime_rows) + 1, rng.randint(1, 14), edge, rng.choice(("breakdown", "maintenance")), 8.0, None)
        )

    return join_inserts(
        [
            make_inserts(
                "fire_stations", ["station_id", "station_code", "district", "bays", "is_volunteer"], station_rows
            ),
            make_inserts(
                "apparatus",
                ["unit_id", "unit_call", "unit_type", "station_id", "commissioned_year", "crew_size"],
                unit_rows,
            ),
            make_inserts(
                "responders",
                ["responder_id", "badge_code", "rank_name", "home_station_id", "hired_year"],
                responder_rows,
            ),
            make_inserts(
                "incident_reports",
                ["incident_id", "call_date", "incident_type", "severity", "district", "est_loss_eur", "closed_date"],
                incident_rows,
            ),
            make_inserts(
                "dispatches",
                ["dispatch_id", "incident_id", "unit_id", "dispatched_date", "response_min", "outcome"],
                dispatch_rows,
            ),
            make_inserts(
                "crew_attendance",
                ["attendance_id", "dispatch_id", "responder_id", "duty_role", "minutes_on_scene"],
                attendance_rows,
            ),
            make_inserts(
                "unit_downtime",
                ["downtime_id", "unit_id", "down_date", "reason", "hours_down", "returned_date"],
                downtime_rows,
            ),
        ]
    )


def _fire_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_n = pick_variant((12, 14, 12, 15), v)
        outer = _between("d.dispatched_date", w0, w1)
        inner = _between("x.dispatched_date", w0, w1)
        gold = (
            f"SELECT i.district, a.unit_type, COUNT(d.dispatch_id) AS dispatch_count,\n"
            f"       ROUND(AVG(d.response_min), 1) AS avg_response_min\n"
            f"FROM dispatches d\n"
            f"JOIN incident_reports i ON i.incident_id = d.incident_id\n"
            f"JOIN apparatus a ON a.unit_id = d.unit_id\n"
            f"WHERE {outer}\n"
            f"GROUP BY i.district, a.unit_type\n"
            f"HAVING COUNT(d.dispatch_id) >= {min_n}\n"
            f"   AND AVG(d.response_min) > (SELECT AVG(x.response_min) FROM dispatches x WHERE {inner})\n"
            f"ORDER BY avg_response_min DESC, i.district ASC, a.unit_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Among the dispatches with a dispatched_date from {w0} to {w1} (both days inclusive), group by the "
                f"district of the incident and the unit_type of the dispatched unit. Keep a group only when it holds "
                f"at least {min_n} dispatches and its mean response_min is higher than the mean response_min of all "
                f"dispatches in that same date range. A dispatch without a response_min counts as a dispatch but "
                f"stays out of every mean. Return district, unit_type, dispatch_count and avg_response_min (the "
                f"group's mean, 1 decimal), with the highest avg_response_min as shown first, then district and "
                f"unit_type, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (outer, _ANY),
                (outer, _strictly_between("d.dispatched_date", w0, w1)),
                (inner, _ANY),
                (f"HAVING COUNT(d.dispatch_id) >= {min_n}\n   AND ", "HAVING "),
                (f"   AND AVG(d.response_min) > (SELECT AVG(x.response_min) FROM dispatches x WHERE {inner})", ""),
            ),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_sev = pick_variant((2, 2, 3, 2), v)
        slow = pick_variant((10, 14, 10, 14), v)
        window = _between("i.call_date", w0, w1)
        gap = "julianday(i.closed_date) - julianday(i.call_date)"
        gold = (
            f"SELECT i.incident_type, COUNT(i.incident_id) AS closed_count,\n"
            f"       ROUND(AVG({gap}), 1) AS avg_days_to_close,\n"
            f"       MAX({gap}) AS longest_days,\n"
            f"       SUM(CASE WHEN {gap} > {slow} THEN 1 ELSE 0 END) AS slow_count\n"
            f"FROM incident_reports i\n"
            f"WHERE i.closed_date IS NOT NULL AND i.severity >= {min_sev} AND {window}\n"
            f"GROUP BY i.incident_type;"
        )
        return RenderedTask(
            question=(
                f"Only incident reports that have a closed_date, a severity of {min_sev} or more and a call_date "
                f"from {w0} to {w1} (inclusive) are used. The days to close of an incident are the days from "
                f"call_date to closed_date. For each incident_type return closed_count, avg_days_to_close (mean, 1 "
                f"decimal), longest_days (largest value) and slow_count (incidents that took more than {slow} "
                f"days). Columns: incident_type, closed_count, avg_days_to_close, longest_days, slow_count."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("i.closed_date IS NOT NULL AND ", ""),
                (f"i.severity >= {min_sev} AND ", ""),
                (window, _ANY),
                (window, _strictly_between("i.call_date", w0, w1)),
                (f"> {slow} THEN", f">= {slow} THEN"),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        sev = pick_variant((2, 3, 2, 3), v)
        kinds = pick_variant(
            (
                ("structure_fire", "wildfire"),
                ("structure_fire", "hazmat", "vehicle_crash"),
                ("wildfire", "hazmat", "vehicle_crash"),
                ("structure_fire", "wildfire", "hazmat"),
            ),
            v,
        )
        kind_list = ", ".join(f"'{k}'" for k in kinds)
        kind_text = ", ".join(f"'{k}'" for k in kinds[:-1]) + f" and '{kinds[-1]}'"
        window = _between("i.call_date", w0, w1)
        gold = (
            f"SELECT i.district, COUNT(i.incident_id) AS incident_count, COUNT(i.est_loss_eur) AS loss_known,\n"
            f"       SUM(i.est_loss_eur) AS loss_total, MAX(i.est_loss_eur) AS biggest_loss\n"
            f"FROM incident_reports i\n"
            f"WHERE i.severity >= {sev} AND i.incident_type IN ({kind_list}) AND {window}\n"
            f"GROUP BY i.district;"
        )
        return RenderedTask(
            question=(
                f"For incident reports of the types {kind_text} with a severity of at least {sev} and a call_date "
                f"between {w0} and {w1} (limits included), report one row per district: incident_count (all of "
                f"them), loss_known (those with an est_loss_eur), loss_total (the sum of est_loss_eur, empty when "
                f"no loss is known) and biggest_loss (the highest est_loss_eur). Columns in this order: district, "
                f"incident_count, loss_known, loss_total, biggest_loss."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (f"i.severity >= {sev} AND ", ""),
                (f"i.incident_type IN ({kind_list}) AND ", ""),
                (window, _ANY),
                (window, _strictly_between("i.call_date", w0, w1)),
                ("COUNT(i.est_loss_eur)", "COUNT(i.incident_id)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        reasons = pick_variant(
            (("breakdown", "accident"), ("maintenance",), ("crew_shortage", "accident"), ("breakdown", "maintenance")),
            v,
        )
        reason_list = ", ".join(f"'{r}'" for r in reasons)
        reason_text = " or ".join(f"'{r}'" for r in reasons)
        window = _between("dt.down_date", w0, w1)
        gold = (
            f"SELECT s.station_id, s.station_code, COUNT(DISTINCT a.unit_id) AS unit_count,\n"
            f"       COALESCE(ROUND(SUM(dt.hours_down), 1), 0) AS lost_hours\n"
            f"FROM fire_stations s\n"
            f"LEFT JOIN apparatus a ON a.station_id = s.station_id\n"
            f"LEFT JOIN unit_downtime dt ON dt.unit_id = a.unit_id AND dt.reason IN ({reason_list}) AND {window}\n"
            f"GROUP BY s.station_id, s.station_code\n"
            f"ORDER BY lost_hours DESC, s.station_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Every fire station has to appear, also a station with no apparatus. unit_count is the number of "
                f"apparatus the station owns, whatever happened to them. lost_hours is the total hours_down of "
                f"downtime records of those apparatus whose reason is {reason_text} and whose down_date lies from "
                f"{w0} to {w1} (inclusive), rounded to 1 decimal, and 0 when there is none. Return station_id, "
                f"station_code, unit_count, lost_hours with the largest lost_hours as shown first and the lower "
                f"station_id first among equals."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"dt.reason IN ({reason_list}) AND ", ""),
                (window, _ANY),
                ("COUNT(DISTINCT a.unit_id)", "COUNT(a.unit_id)"),
                ("COALESCE(ROUND(SUM(dt.hours_down), 1), 0)", "ROUND(SUM(dt.hours_down), 1)"),
                (
                    f"dt.unit_id = a.unit_id AND dt.reason IN ({reason_list}) AND {window}",
                    f"dt.unit_id = a.unit_id\nWHERE dt.reason IN ({reason_list}) AND {window}",
                ),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        kind = pick_variant(("ladder", "ladder", "rescue", "ladder"), v)
        window = _between("d.dispatched_date", s0, s1)
        gold = (
            f"SELECT s.station_id, s.station_code\n"
            f"FROM fire_stations s\n"
            f"LEFT JOIN (\n"
            f"    SELECT a.station_id\n"
            f"    FROM apparatus a\n"
            f"    JOIN dispatches d ON d.unit_id = a.unit_id\n"
            f"    WHERE a.unit_type = '{kind}' AND {window}\n"
            f") busy ON busy.station_id = s.station_id\n"
            f"WHERE busy.station_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"List the fire stations that sent no apparatus of the unit_type '{kind}' to any dispatch with a "
                f"dispatched_date from {s0} to {s1} (limits included). A station that owns no '{kind}' at all "
                f"belongs in the list too. Return station_id and station_code."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (f"a.unit_type = '{kind}' AND ", ""),
                (window, _ANY),
                ("WHERE busy.station_id IS NULL", "WHERE busy.station_id IS NOT NULL"),
            )
            + (
                f"SELECT s.station_id, s.station_code\n"
                f"FROM fire_stations s\n"
                f"JOIN apparatus a ON a.station_id = s.station_id AND a.unit_type = '{kind}'\n"
                f"WHERE NOT EXISTS (SELECT 1 FROM dispatches d WHERE d.unit_id = a.unit_id AND {window});",
            ),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        fast, slow = pick_variant(((5, 10), (6, 12), (5, 9), (6, 11)), v)
        window = _between("d.dispatched_date", w0, w1)
        gold = (
            f"SELECT i.incident_type, COUNT(d.dispatch_id) AS dispatch_count,\n"
            f"       SUM(CASE WHEN d.response_min IS NULL THEN 1 ELSE 0 END) AS unrecorded,\n"
            f"       SUM(CASE WHEN d.response_min <= {fast} THEN 1 ELSE 0 END) AS fast,\n"
            f"       SUM(CASE WHEN d.response_min > {fast} AND d.response_min <= {slow} THEN 1 ELSE 0 END) AS moderate,\n"
            f"       SUM(CASE WHEN d.response_min > {slow} THEN 1 ELSE 0 END) AS slow\n"
            f"FROM dispatches d\n"
            f"JOIN incident_reports i ON i.incident_id = d.incident_id\n"
            f"WHERE {window}\n"
            f"GROUP BY i.incident_type\n"
            f"ORDER BY i.incident_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Split the dispatches with a dispatched_date from {w0} to {w1} (both days included) by the "
                f"incident_type of their incident and by speed. A dispatch is 'fast' when its response_min is "
                f"{fast} or less, 'moderate' when it is above {fast} and at most {slow}, 'slow' when it is above "
                f"{slow}, and 'unrecorded' when response_min is NULL. Return incident_type, dispatch_count (all "
                f"dispatches), then the four counts in the columns unrecorded, fast, moderate, slow. Order by "
                f"incident_type, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("d.dispatched_date", w0, w1)),
                (f"d.response_min <= {fast} THEN", f"d.response_min < {fast} THEN"),
                (f"d.response_min <= {slow} THEN", f"d.response_min < {slow} THEN"),
                (f"d.response_min > {slow} THEN", f"d.response_min >= {slow} THEN"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        win_x = _between("x.dispatched_date", w0, w1)
        win_d = _between("d.dispatched_date", w0, w1)
        win_t = _between("t.down_date", w0, w1)
        gold = (
            f"WITH dc AS (\n"
            f"    SELECT x.unit_id, COUNT(x.dispatch_id) AS n_disp FROM dispatches x WHERE {win_x} GROUP BY x.unit_id\n"
            f"),\n"
            f"cm AS (\n"
            f"    SELECT d.unit_id, SUM(c.minutes_on_scene) AS crew_min\n"
            f"    FROM dispatches d\n"
            f"    JOIN crew_attendance c ON c.dispatch_id = d.dispatch_id\n"
            f"    WHERE {win_d}\n"
            f"    GROUP BY d.unit_id\n"
            f"),\n"
            f"dh AS (\n"
            f"    SELECT t.unit_id, SUM(t.hours_down) AS down_h FROM unit_downtime t WHERE {win_t} GROUP BY t.unit_id\n"
            f")\n"
            f"SELECT a.unit_call, COALESCE(dc.n_disp, 0) AS dispatch_count, COALESCE(ROUND(cm.crew_min, 1), 0) AS "
            f"crew_minutes,\n"
            f"       COALESCE(ROUND(dh.down_h, 1), 0) AS down_hours\n"
            f"FROM apparatus a\n"
            f"LEFT JOIN dc ON dc.unit_id = a.unit_id\n"
            f"LEFT JOIN cm ON cm.unit_id = a.unit_id\n"
            f"LEFT JOIN dh ON dh.unit_id = a.unit_id\n"
            f"ORDER BY a.unit_call ASC;"
        )
        fanned_out = (
            f"SELECT a.unit_call, COUNT(d.dispatch_id) AS dispatch_count, COALESCE(ROUND(SUM(c.minutes_on_scene), 1), 0) "
            f"AS crew_minutes,\n"
            f"       COALESCE(ROUND(SUM(t.hours_down), 1), 0) AS down_hours\n"
            f"FROM apparatus a\n"
            f"LEFT JOIN dispatches d ON d.unit_id = a.unit_id AND {win_d}\n"
            f"LEFT JOIN crew_attendance c ON c.dispatch_id = d.dispatch_id\n"
            f"LEFT JOIN unit_downtime t ON t.unit_id = a.unit_id AND {win_t}\n"
            f"GROUP BY a.unit_id, a.unit_call\n"
            f"ORDER BY a.unit_call ASC;"
        )
        return RenderedTask(
            question=(
                f"Give every apparatus one row, ordered by unit_call ascending, with three separate totals for the "
                f"range {w0} to {w1} (both days included): dispatch_count (its dispatches with a dispatched_date in "
                f"the range), crew_minutes (the sum of minutes_on_scene of the crew attendance of those dispatches, "
                f"1 decimal) and down_hours (the sum of hours_down of its downtime records with a down_date in the "
                f"range, 1 decimal). Each total counts a record once, a total without records is 0, and no total "
                f"depends on the others. Columns: unit_call, dispatch_count, crew_minutes, down_hours."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (win_x, _ANY), (win_d, _ANY), (win_t, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("d.dispatched_date", w0, w1)
        gold = (
            f"WITH ld AS (\n"
            f"    SELECT d.unit_id, d.dispatch_id, d.dispatched_date, i.incident_type, i.severity,\n"
            f"           ROW_NUMBER() OVER (PARTITION BY d.unit_id ORDER BY d.dispatched_date DESC, d.dispatch_id DESC) "
            f"AS rn\n"
            f"    FROM dispatches d\n"
            f"    JOIN incident_reports i ON i.incident_id = d.incident_id\n"
            f"    WHERE d.outcome = 'completed' AND {window}\n"
            f")\n"
            f"SELECT a.unit_call, ld.dispatch_id, ld.dispatched_date, ld.incident_type, ld.severity\n"
            f"FROM ld\n"
            f"JOIN apparatus a ON a.unit_id = ld.unit_id\n"
            f"WHERE ld.rn = 1\n"
            f"ORDER BY a.unit_call ASC;"
        )
        return RenderedTask(
            question=(
                f"Only dispatches with the outcome 'completed' and a dispatched_date from {w0} to {w1} (limits "
                f"included) count. For each apparatus that has at least one, find its latest dispatch: the one "
                f"with the latest dispatched_date, and when a unit has several on that date, the one with the "
                f"highest dispatch_id. Return unit_call, dispatch_id, dispatched_date, and the incident_type and "
                f"severity of the incident of that dispatch, ordered by unit_call ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.outcome = 'completed' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("d.dispatched_date", w0, w1)),
                ("d.dispatched_date DESC, d.dispatch_id DESC", "d.dispatched_date DESC, d.dispatch_id ASC"),
                ("d.dispatched_date DESC, d.dispatch_id DESC", "d.dispatched_date ASC, d.dispatch_id ASC"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("i.call_date", w0, w1)
        order = "PARTITION BY i.district ORDER BY i.call_date, i.incident_id"
        gold = (
            f"WITH ev AS (\n"
            f"    SELECT i.district, i.incident_id, i.call_date, i.est_loss_eur,\n"
            f"           MAX(i.est_loss_eur) OVER ({order} ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) "
            f"AS previous_best\n"
            f"    FROM incident_reports i\n"
            f"    WHERE i.est_loss_eur IS NOT NULL AND {window}\n"
            f")\n"
            f"SELECT district, incident_id, call_date, est_loss_eur, previous_best\n"
            f"FROM ev\n"
            f"WHERE previous_best IS NULL OR est_loss_eur > previous_best\n"
            f"ORDER BY district ASC, call_date ASC, incident_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Take the incident reports that have an est_loss_eur and a call_date from {w0} to {w1} (both days "
                f"included). Inside each district, line them up by call_date and, for one date, by incident_id. An "
                f"incident sets a record when its est_loss_eur is strictly higher than the est_loss_eur of every "
                f"earlier incident of that district in this selection; the first incident of a district always "
                f"sets one. Return only the record-setting incidents: district, incident_id, call_date, "
                f"est_loss_eur and previous_best (the highest est_loss_eur among the earlier incidents of the "
                f"district, NULL for the first). Sort by district, call_date and incident_id, ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("i.call_date", w0, w1)),
                ("est_loss_eur > previous_best", "est_loss_eur >= previous_best"),
                ("OVER (PARTITION BY i.district ORDER BY", "OVER (ORDER BY"),
                ("AND 1 PRECEDING", "AND CURRENT ROW"),
            ),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_minutes = pick_variant((8000, 10000, 9000, 7500), v)
        window = _between("d.dispatched_date", w0, w1)
        body = (
            f"    SELECT i.incident_type, SUM(c.minutes_on_scene) AS type_min\n"
            f"    FROM crew_attendance c\n"
            f"    JOIN dispatches d ON d.dispatch_id = c.dispatch_id\n"
            f"    JOIN incident_reports i ON i.incident_id = d.incident_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY i.incident_type\n"
        )
        gold = (
            f"WITH tm AS (\n{body}),\n"
            f"sh AS (\n"
            f"    SELECT incident_type, type_min, 100.0 * type_min / SUM(type_min) OVER () AS share FROM tm\n"
            f")\n"
            f"SELECT incident_type, ROUND(type_min, 1) AS minutes_total, ROUND(share, 2) AS share_pct\n"
            f"FROM sh\n"
            f"WHERE type_min >= {min_minutes}\n"
            f"ORDER BY type_min DESC, incident_type ASC;"
        )
        filtered_first = (
            f"WITH tm AS (\n{body}    HAVING SUM(c.minutes_on_scene) >= {min_minutes}\n),\n"
            f"sh AS (\n"
            f"    SELECT incident_type, type_min, 100.0 * type_min / SUM(type_min) OVER () AS share FROM tm\n"
            f")\n"
            f"SELECT incident_type, ROUND(type_min, 1) AS minutes_total, ROUND(share, 2) AS share_pct\n"
            f"FROM sh\n"
            f"ORDER BY type_min DESC, incident_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Add up the minutes_on_scene of all crew attendance records of dispatches with a dispatched_date "
                f"from {w0} to {w1} (inclusive), for each incident_type of the dispatch's incident. The share of a "
                f"type is its minutes as a percentage of the minutes of all types in that range, including the "
                f"types that are not listed below. List only the types with {min_minutes} minutes or more: "
                f"incident_type, minutes_total (1 decimal) and share_pct (2 decimals), the largest unrounded "
                f"total first, equal totals by incident_type from A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), (window, _strictly_between("d.dispatched_date", w0, w1)))
            + (filtered_first,),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("d.dispatched_date", w0, w1)
        buggy = (
            f"SELECT r.responder_id, r.badge_code, COUNT(d.dispatch_id) AS attended, SUM(c.minutes_on_scene) AS minutes_total\n"
            f"FROM responders r\n"
            f"LEFT JOIN crew_attendance c ON c.responder_id = r.responder_id\n"
            f"LEFT JOIN dispatches d ON d.dispatch_id = c.dispatch_id\n"
            f"WHERE {window}\n"
            f"GROUP BY r.responder_id, r.badge_code\n"
            f"ORDER BY r.responder_id ASC;"
        )
        gold = (
            f"SELECT r.responder_id, r.badge_code, COUNT(x.attendance_id) AS attended,\n"
            f"       COALESCE(SUM(x.minutes_on_scene), 0) AS minutes_total\n"
            f"FROM responders r\n"
            f"LEFT JOIN (\n"
            f"    SELECT c.attendance_id, c.responder_id, c.minutes_on_scene\n"
            f"    FROM crew_attendance c\n"
            f"    JOIN dispatches d ON d.dispatch_id = c.dispatch_id\n"
            f"    WHERE {window}\n"
            f") x ON x.responder_id = r.responder_id\n"
            f"GROUP BY r.responder_id, r.badge_code\n"
            f"ORDER BY r.responder_id ASC;"
        )
        half_fixed = (
            f"SELECT r.responder_id, r.badge_code, COUNT(d.dispatch_id) AS attended,\n"
            f"       COALESCE(SUM(c.minutes_on_scene), 0) AS minutes_total\n"
            f"FROM responders r\n"
            f"LEFT JOIN crew_attendance c ON c.responder_id = r.responder_id\n"
            f"LEFT JOIN dispatches d ON d.dispatch_id = c.dispatch_id AND {window}\n"
            f"GROUP BY r.responder_id, r.badge_code\n"
            f"ORDER BY r.responder_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below should list every responder with attended, the number of their crew attendance "
                f"records that belong to a dispatch with a dispatched_date from {w0} to {w1} (inclusive), and "
                f"minutes_total, the sum of minutes_on_scene over those same records (0 if there is none). A "
                f"responder with no such record has to stay in the result with 0 and 0, but the query drops them. "
                f"Correct it and return responder_id, badge_code, attended, minutes_total in ascending responder_id "
                f"order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), ("COALESCE(SUM(x.minutes_on_scene), 0)", "SUM(x.minutes_on_scene)"))
            + (half_fixed,),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("d.dispatched_date", w0, w1)
        buggy = (
            f"SELECT s.station_code, ROUND(AVG(d.response_min), 1) AS avg_response_min, COUNT(c.attendance_id) AS crew_sent\n"
            f"FROM fire_stations s\n"
            f"JOIN apparatus a ON a.station_id = s.station_id\n"
            f"JOIN dispatches d ON d.unit_id = a.unit_id\n"
            f"JOIN crew_attendance c ON c.dispatch_id = d.dispatch_id\n"
            f"WHERE {window}\n"
            f"GROUP BY s.station_id, s.station_code\n"
            f"ORDER BY s.station_code ASC;"
        )
        gold = (
            f"WITH da AS (\n"
            f"    SELECT a.station_id, AVG(d.response_min) AS avg_r\n"
            f"    FROM apparatus a\n"
            f"    JOIN dispatches d ON d.unit_id = a.unit_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY a.station_id\n"
            f"),\n"
            f"ca AS (\n"
            f"    SELECT a.station_id, COUNT(c.attendance_id) AS n_crew\n"
            f"    FROM apparatus a\n"
            f"    JOIN dispatches d ON d.unit_id = a.unit_id\n"
            f"    JOIN crew_attendance c ON c.dispatch_id = d.dispatch_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY a.station_id\n"
            f")\n"
            f"SELECT s.station_code, ROUND(da.avg_r, 1) AS avg_response_min, COALESCE(ca.n_crew, 0) AS crew_sent\n"
            f"FROM fire_stations s\n"
            f"JOIN da ON da.station_id = s.station_id\n"
            f"LEFT JOIN ca ON ca.station_id = s.station_id\n"
            f"ORDER BY s.station_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For the dispatches with a dispatched_date from {w0} to {w1} (inclusive), the query below should "
                f"report per fire station, through the station of the dispatched unit, avg_response_min, the mean "
                f"response_min of its dispatches (1 decimal; a dispatch without a response_min is skipped by the "
                f"mean), and crew_sent, the number of crew attendance records of those dispatches. The mean must "
                f"count every dispatch once, whatever the size of its crew, and a dispatch without any crew record "
                f"still takes part in it, but the query weights each dispatch by its crew. Only stations that had a dispatch in the range are listed. Repair the query; return "
                f"station_code, avg_response_min, crew_sent ordered by station_code from A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, f"{window} AND d.dispatch_id IN (SELECT dispatch_id FROM crew_attendance)"),
            ),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        fast = pick_variant((6, 7, 6, 8), v)
        window = _between("d.dispatched_date", w0, w1)
        buggy = (
            f"SELECT a.unit_type, COUNT(*) AS arrivals,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN d.response_min <= {fast} THEN 1 ELSE 0 END) / COUNT(*), 1) AS fast_pct\n"
            f"FROM dispatches d\n"
            f"JOIN apparatus a ON a.unit_id = d.unit_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.unit_type\n"
            f"ORDER BY a.unit_type ASC;"
        )
        gold = (
            f"SELECT a.unit_type, COUNT(d.response_min) AS arrivals,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN d.response_min <= {fast} THEN 1 ELSE 0 END) / COUNT(d.response_min), 1) "
            f"AS fast_pct\n"
            f"FROM dispatches d\n"
            f"JOIN apparatus a ON a.unit_id = d.unit_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.unit_type\n"
            f"ORDER BY a.unit_type ASC;"
        )
        return RenderedTask(
            question=(
                f"For the dispatches with a dispatched_date from {w0} to {w1} (both days included), the query below "
                f"should give per unit_type the number of arrivals and fast_pct. An arrival is a dispatch that has a "
                f"response_min; dispatches without one are not arrivals. fast_pct is the percentage of arrivals "
                f"with a response_min of {fast} or less, rounded to 1 decimal, and it is empty when the unit_type has "
                f"no arrival. The query counts every dispatch as an arrival, so fast_pct comes out too low. Fix it. Return unit_type, arrivals, fast_pct ordered "
                f"by unit_type, A to Z; a unit_type with dispatches in the range stays listed."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("d.dispatched_date", w0, w1)),
                ("/ COUNT(d.response_min)", "/ COUNT(*)"),
                (f"d.response_min <= {fast}", f"d.response_min < {fast}"),
            ),
        )

    return [
        TaskSpec(
            "m1_district_type_slow_groups",
            "moderate",
            "join_having",
            True,
            "Group dispatches by district and unit type; HAVING on the count and on a mean above a scalar subquery.",
            m1,
        ),
        TaskSpec(
            "m2_type_days_to_close",
            "moderate",
            "date_arithmetic",
            False,
            "julianday difference for AVG, MAX and a conditional count of slow closures; skip open incidents.",
            m2,
        ),
        TaskSpec(
            "m3_district_loss_known",
            "moderate",
            "filter_agg",
            False,
            "COUNT(est_loss_eur) skips unknown losses; SUM and MAX over an IN list of types.",
            m3,
        ),
        TaskSpec(
            "h1_station_downtime_left",
            "hard",
            "left_join_coalesce",
            True,
            "Two LEFT JOINs with the downtime filters in ON; COUNT(DISTINCT unit_id) and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_stations_no_unit_dispatch",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join stations against a subquery of dispatched units of one type with the dates inside.",
            h2,
        ),
        TaskSpec(
            "h3_type_response_buckets",
            "hard",
            "conditional_agg",
            True,
            "One SUM(CASE ...) per response bucket, including a NULL bucket.",
            h3,
        ),
        TaskSpec(
            "h4_unit_dispatch_crew_down",
            "hard",
            "preagg_fanout",
            True,
            "Total dispatches, crew minutes and downtime per unit separately, then LEFT JOIN them.",
            h4,
        ),
        TaskSpec(
            "x1_unit_latest_dispatch",
            "extra_hard",
            "window_cte",
            True,
            "ROW_NUMBER() per unit ordered by date and id, both descending, then keep row 1.",
            x1,
        ),
        TaskSpec(
            "x2_district_loss_records",
            "extra_hard",
            "window_lag_running",
            True,
            "MAX over a frame that stops one row before the current row, then keep rows above it.",
            x2,
        ),
        TaskSpec(
            "x3_type_minutes_share",
            "extra_hard",
            "share_of_total",
            True,
            "Compute the share over all types first, filter the types afterwards.",
            x3,
        ),
        TaskSpec(
            "b1_responder_minutes_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Filter attendance by dispatch date inside a subquery joined with LEFT JOIN.",
            b1,
        ),
        TaskSpec(
            "b2_station_response_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Average over dispatches in one subquery and count crew records in another.",
            b2,
        ),
        TaskSpec(
            "b3_type_arrivals_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(d.response_min) for arrivals and as the denominator.",
            b3,
        ),
    ]


# =============================================================================
# CONTACT CENTER
# =============================================================================

_CONTACT_DDL = """CREATE TABLE service_queues (
    queue_id INTEGER PRIMARY KEY,
    queue_name TEXT NOT NULL,
    channel TEXT NOT NULL,
    tier INTEGER NOT NULL,
    is_overflow INTEGER NOT NULL
);

CREATE TABLE agents (
    agent_id INTEGER PRIMARY KEY,
    agent_ref TEXT NOT NULL,
    team_name TEXT NOT NULL,
    seniority_band TEXT NOT NULL,
    start_year INTEGER NOT NULL
);

CREATE TABLE callers (
    caller_id INTEGER PRIMARY KEY,
    caller_ref TEXT NOT NULL,
    plan_tier TEXT NOT NULL,
    home_region TEXT NOT NULL,
    signup_year INTEGER NOT NULL
);

CREATE TABLE contact_sessions (
    session_id INTEGER PRIMARY KEY,
    queue_id INTEGER NOT NULL REFERENCES service_queues(queue_id),
    agent_id INTEGER NOT NULL REFERENCES agents(agent_id),
    caller_id INTEGER NOT NULL REFERENCES callers(caller_id),
    session_date TEXT NOT NULL,
    handle_min REAL NOT NULL,
    wait_sec INTEGER,
    resolution TEXT NOT NULL
);

CREATE TABLE qa_scorecards (
    scorecard_id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES contact_sessions(session_id),
    reviewed_date TEXT NOT NULL,
    score REAL,
    is_flagged INTEGER NOT NULL
);

CREATE TABLE shift_slots (
    slot_id INTEGER PRIMARY KEY,
    agent_id INTEGER NOT NULL REFERENCES agents(agent_id),
    slot_date TEXT NOT NULL,
    scheduled_min INTEGER NOT NULL,
    logged_in_min INTEGER,
    slot_status TEXT NOT NULL
);

CREATE TABLE queue_alerts (
    alert_id INTEGER PRIMARY KEY,
    queue_id INTEGER NOT NULL REFERENCES service_queues(queue_id),
    alert_date TEXT NOT NULL,
    alert_kind TEXT NOT NULL,
    minutes_active REAL NOT NULL,
    cleared_date TEXT
);"""

_CONTACT_LAST_DAY = "2025-11-29"


def _contact_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 5401)
    # Queue 8 is a retired queue that no session ever used.
    queue_rows = [
        (1, "Billing Voice", "voice", 1, 0),
        (2, "Tech Voice", "voice", 1, 0),
        (3, "Tech Chat", "chat", 1, 0),
        (4, "Billing Chat", "chat", 2, 0),
        (5, "General Email", "email", 2, 0),
        (6, "Claims Email", "email", 3, 0),
        (7, "Overflow Voice", "voice", 3, 1),
        (8, "Retention Voice", "voice", 2, 0),
    ]
    channel_of_queue = {row[0]: row[2] for row in queue_rows}
    # Agents 23 and 24 are in training and handle no session or shift.
    agent_rows = [
        (
            aid,
            f"AG{seed % 14:02d}-{aid:03d}",
            ("Alpha", "Bravo", "Charlie", "Delta")[(aid - 1) % 4],
            rng.choice(("trainee", "standard", "standard", "senior")),
            rng.randint(2012, 2025),
        )
        for aid in range(1, 25)
    ]
    # Callers 56 to 60 never contact the center; the first 10 call often.
    caller_rows = [
        (
            cid,
            f"CL{seed % 21:02d}-{cid:04d}",
            rng.choice(("basic", "basic", "plus", "premier")),
            rng.choice(("north", "south", "east", "west")),
            rng.randint(2015, 2025),
        )
        for cid in range(1, 61)
    ]

    queue_weights = {1: 18, 2: 16, 3: 20, 4: 12, 5: 10, 6: 6, 7: 4}
    caller_weights = [4 if cid <= 10 else 1 for cid in range(1, 56)]
    drafts = []
    for _ in range(520):
        drafts.append(
            (
                rand_date(rng, "2024-01-08", _CONTACT_LAST_DAY),
                rng.choices(range(1, 56), weights=caller_weights)[0],
                rng.choices(tuple(queue_weights), weights=tuple(queue_weights.values()))[0],
                rng.randint(1, 22),
            )
        )
    # A caller often rings again some days later, up to the border days of the question rules.
    for first in list(drafts):
        later = add_days(first[0], rng.choice((0, 1, 2, 3, 5, 7, 7, 8, 10, 10, 11, 14)))
        if rng.random() < 0.28 and later <= _CONTACT_LAST_DAY:
            drafts.append(
                (
                    later,
                    first[1],
                    rng.choices(tuple(queue_weights), weights=tuple(queue_weights.values()))[0],
                    rng.randint(1, 22),
                )
            )
    # A few sessions sit exactly on a window edge.
    for edge in rng.sample(V5_EDGE_DATES, 10):
        drafts.append((edge, rng.randint(1, 55), rng.randint(1, 7), rng.randint(1, 22)))

    session_rows = []
    for session_date, caller_id, queue_id, agent_id in sorted(drafts):
        channel = channel_of_queue[queue_id]
        roll = rng.random()
        resolution = (
            "resolved"
            if roll < 0.62
            else ("escalated" if roll < 0.76 else ("abandoned" if roll < 0.88 else "callback"))
        )
        if channel == "email" or rng.random() < 0.05:
            wait = None
        else:
            wait = rng.randint(10, 300) if channel == "voice" else rng.randint(5, 200)
        handle = round(rng.uniform(1.0, 6.0), 1) if resolution == "abandoned" else round(rng.uniform(3.0, 40.0), 1)
        session_rows.append(
            (len(session_rows) + 1, queue_id, agent_id, caller_id, session_date, handle, wait, resolution)
        )

    scorecard_rows = []
    for session in session_rows:
        if session[7] == "abandoned" or rng.random() < 0.65:
            continue
        for _ in range(2 if rng.random() < 0.15 else 1):
            score = None if rng.random() < 0.1 else round(rng.uniform(40.0, 100.0), 1)
            reviewed = add_days(session[4], rng.randint(1, 10))
            if reviewed > _CONTACT_LAST_DAY:
                continue
            scorecard_rows.append(
                (len(scorecard_rows) + 1, session[0], reviewed, score, 1 if rng.random() < 0.15 else 0)
            )

    slot_rows = []
    for agent_id in range(1, 23):
        for _ in range(rng.randint(25, 35)):
            scheduled = rng.choice((240, 360, 480))
            roll = rng.random()
            status = "worked" if roll < 0.8 else ("absent" if roll < 0.92 else "swapped")
            logged = round(scheduled * rng.uniform(0.7, 1.05)) if status == "worked" else None
            slot_rows.append(
                (
                    len(slot_rows) + 1,
                    agent_id,
                    rand_date(rng, "2024-01-08", _CONTACT_LAST_DAY),
                    scheduled,
                    logged,
                    status,
                )
            )
    for edge in rng.sample(V5_EDGE_DATES, 8):
        slot_rows.append((len(slot_rows) + 1, rng.randint(1, 22), edge, 360, None, "absent"))

    alert_rows = []
    for queue_id in range(1, 8):
        for _ in range(rng.randint(5, 9)):
            raised = rand_date(rng, "2024-01-08", _CONTACT_LAST_DAY)
            roll = rng.random()
            kind = "backlog" if roll < 0.4 else ("staffing" if roll < 0.7 else ("spike" if roll < 0.9 else "outage"))
            cleared = add_days(raised, rng.randint(0, 3))
            if cleared > _CONTACT_LAST_DAY or rng.random() < 0.08:
                cleared = None
            alert_rows.append(
                (len(alert_rows) + 1, queue_id, raised, kind, round(rng.uniform(5.0, 600.0), 1), cleared)
            )
    for edge in rng.sample(V5_EDGE_DATES, 6):
        alert_rows.append((len(alert_rows) + 1, rng.randint(1, 7), edge, "spike", 30.0, None))

    return join_inserts(
        [
            make_inserts("service_queues", ["queue_id", "queue_name", "channel", "tier", "is_overflow"], queue_rows),
            make_inserts("agents", ["agent_id", "agent_ref", "team_name", "seniority_band", "start_year"], agent_rows),
            make_inserts(
                "callers", ["caller_id", "caller_ref", "plan_tier", "home_region", "signup_year"], caller_rows
            ),
            make_inserts(
                "contact_sessions",
                [
                    "session_id",
                    "queue_id",
                    "agent_id",
                    "caller_id",
                    "session_date",
                    "handle_min",
                    "wait_sec",
                    "resolution",
                ],
                session_rows,
            ),
            make_inserts(
                "qa_scorecards", ["scorecard_id", "session_id", "reviewed_date", "score", "is_flagged"], scorecard_rows
            ),
            make_inserts(
                "shift_slots",
                ["slot_id", "agent_id", "slot_date", "scheduled_min", "logged_in_min", "slot_status"],
                slot_rows,
            ),
            make_inserts(
                "queue_alerts",
                ["alert_id", "queue_id", "alert_date", "alert_kind", "minutes_active", "cleared_date"],
                alert_rows,
            ),
        ]
    )


def _contact_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        min_esc = pick_variant((3, 4, 3, 3), v)
        min_wait = pick_variant((140, 145, 150, 135), v)
        window = _between("s.session_date", w0, w1)
        esc = "SUM(CASE WHEN s.resolution = 'escalated' THEN 1 ELSE 0 END)"
        gold = (
            f"SELECT a.team_name, q.channel, COUNT(s.session_id) AS session_count, {esc} AS escalations,\n"
            f"       ROUND(AVG(s.wait_sec), 1) AS avg_wait_sec\n"
            f"FROM contact_sessions s\n"
            f"JOIN agents a ON a.agent_id = s.agent_id\n"
            f"JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.team_name, q.channel\n"
            f"HAVING {esc} >= {min_esc} AND AVG(s.wait_sec) >= {min_wait}\n"
            f"ORDER BY escalations DESC, a.team_name ASC, q.channel ASC;"
        )
        return RenderedTask(
            question=(
                f"Group the contact sessions with a session_date from {w0} to {w1} (both ends inclusive) by the "
                f"team_name of the agent and the channel of the queue. Report a group only if it holds at least "
                f"{min_esc} sessions whose resolution is 'escalated' and the mean wait_sec of its sessions is "
                f"{min_wait} or higher (sessions without a wait_sec stay out of the mean, and a group with no "
                f"wait_sec at all is not reported). Return team_name, channel, session_count (all its sessions), "
                f"escalations, avg_wait_sec (mean wait_sec, 1 decimal), the most escalations first, then "
                f"team_name and channel from A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (f"HAVING {esc} >= {min_esc} AND ", "HAVING "),
                (f" AND AVG(s.wait_sec) >= {min_wait}", ""),
            ),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        days = pick_variant((7, 10, 7, 10), v)
        resolution = pick_variant(("resolved", "callback", "escalated", "resolved"), v)
        window = _between("s1.session_date", w0, w1)
        gold = (
            f"SELECT q.queue_name, COUNT(DISTINCT s1.session_id) AS sessions_with_repeat,\n"
            f"       COUNT(DISTINCT s1.caller_id) AS callers_repeating\n"
            f"FROM contact_sessions s1\n"
            f"JOIN service_queues q ON q.queue_id = s1.queue_id\n"
            f"JOIN contact_sessions s2 ON s2.caller_id = s1.caller_id\n"
            f"                        AND s2.session_date > s1.session_date\n"
            f"                        AND s2.session_date <= date(s1.session_date, '+{days} days')\n"
            f"WHERE s1.resolution = '{resolution}' AND {window}\n"
            f"GROUP BY q.queue_name;"
        )
        return RenderedTask(
            question=(
                f"A session has a repeat when the same caller has another contact session on a later day, at most "
                f"{days} days after it (the same day does not count, day {days} does). The repeat may be in any "
                f"queue and may fall after {w1}. Look at the sessions whose resolution is '{resolution}' and whose "
                f"session_date is from {w0} to {w1} (inclusive). For each queue_name of those sessions return "
                f"sessions_with_repeat (how many of them have a repeat) and callers_repeating (how many different "
                f"callers they belong to). Queues without a repeated session are not listed. Columns in this "
                f"order: queue_name, sessions_with_repeat, callers_repeating."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (f"s1.resolution = '{resolution}' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("s1.session_date", w0, w1)),
                (f"'+{days} days'", f"'+{days - 1} days'"),
                ("s2.session_date > s1.session_date", "s2.session_date >= s1.session_date"),
                ("COUNT(DISTINCT s1.session_id)", "COUNT(s1.session_id)"),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        band = pick_variant(("trainee", "senior", "trainee", "standard"), v)
        window = _between("sl.slot_date", w0, w1)
        gold = (
            f"SELECT a.team_name, COUNT(sl.slot_id) AS worked_slots, SUM(sl.scheduled_min) AS scheduled_total,\n"
            f"       SUM(sl.logged_in_min) AS logged_total,\n"
            f"       ROUND(100.0 * SUM(sl.logged_in_min) / SUM(sl.scheduled_min), 1) AS adherence_pct\n"
            f"FROM shift_slots sl\n"
            f"JOIN agents a ON a.agent_id = sl.agent_id\n"
            f"WHERE sl.slot_status = 'worked' AND a.seniority_band != '{band}' AND {window}\n"
            f"GROUP BY a.team_name;"
        )
        return RenderedTask(
            question=(
                f"For the shift slots with the slot_status 'worked' and a slot_date from {w0} to {w1} (limits "
                f"included) of agents whose seniority_band is not '{band}', report per team_name: worked_slots, "
                f"scheduled_total (the sum of scheduled_min), logged_total (the sum of logged_in_min) and "
                f"adherence_pct, which is logged_total as a percentage of scheduled_total, rounded to 1 decimal "
                f"(one ratio of the two team sums, not an average of per-slot ratios). Columns: team_name, "
                f"worked_slots, scheduled_total, logged_total, adherence_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("sl.slot_status = 'worked' AND ", ""),
                (f"a.seniority_band != '{band}' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("sl.slot_date", w0, w1)),
                (
                    "100.0 * SUM(sl.logged_in_min) / SUM(sl.scheduled_min)",
                    "100.0 * AVG(1.0 * sl.logged_in_min / sl.scheduled_min)",
                ),
            ),
        )

    def h1(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        resolution = pick_variant(("escalated", "callback", "escalated", "callback"), v)
        window = _between("s.session_date", s0, s1)
        gold = (
            f"SELECT a.agent_id, a.agent_ref, COUNT(s.session_id) AS session_count,\n"
            f"       ROUND(COALESCE(SUM(s.handle_min), 0) / 60.0, 2) AS handle_hours,\n"
            f"       CASE WHEN COUNT(s.session_id) = 0 THEN 'idle' ELSE 'active' END AS activity\n"
            f"FROM agents a\n"
            f"LEFT JOIN contact_sessions s ON s.agent_id = a.agent_id AND s.resolution = '{resolution}' AND {window}\n"
            f"GROUP BY a.agent_id, a.agent_ref\n"
            f"ORDER BY handle_hours DESC, a.agent_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Show all agents, including those without any session. session_count is the number of the agent's "
                f"contact sessions with the resolution '{resolution}' and a session_date from {s0} to {s1} "
                f"(inclusive); handle_hours is the total handle_min of those sessions divided by 60, rounded to 2 "
                f"decimals, 0 when there are none; activity is the text 'idle' for an agent with no such session "
                f"and 'active' otherwise. Return agent_id, agent_ref, session_count, handle_hours, activity, "
                f"largest handle_hours as shown first and the lower agent_id first among equals."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"s.resolution = '{resolution}' AND ", ""),
                (window, _ANY),
                (
                    f"s.agent_id = a.agent_id AND s.resolution = '{resolution}' AND {window}",
                    f"s.agent_id = a.agent_id\nWHERE s.resolution = '{resolution}' AND {window}",
                ),
                ("COALESCE(SUM(s.handle_min), 0) / 60.0", "SUM(s.handle_min) / 60.0"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V5_SHORT_WINDOWS, v)
        first, second, excluded = pick_variant(
            (
                ("voice", "chat", ("q.channel", "email")),
                ("chat", "email", ("s.resolution", "abandoned")),
                ("voice", "email", ("s.resolution", "escalated")),
                ("chat", "voice", ("q.channel", "email")),
            ),
            v,
        )
        window = _between("s.session_date", s0, s1)

        def arm(column: str, value: str) -> str:
            return (
                f"SELECT c.caller_id, c.caller_ref\n"
                f"FROM callers c\n"
                f"JOIN contact_sessions s ON s.caller_id = c.caller_id\n"
                f"JOIN service_queues q ON q.queue_id = s.queue_id\n"
                f"WHERE {column} = '{value}' AND {window}"
            )

        one = arm("q.channel", first)
        two = arm("q.channel", second)
        three = arm(*excluded)
        if excluded[0] == "q.channel":
            third_text = f"in a queue with the channel '{excluded[1]}'"
        else:
            third_text = f"with the resolution '{excluded[1]}'"
        gold = f"{one}\nINTERSECT\n{two}\nEXCEPT\n{three};"
        return RenderedTask(
            question=(
                f"Find the callers who had a session in a queue with the channel '{first}' and also one in a queue "
                f"with the channel '{second}', both with a session_date from {s0} to {s1} (limits included), but "
                f"had no session at all {third_text} in that range. Return caller_id and caller_ref, one row per "
                f"caller."
            ),
            gold_sql=gold,
            trap_sqls=(
                f"{one}\nUNION\n{two}\nEXCEPT\n{three};",
                f"{one}\nINTERSECT\n{two};",
                f"{one}\nEXCEPT\n{three};",
                f"{one}\nINTERSECT\n{two}\nEXCEPT\n{three.replace(' AND ' + window, '')};",
                f"{one}\nINTERSECT\n{two}\nINTERSECT\n{three};",
            ),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        level = pick_variant((90, 120, 100, 80), v)
        window = _between("s.session_date", w0, w1)
        timely = f"SUM(CASE WHEN s.resolution != 'abandoned' AND s.wait_sec <= {level} THEN 1 ELSE 0 END)"
        lost = "SUM(CASE WHEN s.resolution = 'abandoned' THEN 1 ELSE 0 END)"
        gold = (
            f"SELECT q.queue_name, COUNT(s.session_id) AS offered, {timely} AS answered_in_time, {lost} AS abandoned,\n"
            f"       ROUND(100.0 * {timely} / COUNT(s.session_id), 1) AS service_level_pct,\n"
            f"       ROUND(100.0 * {lost} / COUNT(s.session_id), 1) AS abandon_pct\n"
            f"FROM contact_sessions s\n"
            f"JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"WHERE q.channel != 'email' AND {window}\n"
            f"GROUP BY q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        return RenderedTask(
            question=(
                f"For every queue whose channel is not 'email', count the sessions with a session_date from {w0} "
                f"to {w1} (both days included) as offered. answered_in_time counts the sessions that are not "
                f"'abandoned' in resolution and have a wait_sec of {level} or less (a session without a wait_sec "
                f"is not counted); abandoned counts the sessions with the resolution 'abandoned'. service_level_pct is answered_in_time and abandon_pct is "
                f"abandoned, each as a percentage of offered, rounded to 1 decimal. Return queue_name, offered, "
                f"answered_in_time, abandoned, service_level_pct, abandon_pct ordered by queue_name, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("q.channel != 'email' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("s.session_date", w0, w1)),
                (f"s.resolution != 'abandoned' AND s.wait_sec <= {level}", f"s.wait_sec <= {level}"),
                (f"s.wait_sec <= {level}", f"s.wait_sec < {level}"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        session_window = _between("s.session_date", w0, w1)
        alert_window = _between("al.alert_date", w0, w1)
        gold = (
            f"WITH act AS (\n"
            f"    SELECT s.queue_id, COUNT(s.session_id) AS n_sessions, 0 AS n_alerts, 0.0 AS alert_min\n"
            f"    FROM contact_sessions s\n"
            f"    WHERE {session_window}\n"
            f"    GROUP BY s.queue_id\n"
            f"    UNION ALL\n"
            f"    SELECT al.queue_id, 0, COUNT(al.alert_id), SUM(al.minutes_active)\n"
            f"    FROM queue_alerts al\n"
            f"    WHERE {alert_window}\n"
            f"    GROUP BY al.queue_id\n"
            f")\n"
            f"SELECT q.queue_name, COALESCE(SUM(act.n_sessions), 0) AS session_count,\n"
            f"       COALESCE(SUM(act.n_alerts), 0) AS alert_count, COALESCE(ROUND(SUM(act.alert_min), 1), 0) AS "
            f"alert_minutes\n"
            f"FROM service_queues q\n"
            f"LEFT JOIN act ON act.queue_id = q.queue_id\n"
            f"GROUP BY q.queue_id, q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        fanned_out = (
            f"SELECT q.queue_name, COUNT(s.session_id) AS session_count, COUNT(al.alert_id) AS alert_count,\n"
            f"       COALESCE(ROUND(SUM(al.minutes_active), 1), 0) AS alert_minutes\n"
            f"FROM service_queues q\n"
            f"LEFT JOIN contact_sessions s ON s.queue_id = q.queue_id AND {session_window}\n"
            f"LEFT JOIN queue_alerts al ON al.queue_id = q.queue_id AND {alert_window}\n"
            f"GROUP BY q.queue_id, q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        return RenderedTask(
            question=(
                f"List all service queues in queue_name order, A to Z. session_count is the number of the queue's "
                f"contact sessions with a session_date from {w0} to {w1} (limits included); alert_count and "
                f"alert_minutes are the number and the total minutes_active (1 decimal) of its queue alerts with "
                f"an alert_date in that same range. A queue with no session or no alert gets 0 for that figure, "
                f"and the figures must not multiply each other. Columns: queue_name, session_count, alert_count, "
                f"alert_minutes."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (session_window, _ANY), (alert_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        group = pick_variant((1, 4, 2, 3), v)
        window = _between("s.session_date", w0, w1)
        gold = (
            f"WITH ag AS (\n"
            f"    SELECT s.agent_id, SUM(s.handle_min) AS total_min\n"
            f"    FROM contact_sessions s\n"
            f"    WHERE {window}\n"
            f"    GROUP BY s.agent_id\n"
            f"),\n"
            f"nt AS (\n"
            f"    SELECT agent_id, total_min, NTILE(4) OVER (ORDER BY total_min DESC, agent_id ASC) AS quartile\n"
            f"    FROM ag\n"
            f")\n"
            f"SELECT agent_id, ROUND(total_min, 1) AS total_handle_min, quartile\n"
            f"FROM nt\n"
            f"WHERE quartile = {group}\n"
            f"ORDER BY total_min DESC, agent_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Add up handle_min per agent over the contact sessions with a session_date from {w0} to {w1} "
                f"(inclusive); agents with no session in the range are left out. Order the agents by that total, "
                f"largest first and the lower agent_id first among equal totals, and cut the ordered list into "
                f"four quartiles in the way of NTILE(4): groups of as equal a size as possible, where the larger "
                f"groups come first. Quartile 1 holds the largest totals. Return the agents of quartile {group}: "
                f"agent_id, total_handle_min (the total, 1 decimal) and quartile, in the order of the list above."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.session_date", w0, w1)),
                ("NTILE(4)", "NTILE(5)"),
                (
                    "ORDER BY total_min DESC, agent_id ASC) AS quartile",
                    "ORDER BY total_min ASC, agent_id ASC) AS quartile",
                ),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        channel = pick_variant(("voice", "chat", "email", "voice"), v)
        window = _between("s.session_date", w0, w1)
        gold = (
            f"WITH ms AS (\n"
            f"    SELECT substr(s.session_date, 1, 7) AS session_month, COUNT(s.session_id) AS n\n"
            f"    FROM contact_sessions s\n"
            f"    JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"    WHERE q.channel = '{channel}' AND {window}\n"
            f"    GROUP BY substr(s.session_date, 1, 7)\n"
            f")\n"
            f"SELECT session_month, n AS session_count,\n"
            f"       n - LAG(n) OVER (ORDER BY session_month) AS change_vs_previous,\n"
            f"       ROUND(100.0 * n / FIRST_VALUE(n) OVER (ORDER BY session_month), 1) AS index_vs_first,\n"
            f"       MAX(n) OVER (ORDER BY session_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS best_so_far\n"
            f"FROM ms\n"
            f"ORDER BY session_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Count the contact sessions in queues of the channel '{channel}' with a session_date from {w0} to "
                f"{w1} (limits included) for each calendar month (YYYY-MM); months without sessions are not "
                f"listed. Next to each month give change_vs_previous (its count minus the count of the month "
                f"listed before it, NULL on the first row), index_vs_first (its count as a percentage of the "
                f"count of the first listed month, 1 decimal) and best_so_far (the highest count among this and "
                f"all earlier listed months). Columns: session_month, session_count, change_vs_previous, "
                f"index_vs_first, best_so_far, earliest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (f"q.channel = '{channel}' AND ", ""),
                (window, _ANY),
                (window, _strictly_between("s.session_date", w0, w1)),
                ("FIRST_VALUE(n) OVER (ORDER BY session_month)", "LAG(n) OVER (ORDER BY session_month)"),
                (
                    "MAX(n) OVER (ORDER BY session_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
                    "MAX(n) OVER ()",
                ),
            ),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.session_date", w0, w1)
        gold = (
            f"WITH tc AS (\n"
            f"    SELECT a.team_name, q.channel, SUM(s.handle_min) AS mins\n"
            f"    FROM contact_sessions s\n"
            f"    JOIN agents a ON a.agent_id = s.agent_id\n"
            f"    JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY a.team_name, q.channel\n"
            f")\n"
            f"SELECT team_name, channel, ROUND(mins, 1) AS handle_minutes,\n"
            f"       ROUND(100.0 * mins / SUM(mins) OVER (PARTITION BY team_name), 2) AS team_share_pct,\n"
            f"       ROUND(100.0 * mins / SUM(mins) OVER (PARTITION BY channel), 2) AS channel_share_pct\n"
            f"FROM tc\n"
            f"ORDER BY team_name ASC, channel ASC;"
        )
        return RenderedTask(
            question=(
                f"Sum handle_min over the contact sessions with a session_date from {w0} to {w1} (both days "
                f"included) for each pair of the agent's team_name and the queue's channel. Beside every pair "
                f"show team_share_pct, its sum as a percentage of the sum of its team over all channels, and "
                f"channel_share_pct, its sum as a percentage of the sum of its channel over all teams, both "
                f"rounded to 2 decimals. Return team_name, channel, handle_minutes (the pair's sum, 1 decimal), "
                f"team_share_pct, channel_share_pct, sorted by team_name and then channel, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.session_date", w0, w1)),
                ("OVER (PARTITION BY team_name)", "OVER ()"),
                ("OVER (PARTITION BY channel)", "OVER ()"),
                ("OVER (PARTITION BY channel)", "OVER (PARTITION BY team_name)"),
            ),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("sl.slot_date", w0, w1)
        buggy = (
            f"SELECT a.agent_id, a.agent_ref, COUNT(sl.slot_id) AS absent_slots, SUM(sl.scheduled_min) AS missed_min\n"
            f"FROM agents a\n"
            f"LEFT JOIN shift_slots sl ON sl.agent_id = a.agent_id\n"
            f"WHERE sl.slot_id IS NULL OR (sl.slot_status = 'absent' AND {window})\n"
            f"GROUP BY a.agent_id, a.agent_ref\n"
            f"ORDER BY a.agent_id ASC;"
        )
        gold = (
            f"SELECT a.agent_id, a.agent_ref, COUNT(sl.slot_id) AS absent_slots,\n"
            f"       COALESCE(SUM(sl.scheduled_min), 0) AS missed_min\n"
            f"FROM agents a\n"
            f"LEFT JOIN shift_slots sl ON sl.agent_id = a.agent_id AND sl.slot_status = 'absent' AND {window}\n"
            f"GROUP BY a.agent_id, a.agent_ref\n"
            f"ORDER BY a.agent_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below should give every agent absent_slots, the number of their shift slots with the "
                f"slot_status 'absent' and a slot_date from {w0} to {w1} (inclusive), and missed_min, the sum of "
                f"scheduled_min of those slots. An agent with no such slot has to appear with 0 and 0. The query "
                f"only keeps agents that have no shift slot at all, so it drops the others and returns NULL sums. "
                f"Fix it and return agent_id, agent_ref, absent_slots, missed_min in ascending agent_id order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("sl.slot_status = 'absent' AND ", ""),
                (window, _ANY),
                ("COALESCE(SUM(sl.scheduled_min), 0)", "SUM(sl.scheduled_min)"),
            ),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.session_date", w0, w1)
        buggy = (
            f"SELECT q.queue_name, ROUND(SUM(s.handle_min) / 60.0, 1) AS handle_hours, COUNT(sc.scorecard_id) AS reviews\n"
            f"FROM service_queues q\n"
            f"JOIN contact_sessions s ON s.queue_id = q.queue_id\n"
            f"JOIN qa_scorecards sc ON sc.session_id = s.session_id\n"
            f"WHERE {window}\n"
            f"GROUP BY q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        gold = (
            f"WITH rv AS (\n"
            f"    SELECT session_id, COUNT(scorecard_id) AS n_reviews FROM qa_scorecards GROUP BY session_id\n"
            f")\n"
            f"SELECT q.queue_name, ROUND(SUM(s.handle_min) / 60.0, 1) AS handle_hours, COALESCE(SUM(rv.n_reviews), 0) AS reviews\n"
            f"FROM service_queues q\n"
            f"JOIN contact_sessions s ON s.queue_id = q.queue_id\n"
            f"LEFT JOIN rv ON rv.session_id = s.session_id\n"
            f"WHERE {window}\n"
            f"GROUP BY q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below overstates handle_hours. Over the contact sessions with a session_date from {w0} "
                f"to {w1} (both included), handle_hours of a queue has to add the handle_min of every session "
                f"exactly once (in hours, 1 decimal), whether the session has no scorecard, one or several, and "
                f"reviews is the number of qa_scorecards of those sessions. Only queues with a session in the "
                f"range are listed. Repair it and return queue_name, handle_hours, reviews in queue_name order, "
                f"A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), ("LEFT JOIN rv", "JOIN rv")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V5_WINDOWS, v)
        window = _between("s.session_date", w0, w1)
        buggy = (
            f"SELECT q.queue_name, COUNT(*) AS timed_sessions, ROUND(SUM(s.wait_sec) * 1.0 / COUNT(*), 1) AS avg_wait_sec\n"
            f"FROM contact_sessions s\n"
            f"JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"WHERE {window}\n"
            f"GROUP BY q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        gold = (
            f"SELECT q.queue_name, COUNT(s.wait_sec) AS timed_sessions, ROUND(AVG(s.wait_sec), 1) AS avg_wait_sec\n"
            f"FROM contact_sessions s\n"
            f"JOIN service_queues q ON q.queue_id = s.queue_id\n"
            f"WHERE {window}\n"
            f"GROUP BY q.queue_name\n"
            f"ORDER BY q.queue_name ASC;"
        )
        return RenderedTask(
            question=(
                f"For the contact sessions with a session_date from {w0} to {w1} (limits included), the query below "
                f"should report per queue the number of timed sessions, those that have a wait_sec, and the mean "
                f"wait_sec of exactly those sessions (1 decimal, empty if the queue has none). It divides by the "
                f"count of all sessions, so sessions without a wait_sec lower the mean, and it counts them as "
                f"timed. Fix it. Return queue_name, timed_sessions, avg_wait_sec in queue_name order, A to Z; a "
                f"queue with sessions in the range stays listed."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (window, _strictly_between("s.session_date", w0, w1)),
                (f"WHERE {window}", f"WHERE {window} AND s.wait_sec IS NOT NULL"),
                ("COUNT(s.wait_sec)", "COUNT(s.session_id)"),
            ),
        )

    return [
        TaskSpec(
            "m1_team_channel_escalations",
            "moderate",
            "join_having",
            True,
            "Group by team and channel; HAVING on a conditional sum and on a mean that skips NULL waits.",
            m1,
        ),
        TaskSpec(
            "m2_queue_repeat_sessions",
            "moderate",
            "date_arithmetic",
            False,
            "Self-join sessions of one caller with date(session_date, '+N days'); count distinct sessions.",
            m2,
        ),
        TaskSpec(
            "m3_team_adherence",
            "moderate",
            "filter_agg",
            False,
            "Divide the sum of logged minutes by the sum of scheduled minutes, not an average of ratios.",
            m3,
        ),
        TaskSpec(
            "h1_agent_resolution_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the session filters in the LEFT JOIN ON clause; COALESCE the sum and label idle agents.",
            h1,
        ),
        TaskSpec(
            "h2_callers_two_channels_not_third",
            "hard",
            "left_join_antijoin",
            False,
            "INTERSECT the callers of two channels, then EXCEPT the callers of the excluded channel or resolution.",
            h2,
        ),
        TaskSpec(
            "h3_queue_service_level",
            "hard",
            "conditional_agg",
            True,
            "Conditional sums for answered in time and abandoned, each divided by all offered sessions.",
            h3,
        ),
        TaskSpec(
            "h4_queue_sessions_alerts",
            "hard",
            "preagg_fanout",
            True,
            "Aggregate sessions and alerts separately (UNION ALL or subqueries), then join to the queues.",
            h4,
        ),
        TaskSpec(
            "x1_agent_handle_quartile",
            "extra_hard",
            "window_cte",
            True,
            "Total handle_min per agent first, then NTILE(4) over the descending totals.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_index_running_best",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then LAG, FIRST_VALUE and a running MAX.",
            x2,
        ),
        TaskSpec(
            "x3_team_channel_two_shares",
            "extra_hard",
            "share_of_total",
            True,
            "Two shares of one sum: SUM() OVER (PARTITION BY team_name) and OVER (PARTITION BY channel).",
            x3,
        ),
        TaskSpec(
            "b1_agent_absent_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the slot filters from WHERE into the LEFT JOIN ON and COALESCE the sum.",
            b1,
        ),
        TaskSpec(
            "b2_queue_review_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count scorecards per session, then LEFT JOIN it to the sessions.",
            b2,
        ),
        TaskSpec(
            "b3_queue_wait_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(s.wait_sec) and AVG(s.wait_sec) instead of COUNT(*).",
            b3,
        ),
    ]


FRESH_DOMAINS_V5: tuple[DomainSchema, ...] = (
    DomainSchema(
        domain="textile_mill",
        split="fresh",
        description="Weaving halls, weavers, fabric orders, loom shifts, cloth rolls, hall stoppages and roll checks.",
        tables=(
            "weaving_halls",
            "weavers",
            "fabric_orders",
            "loom_shifts",
            "cloth_rolls",
            "hall_stoppages",
            "roll_checks",
        ),
        ddl=_TEXTILE_DDL,
        generate_inserts=_textile_inserts,
        tasks=tuple(_textile_tasks()),
    ),
    DomainSchema(
        domain="quarry_operations",
        split="fresh",
        description="Quarry benches, haul operators, haul trucks, blast plans, ore loads, assay samples and bench closures.",
        tables=(
            "quarry_benches",
            "haul_operators",
            "haul_trucks",
            "blast_plans",
            "ore_loads",
            "assay_samples",
            "bench_closures",
        ),
        ddl=_QUARRY_DDL,
        generate_inserts=_quarry_inserts,
        tasks=tuple(_quarry_tasks()),
    ),
    DomainSchema(
        domain="fire_rescue",
        split="fresh",
        description="Fire stations, apparatus, responders, incident reports, dispatches, crew attendance and unit downtime.",
        tables=(
            "fire_stations",
            "apparatus",
            "responders",
            "incident_reports",
            "dispatches",
            "crew_attendance",
            "unit_downtime",
        ),
        ddl=_FIRE_DDL,
        generate_inserts=_fire_inserts,
        tasks=tuple(_fire_tasks()),
    ),
    DomainSchema(
        domain="contact_center",
        split="fresh",
        description="Service queues, agents, callers, contact sessions, QA scorecards, shift slots and queue alerts.",
        tables=(
            "service_queues",
            "agents",
            "callers",
            "contact_sessions",
            "qa_scorecards",
            "shift_slots",
            "queue_alerts",
        ),
        ddl=_CONTACT_DDL,
        generate_inserts=_contact_inserts,
        tasks=tuple(_contact_tasks()),
    ),
)
