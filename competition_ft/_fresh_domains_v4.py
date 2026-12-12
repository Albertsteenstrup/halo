"""Fourth fresh DualDB-SQL set: domains film_production, court_docket, waste_recycling and esports_league, kept out of
every other split.

They use the same 13-task mix as the other domains, with their own schemas, question wording, SQL and date windows.
Each task lists trap queries, so an item is kept only on data where every dropped filter and every listed wrong
query changes the result on at least one database.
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
V4_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-03-04", "2025-02-21"),
    ("2024-05-13", "2025-05-02"),
    ("2024-08-19", "2025-08-08"),
    ("2025-02-03", "2025-10-31"),
)

V4_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-05-06", "2024-10-18"),
    ("2024-11-18", "2025-04-11"),
    ("2025-05-12", "2025-10-10"),
    ("2025-07-14", "2025-11-28"),
)

# Replaces a predicate to drop it from a trap query.
_ANY = "1 = 1"


def _swaps(sql: str, *pairs: tuple[str, str]) -> tuple[str, ...]:
    """One trap query per (old, new) pair: `sql` with every `old` replaced by `new`."""
    for old, _ in pairs:
        if old not in sql:
            raise ValueError(f"trap text {old!r} is not in the query")
    return tuple(sql.replace(old, new) for old, new in pairs)


# =============================================================================
# FILM PRODUCTION
# =============================================================================

_FILM_DDL = """CREATE TABLE sound_stages (
    stage_id INTEGER PRIMARY KEY,
    stage_code TEXT NOT NULL,
    lot TEXT NOT NULL,
    area_sqm INTEGER NOT NULL,
    is_outdoor INTEGER NOT NULL
);

CREATE TABLE crew_members (
    crew_id INTEGER PRIMARY KEY,
    crew_ref TEXT NOT NULL,
    guild TEXT NOT NULL,
    seniority TEXT NOT NULL,
    hired_year INTEGER NOT NULL
);

CREATE TABLE productions (
    production_id INTEGER PRIMARY KEY,
    lead_id INTEGER NOT NULL REFERENCES crew_members(crew_id),
    title_code TEXT NOT NULL,
    genre TEXT NOT NULL,
    budget_k REAL NOT NULL,
    greenlit_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE shoot_days (
    day_id INTEGER PRIMARY KEY,
    stage_id INTEGER NOT NULL REFERENCES sound_stages(stage_id),
    production_id INTEGER NOT NULL REFERENCES productions(production_id),
    shoot_date TEXT NOT NULL,
    scheduled_hours REAL NOT NULL,
    overtime_hours REAL,
    day_result TEXT NOT NULL
);

CREATE TABLE scene_takes (
    take_id INTEGER PRIMARY KEY,
    day_id INTEGER NOT NULL REFERENCES shoot_days(day_id),
    scene_code TEXT NOT NULL,
    lens_mm INTEGER NOT NULL,
    duration_s INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    director_score REAL
);

CREATE TABLE stage_faults (
    fault_id INTEGER PRIMARY KEY,
    stage_id INTEGER NOT NULL REFERENCES sound_stages(stage_id),
    logged_date TEXT NOT NULL,
    grade TEXT NOT NULL,
    hours_lost REAL NOT NULL,
    cleared_date TEXT
);

CREATE TABLE dailies_views (
    view_id INTEGER PRIMARY KEY,
    take_id INTEGER NOT NULL REFERENCES scene_takes(take_id),
    crew_id INTEGER NOT NULL REFERENCES crew_members(crew_id),
    viewed_date TEXT NOT NULL,
    minutes REAL NOT NULL,
    channel TEXT NOT NULL
);"""

_FILM_GENRES = ("drama", "thriller", "comedy", "documentary", "animation")
_FILM_LAST_DAY = "2025-11-30"


def _film_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 4401)
    # Stage 6 is a spare hall that no production ever booked.
    stage_rows = [
        (1, f"SS-1{seed % 5}", "Eastgate", 900, 0),
        (2, f"SS-2{seed % 5}", "Eastgate", 450, 0),
        (3, f"SS-3{seed % 5}", "Millbrook", 1200, 0),
        (4, f"BL-4{seed % 5}", "Millbrook", 3000, 1),
        (5, f"BL-5{seed % 5}", "Harbor Yard", 2500, 1),
        (6, f"SS-6{seed % 5}", "Harbor Yard", 300, 0),
    ]
    # Crew members 15 and 16 lead nothing; 14 to 16 never watch dailies.
    crew_rows = [
        (
            cid,
            f"CR{seed % 17:02d}-{cid:04d}",
            rng.choice(("camera", "grip", "sound", "art", "camera")),
            rng.choice(("junior", "mid", "mid", "senior")),
            rng.randint(2001, 2024),
        )
        for cid in range(1, 17)
    ]

    production_rows = []
    for pid in range(1, 19):
        roll = rng.random()
        status = "wrapped" if roll < 0.55 else ("shooting" if roll < 0.8 else "shelved")
        production_rows.append(
            (
                pid,
                rng.randint(1, 14),
                f"PD{seed % 9}-{pid:03d}",
                rng.choice(_FILM_GENRES[:2] + _FILM_GENRES[4:]),
                rng.choice((850.0, 1200.0, 2400.0, 3600.0, 5200.0)),
                rand_date(rng, "2023-06-01", "2025-03-31"),
                status,
            )
        )
    # Production 1 is wrapped and greenlit early, so every genre has at least one running production.
    first = production_rows[0]
    production_rows[0] = (*first[:5], "2023-07-17", "wrapped")
    # Only production 4 is a documentary, so that genre stays small; productions 2 and 3 are animation.
    for pid, genre in ((2, "animation"), (3, "animation"), (4, "documentary"), (5, "comedy")):
        row = production_rows[pid - 1]
        production_rows[pid - 1] = (*row[:3], genre, *row[4:])
    # Productions 17 and 18 are still in development: greenlit inside the question windows, no shoot day yet.
    for pid, greenlit in ((17, "2024-09-02"), (18, "2025-03-10")):
        row = production_rows[pid - 1]
        production_rows[pid - 1] = (*row[:5], greenlit, "development")

    stage_weights = {1: 22, 2: 14, 3: 24, 4: 18, 5: 14}
    stages = tuple(stage_weights)
    weights = tuple(stage_weights.values())
    day_rows = []
    take_rows = []
    day_dates = {}
    for prod in production_rows:
        if prod[6] in ("shelved", "development"):
            continue
        base_hours = rng.choice((8.0, 10.0, 12.0, 14.0))
        for _ in range(rng.randint(8, 16)):
            did = len(day_rows) + 1
            shoot_date = rand_date(rng, add_days(prod[5], 14), min(add_days(prod[5], 400), _FILM_LAST_DAY))
            roll = rng.random()
            result = "completed" if roll < 0.7 else ("partial" if roll < 0.88 else "cancelled")
            overtime = (
                rng.choice((None, None, 0.0, 0.0, 0.0)) if rng.random() < 0.6 else round(rng.uniform(0.5, 4.0), 1)
            )
            day_rows.append(
                (
                    did,
                    rng.choices(stages, weights=weights)[0],
                    prod[0],
                    shoot_date,
                    base_hours,
                    overtime,
                    result,
                )
            )
            day_dates[did] = shoot_date
            if result == "cancelled":
                continue
            count = rng.randint(0, 3) if result == "partial" else rng.randint(3, 7)
            for _ in range(count):
                roll = rng.random()
                verdict = "print" if roll < 0.45 else ("hold" if roll < 0.75 else "scrap")
                # Animation takes are never scored by a director.
                score = None if prod[3] == "animation" or rng.random() < 0.25 else round(rng.uniform(3.0, 9.8), 1)
                take_rows.append(
                    (
                        len(take_rows) + 1,
                        did,
                        f"S{rng.randint(10, 99)}{rng.choice('ABCD')}",
                        rng.choice((24, 35, 50, 85)),
                        rng.randint(20, 400),
                        verdict,
                        score,
                    )
                )

    take_days = {row[0]: row[1] for row in take_rows}
    view_rows = []
    for take in take_rows:
        if take[5] == "scrap" or rng.random() < 0.4:
            continue
        for _ in range(rng.randint(1, 2)):
            viewed = add_days(day_dates[take_days[take[0]]], rng.randint(1, 120))
            if viewed > _FILM_LAST_DAY:
                continue
            view_rows.append(
                (
                    len(view_rows) + 1,
                    take[0],
                    rng.randint(1, 13),
                    viewed,
                    round(rng.uniform(2.0, 90.0), 1),
                    "screening_room" if rng.random() < 0.55 else "remote",
                )
            )

    fault_rows = []
    for stage_id in range(1, 6):
        for _ in range(rng.randint(3, 6)):
            logged = rand_date(rng, "2024-01-08", _FILM_LAST_DAY)
            roll = rng.random()
            grade = "minor" if roll < 0.5 else ("major" if roll < 0.8 else "critical")
            cleared = add_days(logged, rng.randint(1, 10))
            if cleared > _FILM_LAST_DAY or rng.random() < 0.1:
                cleared = None
            fault_rows.append(
                (len(fault_rows) + 1, stage_id, logged, grade, round(rng.uniform(1.0, 40.0), 1), cleared)
            )

    return join_inserts(
        [
            make_inserts("sound_stages", ["stage_id", "stage_code", "lot", "area_sqm", "is_outdoor"], stage_rows),
            make_inserts("crew_members", ["crew_id", "crew_ref", "guild", "seniority", "hired_year"], crew_rows),
            make_inserts(
                "productions",
                ["production_id", "lead_id", "title_code", "genre", "budget_k", "greenlit_date", "status"],
                production_rows,
            ),
            make_inserts(
                "shoot_days",
                [
                    "day_id",
                    "stage_id",
                    "production_id",
                    "shoot_date",
                    "scheduled_hours",
                    "overtime_hours",
                    "day_result",
                ],
                day_rows,
            ),
            make_inserts(
                "scene_takes",
                ["take_id", "day_id", "scene_code", "lens_mm", "duration_s", "verdict", "director_score"],
                take_rows,
            ),
            make_inserts(
                "stage_faults",
                ["fault_id", "stage_id", "logged_date", "grade", "hours_lost", "cleared_date"],
                fault_rows,
            ),
            make_inserts(
                "dailies_views", ["view_id", "take_id", "crew_id", "viewed_date", "minutes", "channel"], view_rows
            ),
        ]
    )


def _film_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        min_days = pick_variant((8, 9, 8, 9), v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT p.genre, COUNT(d.day_id) AS day_count, SUM(d.scheduled_hours) AS booked_hours\n"
            f"FROM productions p\n"
            f"JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"WHERE d.day_result != 'cancelled' AND {window}\n"
            f"GROUP BY p.genre\n"
            f"HAVING COUNT(d.day_id) >= {min_days}\n"
            f"ORDER BY booked_hours DESC, p.genre ASC;"
        )
        threshold_on_all_days = (
            f"SELECT p.genre, SUM(CASE WHEN d.day_result != 'cancelled' THEN 1 ELSE 0 END) AS day_count,\n"
            f"       SUM(CASE WHEN d.day_result != 'cancelled' THEN d.scheduled_hours ELSE 0 END) AS booked_hours\n"
            f"FROM productions p\n"
            f"JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"WHERE {window}\n"
            f"GROUP BY p.genre\n"
            f"HAVING COUNT(*) >= {min_days}\n"
            f"ORDER BY booked_hours DESC, p.genre ASC;"
        )
        return RenderedTask(
            question=(
                f"Cancelled shoot days (day_result = 'cancelled') do not count. Of the other shoot days dated "
                f"{w0} to {w1}, inclusive at both ends, find the genres of their productions that have "
                f"{min_days} or more of them. For each such genre return genre, day_count and booked_hours (the sum "
                f"of scheduled_hours). The genre with the highest booked_hours is listed first; equal totals "
                f"follow alphabetical order of genre."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.day_result != 'cancelled'", _ANY),
                (window, _ANY),
                (f"COUNT(d.day_id) >= {min_days}", _ANY),
                ("ORDER BY booked_hours DESC", "ORDER BY day_count DESC"),
            )
            + (threshold_on_all_days,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gap = "julianday(d.shoot_date) - julianday(p.greenlit_date)"
        gold = (
            f"SELECT c.seniority, COUNT(d.day_id) AS day_count,\n"
            f"       ROUND(AVG({gap}), 1) AS avg_gap_days,\n"
            f"       MAX({gap}) AS max_gap_days\n"
            f"FROM shoot_days d\n"
            f"JOIN productions p ON p.production_id = d.production_id\n"
            f"JOIN crew_members c ON c.crew_id = p.lead_id\n"
            f"WHERE p.status = 'wrapped' AND d.day_result = 'completed' AND {window}\n"
            f"GROUP BY c.seniority;"
        )
        return RenderedTask(
            question=(
                f"For a shoot day, the gap is the number of days from the greenlit_date of its production to the "
                f"shoot_date (use julianday for both). Look only at completed shoot days (day_result = 'completed') "
                f"whose shoot_date is within {w0} and {w1} inclusive and whose production has the status 'wrapped'. "
                f"Group them by the seniority of the crew member who leads the production. Show seniority, "
                f"day_count, avg_gap_days (mean gap, 1 decimal) and max_gap_days (largest gap)."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold, ("p.status = 'wrapped'", _ANY), ("d.day_result = 'completed'", _ANY), (window, _ANY)
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT t.lens_mm, COUNT(t.take_id) AS take_count, COUNT(t.director_score) AS scored_takes,\n"
            f"       ROUND(AVG(t.director_score), 2) AS mean_score\n"
            f"FROM scene_takes t\n"
            f"JOIN shoot_days d ON d.day_id = t.day_id\n"
            f"JOIN sound_stages s ON s.stage_id = d.stage_id\n"
            f"WHERE s.is_outdoor = 0 AND t.verdict != 'scrap' AND {window}\n"
            f"GROUP BY t.lens_mm;"
        )
        return RenderedTask(
            question=(
                f"Look at takes that were shot between {w0} and {w1} (the shoot_date of their day, both limits "
                f"included) inside a stage that is not outdoors (is_outdoor = 0), and skip every take with the "
                f"verdict 'scrap'. For each lens_mm give take_count, scored_takes (takes that carry a "
                f"director_score) and mean_score (average director_score, 2 decimals). Columns in this order: "
                f"lens_mm, take_count, scored_takes, mean_score."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("s.is_outdoor = 0", _ANY),
                ("t.verdict != 'scrap'", _ANY),
                (window, _ANY),
                ("COUNT(t.director_score)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"v.viewed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT c.crew_id, c.crew_ref, ROUND(COALESCE(SUM(v.minutes), 0), 1) AS room_minutes\n"
            f"FROM crew_members c\n"
            f"LEFT JOIN dailies_views v ON v.crew_id = c.crew_id AND v.channel = 'screening_room' AND {window}\n"
            f"GROUP BY c.crew_id, c.crew_ref\n"
            f"ORDER BY room_minutes DESC, c.crew_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Every crew member must appear, including those who watched no dailies. room_minutes is the total "
                f"of dailies_views.minutes for views in the 'screening_room' channel with a viewed_date from {w0} "
                f"until {w1} (both dates included), rounded to 1 decimal, and 0 when the member has no such view. "
                f"Return crew_id, crew_ref, room_minutes, with the largest room_minutes on top and the lower "
                f"crew_id first among equals."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("v.channel = 'screening_room'", _ANY),
                (window, _ANY),
                ("v.crew_id = c.crew_id AND v.channel", "v.crew_id = c.crew_id\nWHERE v.channel"),
                ("COALESCE(SUM(v.minutes), 0)", "SUM(v.minutes)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V4_SHORT_WINDOWS, v)
        window = f"f.logged_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT s.stage_id, s.stage_code, s.lot\n"
            f"FROM sound_stages s\n"
            f"LEFT JOIN stage_faults f ON f.stage_id = s.stage_id AND f.grade IN ('major', 'critical') AND {window}\n"
            f"WHERE f.fault_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Name the sound stages that logged neither a 'major' nor a 'critical' stage_faults entry with a "
                f"logged_date in the range {s0} to {s1} (limits included). Faults that were later cleared are still "
                f"logged. Return stage_id, stage_code, lot."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("f.grade IN ('major', 'critical')", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT p.genre, COUNT(d.day_id) AS days_total,\n"
            f"       SUM(CASE WHEN d.overtime_hours > 0 THEN 1 ELSE 0 END) AS overtime_days,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN d.overtime_hours > 0 THEN 1 ELSE 0 END) / COUNT(d.day_id), 2) "
            f"AS overtime_pct\n"
            f"FROM shoot_days d\n"
            f"JOIN productions p ON p.production_id = d.production_id\n"
            f"WHERE {window}\n"
            f"GROUP BY p.genre;"
        )
        return RenderedTask(
            question=(
                f"Per genre of production, look at all shoot days whose shoot_date lies between {w0} and {w1} "
                f"(inclusive). days_total is how many there are, overtime_days is how many of them have "
                f"overtime_hours above 0, and overtime_pct is overtime_days as a percentage of days_total, rounded "
                f"to 2 decimals. A genre without a day in the range is not listed. Output columns: genre, "
                f"days_total, overtime_days, overtime_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                ("d.overtime_hours > 0", "d.overtime_hours >= 0"),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        green_window = f"greenlit_date BETWEEN '{w0}' AND '{w1}'"
        view_window = f"viewed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH pc AS (\n"
            f"    SELECT lead_id, COUNT(production_id) AS n_prod FROM productions WHERE {green_window} "
            f"GROUP BY lead_id\n"
            f"),\n"
            f"vc AS (\n"
            f"    SELECT crew_id, COUNT(view_id) AS n_views FROM dailies_views WHERE {view_window} "
            f"GROUP BY crew_id\n"
            f")\n"
            f"SELECT c.crew_ref, COALESCE(pc.n_prod, 0) AS productions_led, COALESCE(vc.n_views, 0) AS views_logged\n"
            f"FROM crew_members c\n"
            f"LEFT JOIN pc ON pc.lead_id = c.crew_id\n"
            f"LEFT JOIN vc ON vc.crew_id = c.crew_id\n"
            f"ORDER BY c.crew_ref ASC;"
        )
        fanned_out = (
            f"SELECT c.crew_ref, COUNT(p.production_id) AS productions_led, COUNT(v.view_id) AS views_logged\n"
            f"FROM crew_members c\n"
            f"LEFT JOIN productions p ON p.lead_id = c.crew_id AND p.{green_window}\n"
            f"LEFT JOIN dailies_views v ON v.crew_id = c.crew_id AND v.{view_window}\n"
            f"GROUP BY c.crew_id, c.crew_ref\n"
            f"ORDER BY c.crew_ref ASC;"
        )
        return RenderedTask(
            question=(
                f"One row per crew member, listed by crew_ref in ascending order, with productions_led (the "
                f"productions the member leads that were greenlit, by greenlit_date, from {w0} to {w1} inclusive) "
                f"and views_logged (dailies_views of the member with a viewed_date in the same range). Neither "
                f"count may inflate the other, and a member with nothing gets 0. Columns: crew_ref, productions_led, "
                f"views_logged."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (green_window, _ANY), (view_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        top_k = pick_variant((2, 3, 2, 2), v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH pt AS (\n"
            f"    SELECT p.genre, p.production_id, COUNT(t.take_id) AS printed\n"
            f"    FROM productions p\n"
            f"    JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"    JOIN scene_takes t ON t.day_id = d.day_id\n"
            f"    WHERE t.verdict = 'print' AND {window}\n"
            f"    GROUP BY p.genre, p.production_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT genre, production_id, printed,\n"
            f"           RANK() OVER (PARTITION BY genre ORDER BY printed DESC) AS genre_rank\n"
            f"    FROM pt\n"
            f")\n"
            f"SELECT genre, production_id, printed, genre_rank\n"
            f"FROM rk\n"
            f"WHERE genre_rank <= {top_k}\n"
            f"ORDER BY genre ASC, genre_rank ASC, production_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Count, for each production, the takes with the verdict 'print' that were shot on days dated "
                f"{w0} through {w1} (both included); productions with no such take are ignored. Then rank the "
                f"productions of the same genre by that count, highest first, using RANK(): productions with the "
                f"same count share a rank and the rank after a shared one is skipped. Keep those with genre_rank "
                f"{top_k} or lower. Return genre, production_id, printed, genre_rank, sorted by genre, then "
                f"genre_rank, then production_id, each ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("t.verdict = 'print'", _ANY),
                (window, _ANY),
                (f"genre_rank <= {top_k}", _ANY),
                ("RANK() OVER", "DENSE_RANK() OVER"),
                ("RANK() OVER", "ROW_NUMBER() OVER"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH ms AS (\n"
            f"    SELECT substr(d.shoot_date, 1, 7) AS shoot_month, SUM(t.duration_s) AS month_seconds\n"
            f"    FROM scene_takes t\n"
            f"    JOIN shoot_days d ON d.day_id = t.day_id\n"
            f"    WHERE t.verdict != 'scrap' AND {window}\n"
            f"    GROUP BY substr(d.shoot_date, 1, 7)\n"
            f")\n"
            f"SELECT shoot_month, month_seconds,\n"
            f"       month_seconds - LAG(month_seconds) OVER (ORDER BY shoot_month) AS change_seconds,\n"
            f"       SUM(month_seconds) OVER (ORDER BY shoot_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT "
            f"ROW) AS running_seconds\n"
            f"FROM ms\n"
            f"ORDER BY shoot_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Take every scene take whose verdict is not 'scrap' and whose day has a shoot_date from {w0} to "
                f"{w1}, limits included. Total duration_s per calendar month of the shoot_date (written YYYY-MM) as "
                f"month_seconds; months with no such take are not listed. Next to it show change_seconds, the "
                f"this month's month_seconds less those of the month listed directly before it (NULL on the earliest row), and running_seconds, the "
                f"cumulative sum of month_seconds up to and including that month. Columns: shoot_month, "
                f"month_seconds, change_seconds, running_seconds. Earliest month on top."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("t.verdict != 'scrap'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"v.viewed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH lm AS (\n"
            f"    SELECT s.lot, SUM(v.minutes) AS lot_minutes\n"
            f"    FROM dailies_views v\n"
            f"    JOIN scene_takes t ON t.take_id = v.take_id\n"
            f"    JOIN shoot_days d ON d.day_id = t.day_id\n"
            f"    JOIN sound_stages s ON s.stage_id = d.stage_id\n"
            f"    WHERE v.channel = 'remote' AND {window}\n"
            f"    GROUP BY s.lot\n"
            f")\n"
            f"SELECT lot, lot_minutes, ROUND(100.0 * lot_minutes / SUM(lot_minutes) OVER (), 2) AS minutes_share_pct\n"
            f"FROM lm\n"
            f"ORDER BY lot_minutes DESC, lot ASC;"
        )
        return RenderedTask(
            question=(
                f"Attribute each dailies view to the lot of the stage where the viewed take was shot. Using only "
                f"views in the 'remote' channel with a viewed_date from {w0} to {w1} (inclusive), report for each "
                f"lot: lot, lot_minutes (summed minutes) and minutes_share_pct (lot_minutes as a percent of the "
                f"minutes of all those views, rounded to 2 decimals). Largest lot_minutes first; equal minutes in "
                f"order of lot, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("v.channel = 'remote'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT s.stage_id, s.stage_code, COUNT(d.day_id) AS completed_days\n"
            f"FROM sound_stages s\n"
            f"LEFT JOIN shoot_days d ON d.stage_id = s.stage_id\n"
            f"WHERE d.day_result = 'completed' AND {window}\n"
            f"GROUP BY s.stage_id, s.stage_code\n"
            f"ORDER BY s.stage_id ASC;"
        )
        gold = (
            f"SELECT s.stage_id, s.stage_code, COUNT(d.day_id) AS completed_days\n"
            f"FROM sound_stages s\n"
            f"LEFT JOIN shoot_days d ON d.stage_id = s.stage_id AND d.day_result = 'completed' AND {window}\n"
            f"GROUP BY s.stage_id, s.stage_code\n"
            f"ORDER BY s.stage_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below is meant to give every sound stage its completed_days: the number of its "
                f"shoot_days with day_result 'completed' and a shoot_date from {w0} to {w1} (inclusive). Stages "
                f"without such a day are missing from the result, but they must show 0. Correct the query. Return "
                f"stage_id, stage_code, completed_days in ascending stage_id order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("d.day_result = 'completed'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"p.greenlit_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT p.genre, SUM(p.budget_k) AS total_budget_k, COUNT(t.take_id) AS takes_shot\n"
            f"FROM productions p\n"
            f"JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"JOIN scene_takes t ON t.day_id = d.day_id\n"
            f"WHERE p.status != 'shelved' AND {window}\n"
            f"GROUP BY p.genre\n"
            f"ORDER BY p.genre ASC;"
        )
        gold = (
            f"WITH tc AS (\n"
            f"    SELECT d.production_id, COUNT(t.take_id) AS n_takes\n"
            f"    FROM shoot_days d\n"
            f"    JOIN scene_takes t ON t.day_id = d.day_id\n"
            f"    GROUP BY d.production_id\n"
            f")\n"
            f"SELECT p.genre, SUM(p.budget_k) AS total_budget_k, COALESCE(SUM(tc.n_takes), 0) AS takes_shot\n"
            f"FROM productions p\n"
            f"LEFT JOIN tc ON tc.production_id = p.production_id\n"
            f"WHERE p.status != 'shelved' AND {window}\n"
            f"GROUP BY p.genre\n"
            f"ORDER BY p.genre ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below overstates the budget. For productions greenlit (greenlit_date) from {w0} to "
                f"{w1} inclusive and not 'shelved', each genre's total_budget_k has to add the budget_k of every "
                f"production exactly once, however many takes it has, and a production without any take still "
                f"counts. takes_shot is the number of takes shot for those productions. Only genres with such "
                f"productions are listed. Repair it. Return genre, total_budget_k, takes_shot ordered by genre, "
                f"A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("p.status != 'shelved'", _ANY), (window, _ANY), ("LEFT JOIN tc", "JOIN tc")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.shoot_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT p.genre, COUNT(*) AS scored_takes, ROUND(AVG(t.director_score), 2) AS mean_score\n"
            f"FROM productions p\n"
            f"JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"JOIN scene_takes t ON t.day_id = d.day_id\n"
            f"WHERE {window}\n"
            f"GROUP BY p.genre\n"
            f"ORDER BY p.genre ASC;"
        )
        gold = (
            f"SELECT p.genre, COUNT(t.director_score) AS scored_takes, ROUND(AVG(t.director_score), 2) AS mean_score\n"
            f"FROM productions p\n"
            f"JOIN shoot_days d ON d.production_id = p.production_id\n"
            f"JOIN scene_takes t ON t.day_id = d.day_id\n"
            f"WHERE {window}\n"
            f"GROUP BY p.genre\n"
            f"ORDER BY p.genre ASC;"
        )
        return RenderedTask(
            question=(
                f"For all takes shot on days between {w0} and {w1} (both inclusive), whatever their verdict, the "
                f"query below reports per genre how many takes are scored, but it counts every take. scored_takes "
                f"must count only takes that have a director_score; mean_score stays the average director_score "
                f"rounded to 2 decimals (empty if no take is scored). A genre with takes in the range stays listed, "
                f"one without does not. Fix the query and return genre, scored_takes, mean_score in ascending "
                f"genre order."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND t.director_score IS NOT NULL")
            ),
        )

    return [
        TaskSpec(
            "m1_genre_booked_days",
            "moderate",
            "join_having",
            True,
            "Drop cancelled days before grouping by genre; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_lead_gap_days",
            "moderate",
            "date_arithmetic",
            False,
            "Join day -> production -> lead and take AVG and MAX of a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_lens_scores",
            "moderate",
            "filter_agg",
            False,
            "COUNT(t.director_score) skips unscored takes; filter on the stage's is_outdoor.",
            m3,
        ),
        TaskSpec(
            "h1_crew_room_minutes",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the view filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_stages_no_major_fault",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join stages against major or critical faults with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_genre_overtime_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * overtime_days / days_total per genre.",
            h3,
        ),
        TaskSpec(
            "h4_crew_led_views",
            "hard",
            "preagg_fanout",
            True,
            "Count productions and views per crew member separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_genre_print_rank",
            "extra_hard",
            "window_cte",
            True,
            "Count print takes per production first, then RANK within genre.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_seconds_lag",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then subtract LAG and take a running SUM.",
            x2,
        ),
        TaskSpec(
            "x3_lot_remote_share",
            "extra_hard",
            "share_of_total",
            True,
            "Credit views through take, day and stage to the lot; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_stage_completed_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the day filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_genre_budget_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count takes per production, then LEFT JOIN it to productions.",
            b2,
        ),
        TaskSpec(
            "b3_genre_score_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(t.director_score) instead of COUNT(*).",
            b3,
        ),
    ]


# =============================================================================
# COURT DOCKET
# =============================================================================

_COURT_DDL = """CREATE TABLE courtrooms (
    room_id INTEGER PRIMARY KEY,
    room_code TEXT NOT NULL,
    courthouse TEXT NOT NULL,
    seats INTEGER NOT NULL,
    is_remote_capable INTEGER NOT NULL
);

CREATE TABLE attorneys (
    attorney_id INTEGER PRIMARY KEY,
    bar_ref TEXT NOT NULL,
    practice_area TEXT NOT NULL,
    firm_size TEXT NOT NULL,
    admitted_year INTEGER NOT NULL
);

CREATE TABLE legal_cases (
    case_id INTEGER PRIMARY KEY,
    attorney_id INTEGER NOT NULL REFERENCES attorneys(attorney_id),
    case_code TEXT NOT NULL,
    case_type TEXT NOT NULL,
    claim_eur REAL NOT NULL,
    filed_date TEXT NOT NULL,
    disposition TEXT NOT NULL
);

CREATE TABLE hearings (
    hearing_id INTEGER PRIMARY KEY,
    room_id INTEGER NOT NULL REFERENCES courtrooms(room_id),
    case_id INTEGER NOT NULL REFERENCES legal_cases(case_id),
    hearing_date TEXT NOT NULL,
    scheduled_min INTEGER NOT NULL,
    actual_min INTEGER,
    outcome TEXT NOT NULL
);

CREATE TABLE motions (
    motion_id INTEGER PRIMARY KEY,
    hearing_id INTEGER NOT NULL REFERENCES hearings(hearing_id),
    motion_kind TEXT NOT NULL,
    ruling TEXT NOT NULL,
    brief_pages INTEGER
);

CREATE TABLE room_outages (
    outage_id INTEGER PRIMARY KEY,
    room_id INTEGER NOT NULL REFERENCES courtrooms(room_id),
    outage_date TEXT NOT NULL,
    cause TEXT NOT NULL,
    hours_closed REAL NOT NULL,
    reopened_date TEXT
);

CREATE TABLE docket_fees (
    fee_id INTEGER PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES legal_cases(case_id),
    attorney_id INTEGER NOT NULL REFERENCES attorneys(attorney_id),
    paid_date TEXT NOT NULL,
    amount_eur REAL NOT NULL,
    method TEXT NOT NULL
);"""

_COURT_LAST_DAY = "2025-11-30"
_COURT_TYPES = ("contract", "contract", "tort", "family", "labor")


def _court_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 4402)
    # Room 6 is a seminar room that never hosts a hearing.
    room_rows = [
        (1, f"R-{101 + seed % 4}", "Riverside", 80, 1),
        (2, f"R-{102 + seed % 4}", "Riverside", 40, 0),
        (3, f"OT-{seed % 4 + 1}", "Old Town", 120, 0),
        (4, f"OT-{seed % 4 + 5}", "Old Town", 30, 1),
        (5, f"HB-{seed % 4 + 1}", "Harbor", 60, 1),
        (6, f"HB-{seed % 4 + 7}", "Harbor", 20, 0),
    ]
    # Attorneys 1 and 2 practise arbitration, whose hearings are never timed. Attorneys 23 and 24 file nothing.
    attorney_rows = [
        (
            aid,
            f"BAR{seed % 19:02d}/{aid:03d}",
            "arbitration" if aid <= 2 else rng.choice(("civil", "employment", "family_law", "commercial")),
            rng.choice(("solo", "small", "small", "large")),
            rng.randint(1996, 2024),
        )
        for aid in range(1, 25)
    ]

    case_rows = []
    for aid in range(1, 23):
        for _ in range(rng.randint(1, 3)):
            roll = rng.random()
            disposition = (
                "pending"
                if roll < 0.3
                else ("settled" if roll < 0.55 else ("judgment" if roll < 0.85 else "dismissed"))
            )
            case_rows.append(
                (
                    len(case_rows) + 1,
                    aid,
                    f"CV{seed % 13:02d}-{len(case_rows) + 1:04d}",
                    rng.choice(_COURT_TYPES),
                    rng.choice((8000.0, 15000.0, 40000.0, 120000.0, 350000.0)),
                    rand_date(rng, "2023-05-01", "2025-05-31"),
                    disposition,
                )
            )
    # Case 1 is the only tax case, filed early; the others stay out of that type.
    first = case_rows[0]
    case_rows[0] = (*first[:3], "tax", first[4], "2023-06-12", first[6])

    room_weights = {1: 26, 2: 14, 3: 24, 4: 12, 5: 18}
    rooms = tuple(room_weights)
    weights = tuple(room_weights.values())
    arbitration = {row[0] for row in attorney_rows if row[2] == "arbitration"}
    hearing_rows = []
    motion_rows = []
    hearing_dates = {}
    for case in case_rows:
        # About one case in five was settled or dismissed before any hearing was listed.
        for _ in range(0 if rng.random() < 0.2 else rng.randint(2, 6)):
            hid = len(hearing_rows) + 1
            hearing_date = rand_date(rng, add_days(case[5], 10), min(add_days(case[5], 320), _COURT_LAST_DAY))
            roll = rng.random()
            outcome = "held" if roll < 0.6 else ("adjourned" if roll < 0.85 else "vacated")
            scheduled = rng.choice((30, 45, 60, 90, 120))
            timed = outcome != "vacated" and case[1] not in arbitration
            actual = rng.randint(15, 150) if timed else None
            hearing_rows.append(
                (hid, rng.choices(rooms, weights=weights)[0], case[0], hearing_date, scheduled, actual, outcome)
            )
            hearing_dates[hid] = hearing_date
            if outcome != "held":
                continue
            for _ in range(rng.randint(0, 3)):
                roll = rng.random()
                ruling = "granted" if roll < 0.4 else ("denied" if roll < 0.85 else "withdrawn")
                pages = None if rng.random() < 0.2 else rng.randint(2, 40)
                motion_rows.append(
                    (
                        len(motion_rows) + 1,
                        hid,
                        rng.choice(("dismiss", "compel", "continuance", "summary")),
                        ruling,
                        pages,
                    )
                )

    fee_rows = []
    for case in case_rows:
        for _ in range(rng.randint(0, 3)):
            paid = add_days(case[5], rng.randint(0, 300))
            if paid > _COURT_LAST_DAY:
                continue
            fee_rows.append(
                (
                    len(fee_rows) + 1,
                    case[0],
                    case[1],
                    paid,
                    rng.choice((50.0, 120.0, 250.0, 400.0, 900.0, 1500.0)),
                    "transfer" if rng.random() < 0.6 else "card",
                )
            )

    outage_rows = []
    for room_id in range(1, 6):
        for _ in range(rng.randint(3, 6)):
            outage_date = rand_date(rng, "2024-01-08", _COURT_LAST_DAY)
            roll = rng.random()
            cause = "maintenance" if roll < 0.5 else ("power" if roll < 0.8 else "security")
            reopened = add_days(outage_date, rng.randint(1, 6))
            if reopened > _COURT_LAST_DAY or rng.random() < 0.1:
                reopened = None
            outage_rows.append(
                (len(outage_rows) + 1, room_id, outage_date, cause, round(rng.uniform(1.0, 48.0), 1), reopened)
            )

    return join_inserts(
        [
            make_inserts(
                "courtrooms", ["room_id", "room_code", "courthouse", "seats", "is_remote_capable"], room_rows
            ),
            make_inserts(
                "attorneys", ["attorney_id", "bar_ref", "practice_area", "firm_size", "admitted_year"], attorney_rows
            ),
            make_inserts(
                "legal_cases",
                ["case_id", "attorney_id", "case_code", "case_type", "claim_eur", "filed_date", "disposition"],
                case_rows,
            ),
            make_inserts(
                "hearings",
                ["hearing_id", "room_id", "case_id", "hearing_date", "scheduled_min", "actual_min", "outcome"],
                hearing_rows,
            ),
            make_inserts("motions", ["motion_id", "hearing_id", "motion_kind", "ruling", "brief_pages"], motion_rows),
            make_inserts(
                "room_outages",
                ["outage_id", "room_id", "outage_date", "cause", "hours_closed", "reopened_date"],
                outage_rows,
            ),
            make_inserts(
                "docket_fees", ["fee_id", "case_id", "attorney_id", "paid_date", "amount_eur", "method"], fee_rows
            ),
        ]
    )


def _court_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        min_hearings = pick_variant((9, 10, 9, 10), v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT c.case_type, COUNT(h.hearing_id) AS hearing_count, SUM(h.scheduled_min) AS booked_minutes\n"
            f"FROM legal_cases c\n"
            f"JOIN hearings h ON h.case_id = c.case_id\n"
            f"WHERE h.outcome != 'vacated' AND {window}\n"
            f"GROUP BY c.case_type\n"
            f"HAVING COUNT(h.hearing_id) >= {min_hearings}\n"
            f"ORDER BY booked_minutes DESC, c.case_type ASC;"
        )
        threshold_on_all = (
            f"SELECT c.case_type, SUM(CASE WHEN h.outcome != 'vacated' THEN 1 ELSE 0 END) AS hearing_count,\n"
            f"       SUM(CASE WHEN h.outcome != 'vacated' THEN h.scheduled_min ELSE 0 END) AS booked_minutes\n"
            f"FROM legal_cases c\n"
            f"JOIN hearings h ON h.case_id = c.case_id\n"
            f"WHERE {window}\n"
            f"GROUP BY c.case_type\n"
            f"HAVING COUNT(*) >= {min_hearings}\n"
            f"ORDER BY booked_minutes DESC, c.case_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Hearings with the outcome 'vacated' never took place, so leave them out. Among the remaining "
                f"hearings whose hearing_date falls from {w0} to {w1} (the two dates included), which case types "
                f"have at least {min_hearings} of them? Output case_type, hearing_count and booked_minutes (the "
                f"total of scheduled_min). Put the type with the most booked_minutes first and break ties with "
                f"case_type in alphabetical order."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("h.outcome != 'vacated'", _ANY),
                (window, _ANY),
                (f"COUNT(h.hearing_id) >= {min_hearings}", _ANY),
                ("ORDER BY booked_minutes DESC", "ORDER BY hearing_count DESC"),
            )
            + (threshold_on_all,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        wait = "julianday(h.hearing_date) - julianday(c.filed_date)"
        gold = (
            f"SELECT a.firm_size, COUNT(h.hearing_id) AS hearing_count,\n"
            f"       ROUND(AVG({wait}), 1) AS mean_wait_days,\n"
            f"       MAX({wait}) AS max_wait_days\n"
            f"FROM hearings h\n"
            f"JOIN legal_cases c ON c.case_id = h.case_id\n"
            f"JOIN attorneys a ON a.attorney_id = c.attorney_id\n"
            f"WHERE h.outcome = 'held' AND c.disposition != 'dismissed' AND {window}\n"
            f"GROUP BY a.firm_size;"
        )
        return RenderedTask(
            question=(
                f"Define the wait of a hearing as the days between the filed_date of its case and its "
                f"hearing_date, computed with julianday. Consider the hearings that were held (outcome = 'held'), "
                f"dated {w0} up to {w1} inclusive, whose case was not dismissed (disposition is not 'dismissed'). "
                f"For the firm_size of the attorney that owns each case, return firm_size, hearing_count, "
                f"mean_wait_days (average wait with 1 decimal) and max_wait_days (the longest wait)."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold, ("h.outcome = 'held'", _ANY), ("c.disposition != 'dismissed'", _ANY), (window, _ANY)
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT m.motion_kind, COUNT(m.motion_id) AS motion_count, COUNT(m.brief_pages) AS paged_motions,\n"
            f"       ROUND(AVG(m.brief_pages), 2) AS mean_pages\n"
            f"FROM motions m\n"
            f"JOIN hearings h ON h.hearing_id = m.hearing_id\n"
            f"JOIN courtrooms r ON r.room_id = h.room_id\n"
            f"WHERE r.is_remote_capable = 1 AND m.ruling != 'withdrawn' AND {window}\n"
            f"GROUP BY m.motion_kind;"
        )
        return RenderedTask(
            question=(
                f"Summarise motions per motion_kind. Count a motion only if it was argued in a courtroom that can "
                f"host remote parties (is_remote_capable = 1), its hearing_date is from {w0} to {w1} (both dates "
                f"inclusive), and its ruling is not 'withdrawn'. Report motion_count, paged_motions (motions that "
                f"state a brief_pages value) and mean_pages (average brief_pages to 2 decimals) next to "
                f"motion_kind."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("r.is_remote_capable = 1", _ANY),
                ("m.ruling != 'withdrawn'", _ANY),
                (window, _ANY),
                ("COUNT(m.brief_pages)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"c.filed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT a.attorney_id, a.bar_ref, COALESCE(SUM(c.claim_eur), 0) AS contract_claims\n"
            f"FROM attorneys a\n"
            f"LEFT JOIN legal_cases c ON c.attorney_id = a.attorney_id AND c.case_type = 'contract' AND {window}\n"
            f"GROUP BY a.attorney_id, a.bar_ref\n"
            f"ORDER BY contract_claims DESC, a.attorney_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Give one row for each attorney, even for one with no matching case: attorney_id, bar_ref and "
                f"contract_claims, the sum of claim_eur over the attorney's cases of case_type 'contract' filed "
                f"between {w0} and {w1} (inclusive), or 0 if there is none. Rank by contract_claims with the "
                f"biggest first; use the smaller attorney_id first when two are level."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("c.case_type = 'contract'", _ANY),
                (window, _ANY),
                ("c.attorney_id = a.attorney_id AND c.case_type", "c.attorney_id = a.attorney_id\nWHERE c.case_type"),
                ("COALESCE(SUM(c.claim_eur), 0)", "SUM(c.claim_eur)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V4_SHORT_WINDOWS, v)
        window = f"o.outage_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT r.room_id, r.room_code, r.courthouse\n"
            f"FROM courtrooms r\n"
            f"LEFT JOIN room_outages o ON o.room_id = r.room_id AND o.cause IN ('power', 'security') AND {window}\n"
            f"WHERE o.outage_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"List the courtrooms that had no closure caused by 'power' or 'security' (room_outages.cause) "
                f"with an outage_date from {s0} through {s1}, endpoints included. Closures that were already "
                f"reopened count as well. Show room_id, room_code, courthouse."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("o.cause IN ('power', 'security')", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT r.courthouse, COUNT(h.hearing_id) AS hearings_total,\n"
            f"       SUM(CASE WHEN h.outcome = 'adjourned' THEN 1 ELSE 0 END) AS adjourned_count,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN h.outcome = 'adjourned' THEN 1 ELSE 0 END) / COUNT(h.hearing_id), 2) "
            f"AS adjourned_pct\n"
            f"FROM hearings h\n"
            f"JOIN courtrooms r ON r.room_id = h.room_id\n"
            f"WHERE {window}\n"
            f"GROUP BY r.courthouse;"
        )
        return RenderedTask(
            question=(
                f"For every courthouse, consider the hearings held in its rooms with a hearing_date between {w0} "
                f"and {w1} (both days count). Return courthouse, hearings_total (all those hearings), "
                f"adjourned_count (those with the outcome 'adjourned') and adjourned_pct, which is adjourned_count "
                f"divided by hearings_total times 100, rounded to 2 decimals. Courthouses without a hearing in the "
                f"range are not shown."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (
                    "h.outcome = 'adjourned' THEN 1 ELSE 0 END) / COUNT",
                    "h.outcome != 'held' THEN 1 ELSE 0 END) / COUNT",
                ),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        case_window = f"filed_date BETWEEN '{w0}' AND '{w1}'"
        fee_window = f"paid_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH cc AS (\n"
            f"    SELECT attorney_id, COUNT(case_id) AS n_cases FROM legal_cases WHERE {case_window} "
            f"GROUP BY attorney_id\n"
            f"),\n"
            f"fc AS (\n"
            f"    SELECT attorney_id, COUNT(fee_id) AS n_fees FROM docket_fees WHERE {fee_window} "
            f"GROUP BY attorney_id\n"
            f")\n"
            f"SELECT a.bar_ref, COALESCE(cc.n_cases, 0) AS cases_filed, COALESCE(fc.n_fees, 0) AS fees_booked\n"
            f"FROM attorneys a\n"
            f"LEFT JOIN cc ON cc.attorney_id = a.attorney_id\n"
            f"LEFT JOIN fc ON fc.attorney_id = a.attorney_id\n"
            f"ORDER BY a.bar_ref ASC;"
        )
        fanned_out = (
            f"SELECT a.bar_ref, COUNT(c.case_id) AS cases_filed, COUNT(f.fee_id) AS fees_booked\n"
            f"FROM attorneys a\n"
            f"LEFT JOIN legal_cases c ON c.attorney_id = a.attorney_id AND c.{case_window}\n"
            f"LEFT JOIN docket_fees f ON f.attorney_id = a.attorney_id AND f.{fee_window}\n"
            f"GROUP BY a.attorney_id, a.bar_ref\n"
            f"ORDER BY a.bar_ref ASC;"
        )
        return RenderedTask(
            question=(
                f"Produce a line per attorney, sorted by bar_ref from A to Z: cases_filed counts the attorney's "
                f"legal_cases with a filed_date from {w0} to {w1} inclusive, fees_booked counts the docket_fees "
                f"booked for that attorney (docket_fees.attorney_id) with a paid_date in the same period. Each case "
                f"and each fee is counted once, and an attorney with none gets 0. Output bar_ref, cases_filed, "
                f"fees_booked."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (case_window, _ANY), (fee_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        top_k = pick_variant((2, 2, 3, 2), v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH gm AS (\n"
            f"    SELECT a.practice_area, a.attorney_id, COUNT(m.motion_id) AS granted_motions\n"
            f"    FROM attorneys a\n"
            f"    JOIN legal_cases c ON c.attorney_id = a.attorney_id\n"
            f"    JOIN hearings h ON h.case_id = c.case_id\n"
            f"    JOIN motions m ON m.hearing_id = h.hearing_id\n"
            f"    WHERE m.ruling = 'granted' AND {window}\n"
            f"    GROUP BY a.practice_area, a.attorney_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT practice_area, attorney_id, granted_motions,\n"
            f"           ROW_NUMBER() OVER (PARTITION BY practice_area ORDER BY granted_motions DESC, "
            f"attorney_id ASC) AS area_pos\n"
            f"    FROM gm\n"
            f")\n"
            f"SELECT practice_area, attorney_id, granted_motions, area_pos\n"
            f"FROM rk\n"
            f"WHERE area_pos <= {top_k}\n"
            f"ORDER BY practice_area ASC, area_pos ASC;"
        )
        return RenderedTask(
            question=(
                f"Per attorney, count the motions whose ruling is 'granted' and whose hearing_date lies between "
                f"{w0} and {w1} (inclusive); attorneys with none are left out. Inside each practice_area number "
                f"the attorneys 1, 2, 3, ... with ROW_NUMBER(), most granted motions first, and give the lower "
                f"attorney_id the earlier number when counts are equal (so no two share a number). Keep the first "
                f"{top_k} per practice_area. Return practice_area, attorney_id, granted_motions, area_pos, ordered "
                f"by practice_area and then area_pos."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("m.ruling = 'granted'", _ANY),
                (window, _ANY),
                (f"area_pos <= {top_k}", _ANY),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"paid_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mf AS (\n"
            f"    SELECT substr(paid_date, 1, 7) AS paid_month, SUM(amount_eur) AS month_fees\n"
            f"    FROM docket_fees\n"
            f"    WHERE method = 'transfer' AND {window}\n"
            f"    GROUP BY substr(paid_date, 1, 7)\n"
            f")\n"
            f"SELECT paid_month, month_fees,\n"
            f"       month_fees - LAG(month_fees) OVER (ORDER BY paid_month) AS fee_change,\n"
            f"       SUM(month_fees) OVER (ORDER BY paid_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
            f"AS fees_to_date\n"
            f"FROM mf\n"
            f"ORDER BY paid_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Use docket_fees paid by 'transfer' (method) with a paid_date from {w0} to {w1}, limits "
                f"included. Per month of paid_date (YYYY-MM), month_fees is the sum of amount_eur; months without "
                f"such a fee do not appear. Add fee_change, month_fees minus the month_fees of the closest earlier "
                f"month in the result (NULL in the first row), and fees_to_date, the running total of month_fees "
                f"from the first month to the current one. Return paid_month, month_fees, fee_change, "
                f"fees_to_date in calendar order."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("method = 'transfer'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.paid_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH tf AS (\n"
            f"    SELECT c.case_type, SUM(f.amount_eur) AS type_fees\n"
            f"    FROM docket_fees f\n"
            f"    JOIN legal_cases c ON c.case_id = f.case_id\n"
            f"    WHERE f.method = 'card' AND {window}\n"
            f"    GROUP BY c.case_type\n"
            f")\n"
            f"SELECT case_type, type_fees, ROUND(100.0 * type_fees / SUM(type_fees) OVER (), 2) AS fee_share_pct\n"
            f"FROM tf\n"
            f"ORDER BY type_fees DESC, case_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Attribute each docket fee to the case_type of its case. Only fees paid by 'card' with a "
                f"paid_date from {w0} to {w1} (inclusive) are used. For each case_type show type_fees (sum of "
                f"amount_eur) and fee_share_pct, the percentage of all those fees that falls on the type, rounded "
                f"to 2 decimals. Columns: case_type, type_fees, fee_share_pct. Largest type_fees first, then "
                f"case_type A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("f.method = 'card'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT r.room_id, r.room_code, COUNT(h.hearing_id) AS held_hearings\n"
            f"FROM courtrooms r\n"
            f"LEFT JOIN hearings h ON h.room_id = r.room_id\n"
            f"WHERE h.outcome = 'held' AND {window}\n"
            f"GROUP BY r.room_id, r.room_code\n"
            f"ORDER BY r.room_id ASC;"
        )
        gold = (
            f"SELECT r.room_id, r.room_code, COUNT(h.hearing_id) AS held_hearings\n"
            f"FROM courtrooms r\n"
            f"LEFT JOIN hearings h ON h.room_id = r.room_id AND h.outcome = 'held' AND {window}\n"
            f"GROUP BY r.room_id, r.room_code\n"
            f"ORDER BY r.room_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Below is a query that should show, for every courtroom, held_hearings: the hearings in that room "
                f"with outcome 'held' and a hearing_date from {w0} to {w1} (inclusive). Rooms that had no such "
                f"hearing are dropped, though they should be listed with 0. Correct it. Return room_id, room_code, "
                f"held_hearings ordered by room_id, lowest first."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("h.outcome = 'held'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"c.filed_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT c.case_type, SUM(c.claim_eur) AS total_claim_eur, COUNT(h.hearing_id) AS hearings_listed\n"
            f"FROM legal_cases c\n"
            f"JOIN hearings h ON h.case_id = c.case_id\n"
            f"WHERE c.disposition != 'pending' AND {window}\n"
            f"GROUP BY c.case_type\n"
            f"ORDER BY c.case_type ASC;"
        )
        gold = (
            f"WITH hc AS (\n"
            f"    SELECT case_id, COUNT(*) AS n_hearings FROM hearings GROUP BY case_id\n"
            f")\n"
            f"SELECT c.case_type, SUM(c.claim_eur) AS total_claim_eur, COALESCE(SUM(hc.n_hearings), 0) AS hearings_listed\n"
            f"FROM legal_cases c\n"
            f"LEFT JOIN hc ON hc.case_id = c.case_id\n"
            f"WHERE c.disposition != 'pending' AND {window}\n"
            f"GROUP BY c.case_type\n"
            f"ORDER BY c.case_type ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below inflates the claims. For cases with a filed_date from {w0} to {w1} (inclusive) "
                f"that are not 'pending' (disposition), total_claim_eur has to add up the claim_eur of each case "
                f"a single time no matter how many hearings it has, and a case without hearings still belongs in "
                f"it. hearings_listed is the number of hearings of those cases, whatever their outcome. Only case "
                f"types with such cases are listed. Please repair the query. Columns: case_type, total_claim_eur, "
                f"hearings_listed; order by case_type ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("c.disposition != 'pending'", _ANY), (window, _ANY), ("LEFT JOIN hc", "JOIN hc")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"h.hearing_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT a.practice_area, COUNT(*) AS timed_hearings, ROUND(AVG(h.actual_min), 1) AS mean_actual_min\n"
            f"FROM attorneys a\n"
            f"JOIN legal_cases c ON c.attorney_id = a.attorney_id\n"
            f"JOIN hearings h ON h.case_id = c.case_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.practice_area\n"
            f"ORDER BY a.practice_area ASC;"
        )
        gold = (
            f"SELECT a.practice_area, COUNT(h.actual_min) AS timed_hearings, ROUND(AVG(h.actual_min), 1) AS mean_actual_min\n"
            f"FROM attorneys a\n"
            f"JOIN legal_cases c ON c.attorney_id = a.attorney_id\n"
            f"JOIN hearings h ON h.case_id = c.case_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.practice_area\n"
            f"ORDER BY a.practice_area ASC;"
        )
        return RenderedTask(
            question=(
                f"For hearings of any outcome dated {w0} to {w1} (both ends inclusive), the query below should "
                f"report per practice_area of the case's attorney how many hearings have a recorded actual_min "
                f"(timed_hearings) and their average actual_min, rounded to 1 decimal (mean_actual_min, empty when "
                f"nothing was recorded). At present timed_hearings counts all hearings. A practice_area with at "
                f"least one hearing in the range must stay in the result. Fix it, returning practice_area, "
                f"timed_hearings, mean_actual_min ordered by practice_area."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND h.actual_min IS NOT NULL")
            ),
        )

    return [
        TaskSpec(
            "m1_type_hearing_load",
            "moderate",
            "join_having",
            True,
            "Drop vacated hearings before grouping by case_type; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_firm_wait_days",
            "moderate",
            "date_arithmetic",
            False,
            "Join hearing -> case -> attorney and take AVG and MAX of a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_kind_brief_pages",
            "moderate",
            "filter_agg",
            False,
            "COUNT(m.brief_pages) skips motions without pages; filter on the room's remote capability.",
            m3,
        ),
        TaskSpec(
            "h1_attorney_contract_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the case filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_rooms_no_power_outage",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join rooms against power or security outages with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_house_adjourned_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * adjourned_count / hearings_total per courthouse.",
            h3,
        ),
        TaskSpec(
            "h4_attorney_cases_fees",
            "hard",
            "preagg_fanout",
            True,
            "Count cases and fees per attorney separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_area_granted_rank",
            "extra_hard",
            "window_cte",
            True,
            "Count granted motions per attorney first, then ROW_NUMBER within practice_area.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_fees_lag",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then subtract LAG and take a running SUM.",
            x2,
        ),
        TaskSpec(
            "x3_type_card_share",
            "extra_hard",
            "share_of_total",
            True,
            "Sum card fees per case_type through the case; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_room_held_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the hearing filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_type_claims_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count hearings per case, then LEFT JOIN it to legal_cases.",
            b2,
        ),
        TaskSpec(
            "b3_area_timed_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(h.actual_min) instead of COUNT(*).",
            b3,
        ),
    ]


# =============================================================================
# WASTE RECYCLING
# =============================================================================

_WASTE_DDL = """CREATE TABLE transfer_stations (
    station_id INTEGER PRIMARY KEY,
    station_code TEXT NOT NULL,
    district TEXT NOT NULL,
    capacity_t INTEGER NOT NULL,
    is_automated INTEGER NOT NULL
);

CREATE TABLE haulers (
    hauler_id INTEGER PRIMARY KEY,
    hauler_ref TEXT NOT NULL,
    fleet_type TEXT NOT NULL,
    size_band TEXT NOT NULL,
    since_year INTEGER NOT NULL
);

CREATE TABLE collection_contracts (
    contract_id INTEGER PRIMARY KEY,
    hauler_id INTEGER NOT NULL REFERENCES haulers(hauler_id),
    contract_code TEXT NOT NULL,
    waste_stream TEXT NOT NULL,
    rate_per_t REAL NOT NULL,
    signed_date TEXT NOT NULL,
    contract_state TEXT NOT NULL
);

CREATE TABLE deliveries (
    delivery_id INTEGER PRIMARY KEY,
    station_id INTEGER NOT NULL REFERENCES transfer_stations(station_id),
    contract_id INTEGER NOT NULL REFERENCES collection_contracts(contract_id),
    delivery_date TEXT NOT NULL,
    declared_t REAL NOT NULL,
    weighed_t REAL,
    intake_state TEXT NOT NULL
);

CREATE TABLE load_audits (
    audit_id INTEGER PRIMARY KEY,
    delivery_id INTEGER NOT NULL REFERENCES deliveries(delivery_id),
    auditor_ref TEXT NOT NULL,
    contaminant_pct REAL,
    audit_result TEXT NOT NULL
);

CREATE TABLE station_breakdowns (
    breakdown_id INTEGER PRIMARY KEY,
    station_id INTEGER NOT NULL REFERENCES transfer_stations(station_id),
    breakdown_date TEXT NOT NULL,
    severity TEXT NOT NULL,
    downtime_h REAL NOT NULL,
    repaired_date TEXT
);

CREATE TABLE gate_fees (
    fee_id INTEGER PRIMARY KEY,
    delivery_id INTEGER NOT NULL REFERENCES deliveries(delivery_id),
    hauler_id INTEGER NOT NULL REFERENCES haulers(hauler_id),
    billed_date TEXT NOT NULL,
    fee_eur REAL NOT NULL,
    billing_mode TEXT NOT NULL
);"""

_WASTE_LAST_DAY = "2025-11-30"
_WASTE_STREAMS = ("glass", "paper", "paper", "organic", "plastic")


def _waste_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 4403)
    # Station 5 has no weighbridge, so it never records weighed_t. Station 6 is a closed depot with no traffic.
    station_rows = [
        (1, f"TS-N{seed % 6}", "Northfield", 400, 0),
        (2, f"TS-M{seed % 6}", "Northfield", 250, 1),
        (3, f"TS-K{seed % 6}", "Kilnworth", 600, 0),
        (4, f"TS-L{seed % 6}", "Kilnworth", 180, 1),
        (5, f"TS-D{seed % 6}", "Docks", 500, 0),
        (6, f"TS-X{seed % 6}", "Docks", 150, 0),
    ]
    # Haulers 19 and 20 hold no contract.
    hauler_rows = [
        (
            hid,
            f"HL{seed % 23:02d}-{hid:03d}",
            rng.choice(("municipal", "contractor", "contractor", "coop")),
            rng.choice(("small", "mid", "mid", "large")),
            rng.randint(1998, 2024),
        )
        for hid in range(1, 21)
    ]

    contract_rows = []
    for hid in range(1, 19):
        for _ in range(rng.randint(1, 3)):
            roll = rng.random()
            state = "active" if roll < 0.65 else ("lapsed" if roll < 0.85 else "terminated")
            contract_rows.append(
                (
                    len(contract_rows) + 1,
                    hid,
                    f"WC{seed % 7}-{len(contract_rows) + 1:04d}",
                    rng.choice(_WASTE_STREAMS),
                    rng.choice((18.0, 25.0, 32.0, 45.0, 60.0)),
                    rand_date(rng, "2023-04-01", "2025-06-30"),
                    state,
                )
            )
    # Contract 1 is the only metal contract and is signed early.
    first = contract_rows[0]
    contract_rows[0] = (*first[:3], "metal", first[4], "2023-05-08", "active")

    station_weights = {1: 24, 2: 16, 3: 26, 4: 12, 5: 18}
    stations = tuple(station_weights)
    weights = tuple(station_weights.values())
    delivery_rows = []
    delivery_dates = {}
    for contract in contract_rows:
        # About one contract in six has not delivered anything yet.
        if rng.random() < 0.17:
            continue
        for _ in range(rng.randint(3, 9)):
            did = len(delivery_rows) + 1
            delivery_date = rand_date(rng, add_days(contract[5], 5), min(add_days(contract[5], 420), _WASTE_LAST_DAY))
            roll = rng.random()
            state = "accepted" if roll < 0.65 else ("partial" if roll < 0.85 else "rejected")
            station = rng.choices(stations, weights=weights)[0]
            declared = rng.choice((4.0, 6.5, 8.0, 10.5, 12.0, 15.5))
            weighed = None if station == 5 or state == "rejected" else round(declared * rng.uniform(0.85, 1.1) * 2) / 2
            delivery_rows.append((did, station, contract[0], delivery_date, declared, weighed, state))
            delivery_dates[did] = delivery_date

    audit_rows = []
    for delivery in delivery_rows:
        if rng.random() < 0.35:
            continue
        roll = rng.random()
        result = "pass" if roll < 0.55 else ("warn" if roll < 0.8 else "fail")
        pct = None if rng.random() < 0.2 else round(rng.uniform(0.5, 25.0), 1)
        audit_rows.append((len(audit_rows) + 1, delivery[0], f"AU{rng.randint(1, 9)}", pct, result))

    contract_haulers = {row[0]: row[1] for row in contract_rows}
    fee_rows = []
    for delivery in delivery_rows:
        if delivery[6] == "rejected" or rng.random() < 0.3:
            continue
        billed = add_days(delivery[3], rng.randint(0, 40))
        if billed > _WASTE_LAST_DAY:
            continue
        fee_rows.append(
            (
                len(fee_rows) + 1,
                delivery[0],
                contract_haulers[delivery[2]],
                billed,
                rng.choice((40.0, 75.0, 120.0, 200.0, 350.0)),
                "invoice" if rng.random() < 0.6 else "prepaid",
            )
        )

    breakdown_rows = []
    for station_id in range(1, 6):
        for _ in range(rng.randint(3, 6)):
            when = rand_date(rng, "2024-01-08", _WASTE_LAST_DAY)
            roll = rng.random()
            severity = "low" if roll < 0.5 else ("high" if roll < 0.8 else "severe")
            repaired = add_days(when, rng.randint(1, 9))
            if repaired > _WASTE_LAST_DAY or rng.random() < 0.1:
                repaired = None
            breakdown_rows.append(
                (len(breakdown_rows) + 1, station_id, when, severity, round(rng.uniform(1.0, 60.0), 1), repaired)
            )

    return join_inserts(
        [
            make_inserts(
                "transfer_stations",
                ["station_id", "station_code", "district", "capacity_t", "is_automated"],
                station_rows,
            ),
            make_inserts("haulers", ["hauler_id", "hauler_ref", "fleet_type", "size_band", "since_year"], hauler_rows),
            make_inserts(
                "collection_contracts",
                [
                    "contract_id",
                    "hauler_id",
                    "contract_code",
                    "waste_stream",
                    "rate_per_t",
                    "signed_date",
                    "contract_state",
                ],
                contract_rows,
            ),
            make_inserts(
                "deliveries",
                [
                    "delivery_id",
                    "station_id",
                    "contract_id",
                    "delivery_date",
                    "declared_t",
                    "weighed_t",
                    "intake_state",
                ],
                delivery_rows,
            ),
            make_inserts(
                "load_audits",
                ["audit_id", "delivery_id", "auditor_ref", "contaminant_pct", "audit_result"],
                audit_rows,
            ),
            make_inserts(
                "station_breakdowns",
                ["breakdown_id", "station_id", "breakdown_date", "severity", "downtime_h", "repaired_date"],
                breakdown_rows,
            ),
            make_inserts(
                "gate_fees", ["fee_id", "delivery_id", "hauler_id", "billed_date", "fee_eur", "billing_mode"], fee_rows
            ),
        ]
    )


def _waste_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        min_loads = pick_variant((14, 16, 14, 16), v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT cc.waste_stream, COUNT(d.delivery_id) AS load_count, SUM(d.declared_t) AS declared_total\n"
            f"FROM collection_contracts cc\n"
            f"JOIN deliveries d ON d.contract_id = cc.contract_id\n"
            f"WHERE d.intake_state != 'rejected' AND {window}\n"
            f"GROUP BY cc.waste_stream\n"
            f"HAVING COUNT(d.delivery_id) >= {min_loads}\n"
            f"ORDER BY declared_total DESC, cc.waste_stream ASC;"
        )
        threshold_on_all = (
            f"SELECT cc.waste_stream, SUM(CASE WHEN d.intake_state != 'rejected' THEN 1 ELSE 0 END) AS load_count,\n"
            f"       SUM(CASE WHEN d.intake_state != 'rejected' THEN d.declared_t ELSE 0 END) AS declared_total\n"
            f"FROM collection_contracts cc\n"
            f"JOIN deliveries d ON d.contract_id = cc.contract_id\n"
            f"WHERE {window}\n"
            f"GROUP BY cc.waste_stream\n"
            f"HAVING COUNT(*) >= {min_loads}\n"
            f"ORDER BY declared_total DESC, cc.waste_stream ASC;"
        )
        return RenderedTask(
            question=(
                f"A delivery whose intake_state is 'rejected' was turned away at the gate and must not be "
                f"counted. Take the remaining deliveries with a delivery_date on or after {w0} and on or before "
                f"{w1}, and group them by the waste_stream of their contract. Keep only streams with {min_loads} "
                f"or more such deliveries. Output waste_stream, load_count and declared_total (sum of declared_t), "
                f"the stream with the largest declared_total first and alphabetical waste_stream among equal "
                f"totals."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.intake_state != 'rejected'", _ANY),
                (window, _ANY),
                (f"COUNT(d.delivery_id) >= {min_loads}", _ANY),
                ("ORDER BY declared_total DESC", "ORDER BY load_count DESC"),
            )
            + (threshold_on_all,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        lag = "julianday(d.delivery_date) - julianday(cc.signed_date)"
        gold = (
            f"SELECT h.fleet_type, COUNT(d.delivery_id) AS load_count,\n"
            f"       ROUND(AVG({lag}), 1) AS mean_lag_days,\n"
            f"       MAX({lag}) AS max_lag_days\n"
            f"FROM deliveries d\n"
            f"JOIN collection_contracts cc ON cc.contract_id = d.contract_id\n"
            f"JOIN haulers h ON h.hauler_id = cc.hauler_id\n"
            f"WHERE cc.contract_state = 'active' AND d.intake_state = 'accepted' AND {window}\n"
            f"GROUP BY h.fleet_type;"
        )
        return RenderedTask(
            question=(
                f"The lag of a delivery is julianday(delivery_date) minus julianday(signed_date) of its contract. "
                f"Use fully accepted deliveries (intake_state = 'accepted') delivered between {w0} and {w1}, "
                f"inclusive, on contracts whose contract_state is 'active'. Per fleet_type of the hauler holding "
                f"the contract, give fleet_type, load_count, mean_lag_days (average lag, 1 decimal place) and "
                f"max_lag_days (the largest lag)."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold, ("cc.contract_state = 'active'", _ANY), ("d.intake_state = 'accepted'", _ANY), (window, _ANY)
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT s.district, COUNT(a.audit_id) AS audit_count, COUNT(a.contaminant_pct) AS measured_audits,\n"
            f"       ROUND(AVG(a.contaminant_pct), 2) AS mean_contaminant_pct\n"
            f"FROM load_audits a\n"
            f"JOIN deliveries d ON d.delivery_id = a.delivery_id\n"
            f"JOIN transfer_stations s ON s.station_id = d.station_id\n"
            f"WHERE s.is_automated = 0 AND a.audit_result != 'pass' AND {window}\n"
            f"GROUP BY s.district;"
        )
        return RenderedTask(
            question=(
                f"Audits are of interest when their audit_result is 'warn' or 'fail' (anything but 'pass'), the "
                f"audited delivery came to a station that is not automated (is_automated = 0), and the delivery's "
                f"delivery_date is within {w0} to {w1} (limits included). Per district of that station report "
                f"audit_count, measured_audits (audits with a contaminant_pct) and mean_contaminant_pct (average "
                f"contaminant_pct, 2 decimals). Column order: district, audit_count, measured_audits, "
                f"mean_contaminant_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("s.is_automated = 0", _ANY),
                ("a.audit_result != 'pass'", _ANY),
                (window, _ANY),
                ("COUNT(a.contaminant_pct)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"g.billed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT h.hauler_id, h.hauler_ref, COALESCE(SUM(g.fee_eur), 0) AS invoiced_eur\n"
            f"FROM haulers h\n"
            f"LEFT JOIN gate_fees g ON g.hauler_id = h.hauler_id AND g.billing_mode = 'invoice' AND {window}\n"
            f"GROUP BY h.hauler_id, h.hauler_ref\n"
            f"ORDER BY invoiced_eur DESC, h.hauler_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Show all haulers, also those that were never billed. invoiced_eur adds up the fee_eur of the "
                f"hauler's gate_fees that use billing_mode 'invoice' and were billed (billed_date) from {w0} to "
                f"{w1}, bounds included; it is 0 when the hauler has no such fee. Return hauler_id, hauler_ref, "
                f"invoiced_eur with the highest invoiced_eur at the top, equal amounts ordered by hauler_id "
                f"ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("g.billing_mode = 'invoice'", _ANY),
                (window, _ANY),
                ("g.hauler_id = h.hauler_id AND g.billing_mode", "g.hauler_id = h.hauler_id\nWHERE g.billing_mode"),
                ("COALESCE(SUM(g.fee_eur), 0)", "SUM(g.fee_eur)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT cc.contract_id, cc.contract_code, cc.waste_stream\n"
            f"FROM collection_contracts cc\n"
            f"LEFT JOIN deliveries d ON d.contract_id = cc.contract_id AND d.intake_state = 'rejected' AND {window}\n"
            f"WHERE d.delivery_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Which collection contracts had no delivery with the intake_state 'rejected' and a delivery_date "
                f"from {w0} until {w1}, both dates included? Contracts that made no delivery at all qualify too. "
                f"Return contract_id, contract_code and waste_stream."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("d.intake_state = 'rejected'", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT h.fleet_type, COUNT(a.audit_id) AS audits_total,\n"
            f"       SUM(CASE WHEN a.audit_result = 'fail' THEN 1 ELSE 0 END) AS failed_audits,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN a.audit_result = 'fail' THEN 1 ELSE 0 END) / COUNT(a.audit_id), 2) "
            f"AS failed_pct\n"
            f"FROM load_audits a\n"
            f"JOIN deliveries d ON d.delivery_id = a.delivery_id\n"
            f"JOIN collection_contracts cc ON cc.contract_id = d.contract_id\n"
            f"JOIN haulers h ON h.hauler_id = cc.hauler_id\n"
            f"WHERE {window}\n"
            f"GROUP BY h.fleet_type;"
        )
        return RenderedTask(
            question=(
                f"Group the load audits of deliveries made from {w0} to {w1} (delivery_date, inclusive) by the "
                f"fleet_type of the hauler that holds the delivery's contract. For each fleet_type show "
                f"audits_total, failed_audits (audits whose audit_result is 'fail') and failed_pct, the share of "
                f"failed_audits in audits_total as a percentage rounded to 2 decimals. Fleet types without audits "
                f"in the range are not listed. Columns: fleet_type, audits_total, failed_audits, failed_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (
                    "a.audit_result = 'fail' THEN 1 ELSE 0 END) / COUNT",
                    "a.audit_result != 'pass' THEN 1 ELSE 0 END) / COUNT",
                ),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        delivery_window = f"delivery_date BETWEEN '{w0}' AND '{w1}'"
        breakdown_window = f"breakdown_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH dc AS (\n"
            f"    SELECT station_id, COUNT(delivery_id) AS n_loads FROM deliveries WHERE {delivery_window} "
            f"GROUP BY station_id\n"
            f"),\n"
            f"bc AS (\n"
            f"    SELECT station_id, COUNT(breakdown_id) AS n_breaks FROM station_breakdowns WHERE "
            f"{breakdown_window} GROUP BY station_id\n"
            f")\n"
            f"SELECT s.station_code, COALESCE(dc.n_loads, 0) AS loads_received, COALESCE(bc.n_breaks, 0) "
            f"AS breakdowns\n"
            f"FROM transfer_stations s\n"
            f"LEFT JOIN dc ON dc.station_id = s.station_id\n"
            f"LEFT JOIN bc ON bc.station_id = s.station_id\n"
            f"ORDER BY s.station_code ASC;"
        )
        fanned_out = (
            f"SELECT s.station_code, COUNT(d.delivery_id) AS loads_received, COUNT(b.breakdown_id) AS breakdowns\n"
            f"FROM transfer_stations s\n"
            f"LEFT JOIN deliveries d ON d.station_id = s.station_id AND d.{delivery_window}\n"
            f"LEFT JOIN station_breakdowns b ON b.station_id = s.station_id AND b.{breakdown_window}\n"
            f"GROUP BY s.station_id, s.station_code\n"
            f"ORDER BY s.station_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For each transfer station print station_code, loads_received (its deliveries with a "
                f"delivery_date from {w0} to {w1} inclusive, any intake_state) and breakdowns (its "
                f"station_breakdowns with a breakdown_date in that same span). Do not let one count multiply the "
                f"other; a station with nothing shows 0. Sort the rows by station_code ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (delivery_window, _ANY), (breakdown_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        top_k = pick_variant((2, 2, 3, 2), v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH ht AS (\n"
            f"    SELECT cc.waste_stream, h.hauler_id, SUM(d.declared_t) AS stream_tonnes\n"
            f"    FROM haulers h\n"
            f"    JOIN collection_contracts cc ON cc.hauler_id = h.hauler_id\n"
            f"    JOIN deliveries d ON d.contract_id = cc.contract_id\n"
            f"    WHERE d.intake_state = 'accepted' AND {window}\n"
            f"    GROUP BY cc.waste_stream, h.hauler_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT waste_stream, hauler_id, stream_tonnes,\n"
            f"           DENSE_RANK() OVER (PARTITION BY waste_stream ORDER BY stream_tonnes DESC) AS tonnage_rank\n"
            f"    FROM ht\n"
            f")\n"
            f"SELECT waste_stream, hauler_id, stream_tonnes, tonnage_rank\n"
            f"FROM rk\n"
            f"WHERE tonnage_rank <= {top_k}\n"
            f"ORDER BY waste_stream ASC, tonnage_rank ASC, hauler_id ASC;"
        )
        return RenderedTask(
            question=(
                f"For each waste_stream, add up declared_t per hauler over the deliveries that were accepted "
                f"(intake_state = 'accepted') between {w0} and {w1}, inclusive, under that hauler's contracts of "
                f"the stream; this is stream_tonnes. Rank haulers inside a stream by stream_tonnes, biggest first, "
                f"with DENSE_RANK() (equal tonnes share a rank, and the next rank is the following integer). "
                f"Return rows with tonnage_rank {top_k} or better: waste_stream, hauler_id, stream_tonnes, "
                f"tonnage_rank, ordered by waste_stream, tonnage_rank, hauler_id (all ascending)."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.intake_state = 'accepted'", _ANY),
                (window, _ANY),
                (f"tonnage_rank <= {top_k}", _ANY),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"delivery_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mt AS (\n"
            f"    SELECT substr(delivery_date, 1, 7) AS delivery_month, SUM(declared_t) AS month_tonnes\n"
            f"    FROM deliveries\n"
            f"    WHERE intake_state = 'accepted' AND {window}\n"
            f"    GROUP BY substr(delivery_date, 1, 7)\n"
            f")\n"
            f"SELECT delivery_month, month_tonnes,\n"
            f"       month_tonnes - LAG(month_tonnes) OVER (ORDER BY delivery_month) AS tonnes_change,\n"
            f"       SUM(month_tonnes) OVER (ORDER BY delivery_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT "
            f"ROW) AS tonnes_to_date\n"
            f"FROM mt\n"
            f"ORDER BY delivery_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Consider deliveries with intake_state 'accepted' and a delivery_date from {w0} to {w1} "
                f"(inclusive). Sum declared_t for each month of delivery_date in YYYY-MM form, giving "
                f"month_tonnes; a month without such deliveries is not shown. Also compute tonnes_change (this "
                f"month_tonnes minus the previous shown month's, NULL on the first row) and tonnes_to_date (the "
                f"cumulative month_tonnes from the first shown month to this one). Columns: delivery_month, "
                f"month_tonnes, tonnes_change, tonnes_to_date; the oldest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("intake_state = 'accepted'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"g.billed_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH dt AS (\n"
            f"    SELECT s.district, SUM(g.fee_eur) AS district_fees\n"
            f"    FROM gate_fees g\n"
            f"    JOIN deliveries d ON d.delivery_id = g.delivery_id\n"
            f"    JOIN transfer_stations s ON s.station_id = d.station_id\n"
            f"    WHERE g.billing_mode = 'prepaid' AND {window}\n"
            f"    GROUP BY s.district\n"
            f")\n"
            f"SELECT district, district_fees, ROUND(100.0 * district_fees / SUM(district_fees) OVER (), 2) AS "
            f"fee_share_pct\n"
            f"FROM dt\n"
            f"ORDER BY district_fees DESC, district ASC;"
        )
        return RenderedTask(
            question=(
                f"Charge every gate fee to the district of the station that received the delivery it belongs to. "
                f"Using fees with billing_mode 'prepaid' and a billed_date from {w0} to {w1} (inclusive), return "
                f"district, district_fees (the sum of fee_eur) and fee_share_pct (district_fees as a percentage of "
                f"the sum over all those fees, rounded to 2 decimals). Sort by district_fees, largest first, then "
                f"by district A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("g.billing_mode = 'prepaid'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"cc.signed_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT h.hauler_id, h.hauler_ref, COUNT(cc.contract_id) AS active_contracts\n"
            f"FROM haulers h\n"
            f"LEFT JOIN collection_contracts cc ON cc.hauler_id = h.hauler_id\n"
            f"WHERE cc.contract_state = 'active' AND {window}\n"
            f"GROUP BY h.hauler_id, h.hauler_ref\n"
            f"ORDER BY h.hauler_id ASC;"
        )
        gold = (
            f"SELECT h.hauler_id, h.hauler_ref, COUNT(cc.contract_id) AS active_contracts\n"
            f"FROM haulers h\n"
            f"LEFT JOIN collection_contracts cc ON cc.hauler_id = h.hauler_id AND cc.contract_state = 'active' "
            f"AND {window}\n"
            f"GROUP BY h.hauler_id, h.hauler_ref\n"
            f"ORDER BY h.hauler_id ASC;"
        )
        return RenderedTask(
            question=(
                f"This query is supposed to return every hauler with active_contracts, the number of its "
                f"collection_contracts in state 'active' that were signed (signed_date) from {w0} to {w1} "
                f"inclusive. Haulers without such a contract do not show up, but they must, with 0. Repair the "
                f"query. Return hauler_id, hauler_ref, active_contracts, lowest hauler_id first."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("cc.contract_state = 'active'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"cc.signed_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT cc.waste_stream, SUM(cc.rate_per_t) AS rate_sum, COUNT(d.delivery_id) AS loads_made\n"
            f"FROM collection_contracts cc\n"
            f"JOIN deliveries d ON d.contract_id = cc.contract_id\n"
            f"WHERE cc.contract_state != 'terminated' AND {window}\n"
            f"GROUP BY cc.waste_stream\n"
            f"ORDER BY cc.waste_stream ASC;"
        )
        gold = (
            f"WITH dn AS (\n"
            f"    SELECT contract_id, COUNT(*) AS n_loads FROM deliveries GROUP BY contract_id\n"
            f")\n"
            f"SELECT cc.waste_stream, SUM(cc.rate_per_t) AS rate_sum, COALESCE(SUM(dn.n_loads), 0) AS loads_made\n"
            f"FROM collection_contracts cc\n"
            f"LEFT JOIN dn ON dn.contract_id = cc.contract_id\n"
            f"WHERE cc.contract_state != 'terminated' AND {window}\n"
            f"GROUP BY cc.waste_stream\n"
            f"ORDER BY cc.waste_stream ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below, which inflates rate_sum. Look at contracts signed from {w0} to {w1} "
                f"(signed_date, inclusive) whose contract_state is not 'terminated'. Per waste_stream, rate_sum "
                f"must add the rate_per_t of each contract once, however many deliveries it has, and contracts "
                f"with no delivery still count. loads_made is the number of deliveries of these contracts, of any "
                f"intake_state. Streams without such contracts are not shown. Columns: waste_stream, rate_sum, "
                f"loads_made; ordered by waste_stream ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, ("cc.contract_state != 'terminated'", _ANY), (window, _ANY), ("LEFT JOIN dn", "JOIN dn")
            ),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"d.delivery_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT s.district, COUNT(*) AS weighed_loads, ROUND(AVG(d.weighed_t), 2) AS mean_weighed_t\n"
            f"FROM transfer_stations s\n"
            f"JOIN deliveries d ON d.station_id = s.station_id\n"
            f"WHERE {window}\n"
            f"GROUP BY s.district\n"
            f"ORDER BY s.district ASC;"
        )
        gold = (
            f"SELECT s.district, COUNT(d.weighed_t) AS weighed_loads, ROUND(AVG(d.weighed_t), 2) AS mean_weighed_t\n"
            f"FROM transfer_stations s\n"
            f"JOIN deliveries d ON d.station_id = s.station_id\n"
            f"WHERE {window}\n"
            f"GROUP BY s.district\n"
            f"ORDER BY s.district ASC;"
        )
        return RenderedTask(
            question=(
                f"Over deliveries of every intake_state with a delivery_date from {w0} to {w1} (both included), "
                f"the query below should give per station district the number of deliveries that were weighed "
                f"(weighed_loads, those with a weighed_t) and the mean weighed_t to 2 decimals (empty when none "
                f"was weighed). Right now weighed_loads counts every delivery. A district with at least one "
                f"delivery in the range has to stay listed. Correct the query; columns district, weighed_loads, "
                f"mean_weighed_t, ordered by district."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND d.weighed_t IS NOT NULL")),
        )

    return [
        TaskSpec(
            "m1_stream_loads",
            "moderate",
            "join_having",
            True,
            "Drop rejected deliveries before grouping by waste_stream; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_fleet_lag_days",
            "moderate",
            "date_arithmetic",
            False,
            "Join delivery -> contract -> hauler and take AVG and MAX of a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_district_contamination",
            "moderate",
            "filter_agg",
            False,
            "COUNT(a.contaminant_pct) skips unmeasured audits; filter on the station's is_automated.",
            m3,
        ),
        TaskSpec(
            "h1_hauler_invoiced_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the fee filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_contracts_no_rejection",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join contracts against rejected deliveries with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_fleet_failed_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * failed_audits / audits_total per fleet_type.",
            h3,
        ),
        TaskSpec(
            "h4_station_loads_breakdowns",
            "hard",
            "preagg_fanout",
            True,
            "Count deliveries and breakdowns per station separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_stream_hauler_rank",
            "extra_hard",
            "window_cte",
            True,
            "Sum tonnes per hauler and stream first, then DENSE_RANK within the stream.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_tonnes_lag",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then subtract LAG and take a running SUM.",
            x2,
        ),
        TaskSpec(
            "x3_district_prepaid_share",
            "extra_hard",
            "share_of_total",
            True,
            "Credit fees through delivery to the station district; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_hauler_active_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the contract filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_stream_rate_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count deliveries per contract, then LEFT JOIN it to collection_contracts.",
            b2,
        ),
        TaskSpec(
            "b3_district_weighed_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(d.weighed_t) instead of COUNT(*).",
            b3,
        ),
    ]


# =============================================================================
# ESPORTS LEAGUE
# =============================================================================

_ESPORTS_DDL = """CREATE TABLE arenas (
    arena_id INTEGER PRIMARY KEY,
    arena_code TEXT NOT NULL,
    city TEXT NOT NULL,
    seats INTEGER NOT NULL,
    is_indoor INTEGER NOT NULL
);

CREATE TABLE clubs (
    club_id INTEGER PRIMARY KEY,
    club_tag TEXT NOT NULL,
    home_region TEXT NOT NULL,
    tier TEXT NOT NULL,
    founded_year INTEGER NOT NULL
);

CREATE TABLE roster_players (
    player_id INTEGER PRIMARY KEY,
    club_id INTEGER NOT NULL REFERENCES clubs(club_id),
    handle TEXT NOT NULL,
    play_role TEXT NOT NULL,
    joined_date TEXT NOT NULL,
    contract_state TEXT NOT NULL
);

CREATE TABLE tournaments (
    tournament_id INTEGER PRIMARY KEY,
    arena_id INTEGER NOT NULL REFERENCES arenas(arena_id),
    event_code TEXT NOT NULL,
    game_title TEXT NOT NULL,
    prize_k REAL NOT NULL,
    start_date TEXT NOT NULL,
    format TEXT NOT NULL
);

CREATE TABLE fixtures (
    fixture_id INTEGER PRIMARY KEY,
    tournament_id INTEGER NOT NULL REFERENCES tournaments(tournament_id),
    club_id INTEGER NOT NULL REFERENCES clubs(club_id),
    fixture_date TEXT NOT NULL,
    maps_played INTEGER NOT NULL,
    maps_won INTEGER,
    fixture_status TEXT NOT NULL
);

CREATE TABLE match_stats (
    stat_id INTEGER PRIMARY KEY,
    fixture_id INTEGER NOT NULL REFERENCES fixtures(fixture_id),
    player_id INTEGER NOT NULL REFERENCES roster_players(player_id),
    kills INTEGER NOT NULL,
    deaths INTEGER NOT NULL,
    rating REAL,
    was_mvp INTEGER NOT NULL
);

CREATE TABLE venue_issues (
    issue_id INTEGER PRIMARY KEY,
    arena_id INTEGER NOT NULL REFERENCES arenas(arena_id),
    issue_date TEXT NOT NULL,
    level TEXT NOT NULL,
    hours_lost REAL NOT NULL,
    fixed_date TEXT
);"""

_ESPORTS_LAST_DAY = "2025-11-30"
_ESPORTS_TITLES = ("moba", "shooter", "racing")


def _esports_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 4404)
    # Arena 6 is a new hall that has not hosted anything yet.
    arena_rows = [
        (1, f"ARN-{seed % 8}1", "Lund", 6000, 1),
        (2, f"ARN-{seed % 8}2", "Lund", 1500, 1),
        (3, f"ARN-{seed % 8}3", "Katowice", 12000, 1),
        (4, f"ARN-{seed % 8}4", "Katowice", 3000, 0),
        (5, f"ARN-{seed % 8}5", "Porto", 8000, 0),
        (6, f"ARN-{seed % 8}6", "Porto", 2000, 1),
    ]
    # Club 16 has no registered player and club 15 never enters a tournament.
    club_rows = [
        (
            cid,
            f"CLB{seed % 29:02d}{cid:02d}",
            rng.choice(("nordic", "iberia", "central", "central")),
            rng.choice(("amateur", "pro", "pro", "elite")),
            rng.randint(2006, 2024),
        )
        for cid in range(1, 17)
    ]

    player_rows = []
    for cid in range(1, 16):
        for _ in range(rng.randint(3, 6)):
            roll = rng.random()
            state = "active" if roll < 0.75 else ("benched" if roll < 0.9 else "released")
            player_rows.append(
                (
                    len(player_rows) + 1,
                    cid,
                    f"gamer{seed % 31}x{len(player_rows) + 1}",
                    rng.choice(("entry", "support", "support", "carry")),
                    rand_date(rng, "2022-01-01", "2025-03-31"),
                    state,
                )
            )
    club_players: dict[int, list[int]] = {}
    for row in player_rows:
        club_players.setdefault(row[1], []).append(row[0])

    arena_weights = {1: 24, 2: 12, 3: 26, 4: 14, 5: 20}
    arenas = tuple(arena_weights)
    weights = tuple(arena_weights.values())
    tournament_rows = []
    for tid in range(1, 17):
        roll = rng.random()
        title = rng.choice(_ESPORTS_TITLES)
        tournament_rows.append(
            (
                tid,
                rng.choices(arenas, weights=weights)[0],
                f"EV{seed % 5}-{tid:03d}",
                title,
                rng.choice((25.0, 60.0, 120.0, 250.0, 500.0)),
                rand_date(rng, "2023-06-01", "2025-09-30"),
                "bracket" if roll < 0.4 else ("league" if roll < 0.75 else "swiss"),
            )
        )
    # Tournaments 1 and 2 are the only fighting-game events; tournaments 15 and 16 were called off before any fixture.
    forced = (
        (1, "fighting", "2024-09-16"),
        (2, "fighting", "2025-06-02"),
        (15, "moba", "2024-10-07"),
        (16, "shooter", "2025-04-22"),
    )
    for tid, title, start in forced:
        row = tournament_rows[tid - 1]
        tournament_rows[tid - 1] = (*row[:3], title, row[4], start, row[6])

    fixture_rows = []
    stat_rows = []
    for tournament in tournament_rows:
        if tournament[0] >= 15:
            continue
        for club_id in rng.sample(range(1, 15), rng.randint(8, 12)):
            fid = len(fixture_rows) + 1
            fixture_date = add_days(tournament[5], rng.randint(0, 25))
            if fixture_date > _ESPORTS_LAST_DAY:
                continue
            roll = rng.random()
            # Racing events lose many fixtures to forfeits.
            forfeit_odds = 0.35 if tournament[3] == "racing" else 0.12
            status = "forfeit" if roll < forfeit_odds else ("postponed" if roll < forfeit_odds + 0.1 else "played")
            maps_played = rng.choice((2, 3, 4, 5))
            won = rng.randint(0, maps_played) if status == "played" else None
            fixture_rows.append((fid, tournament[0], club_id, fixture_date, maps_played, won, status))
            if status != "played" or club_id not in club_players:
                continue
            for player_id in rng.sample(club_players[club_id], min(len(club_players[club_id]), rng.randint(3, 5))):
                rating = None if tournament[3] == "racing" or rng.random() < 0.25 else round(rng.uniform(0.6, 2.1), 2)
                stat_rows.append(
                    (
                        len(stat_rows) + 1,
                        fid,
                        player_id,
                        rng.randint(0, 34),
                        rng.randint(0, 28),
                        rating,
                        1 if rng.random() < 0.15 else 0,
                    )
                )

    issue_rows = []
    for arena_id in range(1, 6):
        for _ in range(rng.randint(3, 6)):
            when = rand_date(rng, "2024-01-08", _ESPORTS_LAST_DAY)
            roll = rng.random()
            level = "minor" if roll < 0.5 else ("serious" if roll < 0.8 else "critical")
            fixed = add_days(when, rng.randint(1, 8))
            if fixed > _ESPORTS_LAST_DAY or rng.random() < 0.1:
                fixed = None
            issue_rows.append((len(issue_rows) + 1, arena_id, when, level, round(rng.uniform(0.5, 36.0), 1), fixed))

    return join_inserts(
        [
            make_inserts("arenas", ["arena_id", "arena_code", "city", "seats", "is_indoor"], arena_rows),
            make_inserts("clubs", ["club_id", "club_tag", "home_region", "tier", "founded_year"], club_rows),
            make_inserts(
                "roster_players",
                ["player_id", "club_id", "handle", "play_role", "joined_date", "contract_state"],
                player_rows,
            ),
            make_inserts(
                "tournaments",
                ["tournament_id", "arena_id", "event_code", "game_title", "prize_k", "start_date", "format"],
                tournament_rows,
            ),
            make_inserts(
                "fixtures",
                [
                    "fixture_id",
                    "tournament_id",
                    "club_id",
                    "fixture_date",
                    "maps_played",
                    "maps_won",
                    "fixture_status",
                ],
                fixture_rows,
            ),
            make_inserts(
                "match_stats",
                ["stat_id", "fixture_id", "player_id", "kills", "deaths", "rating", "was_mvp"],
                stat_rows,
            ),
            make_inserts(
                "venue_issues", ["issue_id", "arena_id", "issue_date", "level", "hours_lost", "fixed_date"], issue_rows
            ),
        ]
    )


def _esports_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        min_fixtures = pick_variant((14, 15, 14, 9), v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT t.game_title, COUNT(f.fixture_id) AS fixture_count, SUM(f.maps_played) AS maps_total\n"
            f"FROM tournaments t\n"
            f"JOIN fixtures f ON f.tournament_id = t.tournament_id\n"
            f"WHERE f.fixture_status != 'forfeit' AND {window}\n"
            f"GROUP BY t.game_title\n"
            f"HAVING COUNT(f.fixture_id) >= {min_fixtures}\n"
            f"ORDER BY maps_total DESC, t.game_title ASC;"
        )
        threshold_on_all = (
            f"SELECT t.game_title, SUM(CASE WHEN f.fixture_status != 'forfeit' THEN 1 ELSE 0 END) AS fixture_count,\n"
            f"       SUM(CASE WHEN f.fixture_status != 'forfeit' THEN f.maps_played ELSE 0 END) AS maps_total\n"
            f"FROM tournaments t\n"
            f"JOIN fixtures f ON f.tournament_id = t.tournament_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.game_title\n"
            f"HAVING COUNT(*) >= {min_fixtures}\n"
            f"ORDER BY maps_total DESC, t.game_title ASC;"
        )
        return RenderedTask(
            question=(
                f"Forfeited fixtures (fixture_status = 'forfeit') are ignored. For the other fixtures dated "
                f"{w0} through {w1}, endpoints included, report the game titles of their tournaments that have at "
                f"least {min_fixtures} such fixtures: game_title, fixture_count and maps_total (the sum of "
                f"maps_played). The title with the most maps_total goes first, and titles with the same total are "
                f"listed A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("f.fixture_status != 'forfeit'", _ANY),
                (window, _ANY),
                (f"COUNT(f.fixture_id) >= {min_fixtures}", _ANY),
                ("ORDER BY maps_total DESC", "ORDER BY fixture_count DESC"),
            )
            + (threshold_on_all,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        offset = "julianday(f.fixture_date) - julianday(t.start_date)"
        gold = (
            f"SELECT c.tier, COUNT(f.fixture_id) AS fixture_count,\n"
            f"       ROUND(AVG({offset}), 1) AS mean_event_day,\n"
            f"       MAX({offset}) AS last_event_day\n"
            f"FROM fixtures f\n"
            f"JOIN tournaments t ON t.tournament_id = f.tournament_id\n"
            f"JOIN clubs c ON c.club_id = f.club_id\n"
            f"WHERE f.fixture_status = 'played' AND t.format != 'league' AND {window}\n"
            f"GROUP BY c.tier;"
        )
        return RenderedTask(
            question=(
                f"The event day of a fixture counts the days from the start_date of its tournament to the "
                f"fixture_date (julianday of each, subtracted). Use fixtures that were 'played' with a fixture_date "
                f"in {w0} to {w1} (inclusive) and whose tournament has a format other than 'league'. For each tier "
                f"of the club that played, show tier, fixture_count, mean_event_day (average event day, 1 decimal) "
                f"and last_event_day (the largest event day)."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold, ("f.fixture_status = 'played'", _ANY), ("t.format != 'league'", _ANY), (window, _ANY)
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT p.play_role, COUNT(s.stat_id) AS stat_lines, COUNT(s.rating) AS rated_lines,\n"
            f"       ROUND(AVG(s.rating), 2) AS mean_rating\n"
            f"FROM match_stats s\n"
            f"JOIN fixtures f ON f.fixture_id = s.fixture_id\n"
            f"JOIN tournaments t ON t.tournament_id = f.tournament_id\n"
            f"JOIN arenas a ON a.arena_id = t.arena_id\n"
            f"JOIN roster_players p ON p.player_id = s.player_id\n"
            f"WHERE a.is_indoor = 1 AND p.contract_state != 'released' AND {window}\n"
            f"GROUP BY p.play_role;"
        )
        return RenderedTask(
            question=(
                f"Look at match_stats lines of fixtures dated from {w0} to {w1} (both days count) whose "
                f"tournament was held in an indoor arena (is_indoor = 1), and ignore lines of players whose "
                f"contract_state is 'released'. Per play_role of the player report stat_lines, rated_lines (lines "
                f"holding a rating) and mean_rating (the mean rating to 2 decimals), as columns play_role, "
                f"stat_lines, rated_lines, mean_rating."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("a.is_indoor = 1", _ANY),
                ("p.contract_state != 'released'", _ANY),
                (window, _ANY),
                ("COUNT(s.rating)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT c.club_id, c.club_tag, COALESCE(SUM(f.maps_played), 0) AS maps_contested\n"
            f"FROM clubs c\n"
            f"LEFT JOIN fixtures f ON f.club_id = c.club_id AND f.fixture_status = 'played' AND {window}\n"
            f"GROUP BY c.club_id, c.club_tag\n"
            f"ORDER BY maps_contested DESC, c.club_id ASC;"
        )
        return RenderedTask(
            question=(
                f"List every club, including clubs that played nothing: club_id, club_tag and maps_contested, "
                f"the sum of maps_played over the club's fixtures that were 'played' and dated between {w0} and {w1} "
                f"(inclusive), with 0 for a club without such a fixture. Put the largest maps_contested first; for "
                f"equal values the lower club_id comes first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("f.fixture_status = 'played'", _ANY),
                (window, _ANY),
                ("f.club_id = c.club_id AND f.fixture_status", "f.club_id = c.club_id\nWHERE f.fixture_status"),
                ("COALESCE(SUM(f.maps_played), 0)", "SUM(f.maps_played)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V4_SHORT_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT c.club_id, c.club_tag, c.home_region\n"
            f"FROM clubs c\n"
            f"LEFT JOIN fixtures f ON f.club_id = c.club_id AND f.fixture_status = 'forfeit' AND {window}\n"
            f"WHERE f.fixture_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Which clubs never forfeited between {s0} and {s1} (both dates included)? That means no fixture "
                f"with fixture_status 'forfeit' and a fixture_date in that range. Clubs with no fixtures at all "
                f"are included. Output club_id, club_tag and home_region."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("f.fixture_status = 'forfeit'", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        won = "f.maps_won * 2 > f.maps_played"
        gold = (
            f"SELECT t.format, COUNT(f.fixture_id) AS fixtures_total,\n"
            f"       SUM(CASE WHEN {won} THEN 1 ELSE 0 END) AS fixtures_won,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN {won} THEN 1 ELSE 0 END) / COUNT(f.fixture_id), 2) AS won_pct\n"
            f"FROM fixtures f\n"
            f"JOIN tournaments t ON t.tournament_id = f.tournament_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.format;"
        )
        return RenderedTask(
            question=(
                f"Per tournament format, take all fixtures with a fixture_date from {w0} to {w1} inclusive, "
                f"whatever their status. A fixture is won when the club won more than half of the maps it played "
                f"(maps_won * 2 > maps_played); fixtures with no maps_won are not won. Return format, "
                f"fixtures_total, fixtures_won and won_pct (fixtures_won as a percentage of fixtures_total with 2 "
                f"decimals). Formats with no fixture in the range are omitted."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (won, "f.maps_won * 2 >= f.maps_played"),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        tournament_window = f"start_date BETWEEN '{w0}' AND '{w1}'"
        issue_window = f"issue_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH tc AS (\n"
            f"    SELECT arena_id, COUNT(tournament_id) AS n_events FROM tournaments WHERE {tournament_window} "
            f"GROUP BY arena_id\n"
            f"),\n"
            f"ic AS (\n"
            f"    SELECT arena_id, COUNT(issue_id) AS n_issues FROM venue_issues WHERE {issue_window} "
            f"GROUP BY arena_id\n"
            f")\n"
            f"SELECT a.arena_code, COALESCE(tc.n_events, 0) AS events_hosted, COALESCE(ic.n_issues, 0) AS issues_logged\n"
            f"FROM arenas a\n"
            f"LEFT JOIN tc ON tc.arena_id = a.arena_id\n"
            f"LEFT JOIN ic ON ic.arena_id = a.arena_id\n"
            f"ORDER BY a.arena_code ASC;"
        )
        fanned_out = (
            f"SELECT a.arena_code, COUNT(t.tournament_id) AS events_hosted, COUNT(i.issue_id) AS issues_logged\n"
            f"FROM arenas a\n"
            f"LEFT JOIN tournaments t ON t.arena_id = a.arena_id AND t.{tournament_window}\n"
            f"LEFT JOIN venue_issues i ON i.arena_id = a.arena_id AND i.{issue_window}\n"
            f"GROUP BY a.arena_id, a.arena_code\n"
            f"ORDER BY a.arena_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For every arena return arena_code, events_hosted (tournaments held there with a start_date from "
                f"{w0} to {w1}, limits included) and issues_logged (venue_issues of the arena with an issue_date in "
                f"that period). Count every tournament and every issue exactly once, show 0 where there is "
                f"nothing, and sort the result by arena_code, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (tournament_window, _ANY), (issue_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        top_k = pick_variant((2, 3, 2, 2), v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH pk AS (\n"
            f"    SELECT c.tier, p.player_id, SUM(s.kills) AS total_kills\n"
            f"    FROM clubs c\n"
            f"    JOIN roster_players p ON p.club_id = c.club_id\n"
            f"    JOIN match_stats s ON s.player_id = p.player_id\n"
            f"    JOIN fixtures f ON f.fixture_id = s.fixture_id\n"
            f"    WHERE p.contract_state = 'active' AND {window}\n"
            f"    GROUP BY c.tier, p.player_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT tier, player_id, total_kills,\n"
            f"           DENSE_RANK() OVER (PARTITION BY tier ORDER BY total_kills DESC) AS kill_rank\n"
            f"    FROM pk\n"
            f")\n"
            f"SELECT tier, player_id, total_kills, kill_rank\n"
            f"FROM rk\n"
            f"WHERE kill_rank <= {top_k}\n"
            f"ORDER BY tier ASC, kill_rank ASC, player_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Only players whose contract_state is 'active' are considered. Sum their kills over the "
                f"match_stats lines of fixtures dated {w0} to {w1} (inclusive); call the sum total_kills. "
                f"Within each club tier "
                f"(the tier of the player's club) order players by total_kills from high to low and assign "
                f"kill_rank with DENSE_RANK(): players on the same total share a rank, and the next lower total "
                f"gets the next consecutive rank. Return players ranked {top_k} or higher as tier, player_id, "
                f"total_kills, kill_rank, sorted by tier, kill_rank and player_id, all ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("p.contract_state = 'active'", _ANY),
                (window, _ANY),
                (f"kill_rank <= {top_k}", _ANY),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mk AS (\n"
            f"    SELECT substr(f.fixture_date, 1, 7) AS play_month, SUM(s.kills) AS month_kills\n"
            f"    FROM match_stats s\n"
            f"    JOIN fixtures f ON f.fixture_id = s.fixture_id\n"
            f"    WHERE s.was_mvp = 0 AND {window}\n"
            f"    GROUP BY substr(f.fixture_date, 1, 7)\n"
            f")\n"
            f"SELECT play_month, month_kills,\n"
            f"       month_kills - LAG(month_kills) OVER (ORDER BY play_month) AS kills_change,\n"
            f"       SUM(month_kills) OVER (ORDER BY play_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
            f"AS kills_to_date\n"
            f"FROM mk\n"
            f"ORDER BY play_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Use the match_stats lines of players who were not the MVP (was_mvp = 0) in fixtures dated "
                f"{w0} to {w1}, limits included. Total their kills for each month of the fixture_date (YYYY-MM) as "
                f"month_kills; a month with no such line is not listed. Then add kills_change, which is month_kills "
                f"minus the month_kills of the listed month right before (NULL for the first), and kills_to_date, "
                f"the cumulative sum of month_kills through the current month. Columns: play_month, month_kills, "
                f"kills_change, kills_to_date, oldest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("s.was_mvp = 0", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH ck AS (\n"
            f"    SELECT a.city, SUM(s.kills) AS city_kills\n"
            f"    FROM match_stats s\n"
            f"    JOIN fixtures f ON f.fixture_id = s.fixture_id\n"
            f"    JOIN tournaments t ON t.tournament_id = f.tournament_id\n"
            f"    JOIN arenas a ON a.arena_id = t.arena_id\n"
            f"    WHERE t.format = 'bracket' AND {window}\n"
            f"    GROUP BY a.city\n"
            f")\n"
            f"SELECT city, city_kills, ROUND(100.0 * city_kills / SUM(city_kills) OVER (), 2) AS kill_share_pct\n"
            f"FROM ck\n"
            f"ORDER BY city_kills DESC, city ASC;"
        )
        return RenderedTask(
            question=(
                f"Credit the kills of each match_stats line to the city of the arena that hosted the fixture's "
                f"tournament. Use only tournaments with the format 'bracket' and fixtures dated {w0} to {w1} "
                f"inclusive. Give city, city_kills (the summed kills) and kill_share_pct, the percentage of all "
                f"those kills that belongs to the city, rounded to 2 decimals. The city with the most kills comes "
                f"first; cities with equal kills are ordered A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("t.format = 'bracket'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"t.start_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT a.arena_id, a.arena_code, COUNT(t.tournament_id) AS bracket_events\n"
            f"FROM arenas a\n"
            f"LEFT JOIN tournaments t ON t.arena_id = a.arena_id\n"
            f"WHERE t.format = 'bracket' AND {window}\n"
            f"GROUP BY a.arena_id, a.arena_code\n"
            f"ORDER BY a.arena_id ASC;"
        )
        gold = (
            f"SELECT a.arena_id, a.arena_code, COUNT(t.tournament_id) AS bracket_events\n"
            f"FROM arenas a\n"
            f"LEFT JOIN tournaments t ON t.arena_id = a.arena_id AND t.format = 'bracket' AND {window}\n"
            f"GROUP BY a.arena_id, a.arena_code\n"
            f"ORDER BY a.arena_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below should return all arenas with bracket_events, the count of tournaments held "
                f"there with format 'bracket' and a start_date from {w0} to {w1} (both included). Arenas with no "
                f"such tournament are lost from the output, though they have to be there with 0. Fix the query. "
                f"Return arena_id, arena_code, bracket_events in arena_id order, smallest first."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("t.format = 'bracket'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"t.start_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT t.game_title, SUM(t.prize_k) AS prize_pool_k, COUNT(f.fixture_id) AS fixtures_listed\n"
            f"FROM tournaments t\n"
            f"JOIN fixtures f ON f.tournament_id = t.tournament_id\n"
            f"WHERE t.format != 'swiss' AND {window}\n"
            f"GROUP BY t.game_title\n"
            f"ORDER BY t.game_title ASC;"
        )
        gold = (
            f"WITH fc AS (\n"
            f"    SELECT tournament_id, COUNT(*) AS n_fixtures FROM fixtures GROUP BY tournament_id\n"
            f")\n"
            f"SELECT t.game_title, SUM(t.prize_k) AS prize_pool_k, COALESCE(SUM(fc.n_fixtures), 0) AS fixtures_listed\n"
            f"FROM tournaments t\n"
            f"LEFT JOIN fc ON fc.tournament_id = t.tournament_id\n"
            f"WHERE t.format != 'swiss' AND {window}\n"
            f"GROUP BY t.game_title\n"
            f"ORDER BY t.game_title ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below counts prizes too often. For tournaments that started (start_date) from {w0} to "
                f"{w1} inclusive and whose format is not 'swiss', prize_pool_k must add the prize_k of every "
                f"tournament once, regardless of its number of fixtures, including tournaments that have none. "
                f"fixtures_listed is the number of fixtures of those tournaments, whatever their status. Only game "
                f"titles with such tournaments appear. Repair the query: game_title, prize_pool_k, fixtures_listed "
                f"in alphabetical order of game_title."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("t.format != 'swiss'", _ANY), (window, _ANY), ("LEFT JOIN fc", "JOIN fc")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V4_WINDOWS, v)
        window = f"f.fixture_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT t.game_title, COUNT(*) AS rated_lines, ROUND(AVG(s.rating), 2) AS mean_rating\n"
            f"FROM tournaments t\n"
            f"JOIN fixtures f ON f.tournament_id = t.tournament_id\n"
            f"JOIN match_stats s ON s.fixture_id = f.fixture_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.game_title\n"
            f"ORDER BY t.game_title ASC;"
        )
        gold = (
            f"SELECT t.game_title, COUNT(s.rating) AS rated_lines, ROUND(AVG(s.rating), 2) AS mean_rating\n"
            f"FROM tournaments t\n"
            f"JOIN fixtures f ON f.tournament_id = t.tournament_id\n"
            f"JOIN match_stats s ON s.fixture_id = f.fixture_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.game_title\n"
            f"ORDER BY t.game_title ASC;"
        )
        return RenderedTask(
            question=(
                f"Taking all match_stats lines of fixtures dated {w0} to {w1} inclusive, the query below should "
                f"give per game_title the number of lines that carry a rating (rated_lines) and the average "
                f"rating to 2 decimals (mean_rating, empty if no line has one). It currently counts every line "
                f"as rated. A game title with at least one line in the range must remain in the output. Correct "
                f"it. Columns: game_title, rated_lines, mean_rating; order by game_title."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND s.rating IS NOT NULL")),
        )

    return [
        TaskSpec(
            "m1_title_fixture_load",
            "moderate",
            "join_having",
            True,
            "Drop forfeited fixtures before grouping by game_title; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_tier_event_day",
            "moderate",
            "date_arithmetic",
            False,
            "Join fixture -> tournament -> club and take AVG and MAX of a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_role_ratings",
            "moderate",
            "filter_agg",
            False,
            "COUNT(s.rating) skips unrated lines; filter on the arena's is_indoor.",
            m3,
        ),
        TaskSpec(
            "h1_club_maps_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the fixture filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_clubs_no_forfeit",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join clubs against forfeited fixtures with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_format_won_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * fixtures_won / fixtures_total per tournament format.",
            h3,
        ),
        TaskSpec(
            "h4_arena_events_issues",
            "hard",
            "preagg_fanout",
            True,
            "Count tournaments and issues per arena separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_tier_kill_rank",
            "extra_hard",
            "window_cte",
            True,
            "Sum kills per player first, then DENSE_RANK within the club tier.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_kills_lag",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then subtract LAG and take a running SUM.",
            x2,
        ),
        TaskSpec(
            "x3_city_kill_share",
            "extra_hard",
            "share_of_total",
            True,
            "Credit kills through fixture and tournament to the arena city; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_arena_bracket_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the tournament filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_title_prize_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count fixtures per tournament, then LEFT JOIN it to tournaments.",
            b2,
        ),
        TaskSpec(
            "b3_title_rating_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(s.rating) instead of COUNT(*).",
            b3,
        ),
    ]


FRESH_DOMAINS_V4: tuple[DomainSchema, ...] = (
    DomainSchema(
        domain="film_production",
        split="fresh",
        description="Film productions, sound stages, crew members, shoot days, scene takes, stage faults and dailies views.",
        tables=(
            "sound_stages",
            "crew_members",
            "productions",
            "shoot_days",
            "scene_takes",
            "stage_faults",
            "dailies_views",
        ),
        ddl=_FILM_DDL,
        generate_inserts=_film_inserts,
        tasks=tuple(_film_tasks()),
    ),
    DomainSchema(
        domain="court_docket",
        split="fresh",
        description="Courtrooms, attorneys, legal cases, hearings, motions, room outages and docket fees.",
        tables=(
            "courtrooms",
            "attorneys",
            "legal_cases",
            "hearings",
            "motions",
            "room_outages",
            "docket_fees",
        ),
        ddl=_COURT_DDL,
        generate_inserts=_court_inserts,
        tasks=tuple(_court_tasks()),
    ),
    DomainSchema(
        domain="waste_recycling",
        split="fresh",
        description="Transfer stations, haulers, collection contracts, deliveries, load audits, station breakdowns and gate fees.",
        tables=(
            "transfer_stations",
            "haulers",
            "collection_contracts",
            "deliveries",
            "load_audits",
            "station_breakdowns",
            "gate_fees",
        ),
        ddl=_WASTE_DDL,
        generate_inserts=_waste_inserts,
        tasks=tuple(_waste_tasks()),
    ),
    DomainSchema(
        domain="esports_league",
        split="fresh",
        description="Esports arenas, clubs, roster players, tournaments, fixtures, match stats and venue issues.",
        tables=(
            "arenas",
            "clubs",
            "roster_players",
            "tournaments",
            "fixtures",
            "match_stats",
            "venue_issues",
        ),
        ddl=_ESPORTS_DDL,
        generate_inserts=_esports_inserts,
        tasks=tuple(_esports_tasks()),
    ),
)
