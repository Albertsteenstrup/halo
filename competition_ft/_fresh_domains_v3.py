"""Third fresh DualDB-SQL set: domains observatory_time and ski_resort, kept out of every other split.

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

# Date strings that no training, held-out, first or second fresh question uses.
V3_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-02-26", "2025-01-17"),
    ("2024-06-03", "2025-04-25"),
    ("2024-09-09", "2025-07-14"),
    ("2025-01-20", "2025-11-14"),
)

V3_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-04-08", "2024-09-13"),
    ("2024-10-14", "2025-03-07"),
    ("2025-04-07", "2025-09-05"),
    ("2025-06-09", "2025-11-24"),
)

# The ski seasons run from December to mid April, so these windows cover whole winters.
V3_SKI_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-01-08", "2025-03-14"),
    ("2024-02-05", "2025-02-20"),
    ("2024-03-11", "2025-04-04"),
    ("2023-12-18", "2025-01-26"),
)

V3_SKI_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-01-15", "2024-03-07"),
    ("2024-12-16", "2025-02-27"),
    ("2024-02-12", "2024-04-02"),
    ("2025-01-13", "2025-03-24"),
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
# OBSERVATORY TIME
# =============================================================================

_OBS_DDL = """CREATE TABLE telescopes (
    scope_id INTEGER PRIMARY KEY,
    scope_code TEXT NOT NULL,
    mountain TEXT NOT NULL,
    aperture_cm INTEGER NOT NULL,
    is_robotic INTEGER NOT NULL
);

CREATE TABLE astronomers (
    astronomer_id INTEGER PRIMARY KEY,
    astro_ref TEXT NOT NULL,
    institution_type TEXT NOT NULL,
    career_stage TEXT NOT NULL,
    joined_year INTEGER NOT NULL
);

CREATE TABLE proposals (
    proposal_id INTEGER PRIMARY KEY,
    astronomer_id INTEGER NOT NULL REFERENCES astronomers(astronomer_id),
    proposal_code TEXT NOT NULL,
    science_area TEXT NOT NULL,
    hours_requested REAL NOT NULL,
    submitted_date TEXT NOT NULL,
    decision TEXT NOT NULL
);

CREATE TABLE observing_nights (
    night_id INTEGER PRIMARY KEY,
    scope_id INTEGER NOT NULL REFERENCES telescopes(scope_id),
    proposal_id INTEGER NOT NULL REFERENCES proposals(proposal_id),
    night_date TEXT NOT NULL,
    hours_allocated REAL NOT NULL,
    seeing_arcsec REAL,
    weather_status TEXT NOT NULL
);

CREATE TABLE exposures (
    exposure_id INTEGER PRIMARY KEY,
    night_id INTEGER NOT NULL REFERENCES observing_nights(night_id),
    target_code TEXT NOT NULL,
    filter_band TEXT NOT NULL,
    exposure_s INTEGER NOT NULL,
    quality_flag TEXT NOT NULL,
    snr REAL
);

CREATE TABLE fault_reports (
    fault_id INTEGER PRIMARY KEY,
    scope_id INTEGER NOT NULL REFERENCES telescopes(scope_id),
    reported_date TEXT NOT NULL,
    severity TEXT NOT NULL,
    downtime_h REAL NOT NULL,
    resolved_date TEXT
);

CREATE TABLE archive_downloads (
    download_id INTEGER PRIMARY KEY,
    exposure_id INTEGER NOT NULL REFERENCES exposures(exposure_id),
    astronomer_id INTEGER NOT NULL REFERENCES astronomers(astronomer_id),
    downloaded_date TEXT NOT NULL,
    size_mb REAL NOT NULL,
    access_type TEXT NOT NULL
);"""

_OBS_AREAS = ("exoplanets", "galaxies", "stellar", "solar_system", "cosmology")
_OBS_BANDS = ("u", "g", "r", "i", "z")
# Both domains hold data up to this day; nothing is observed, reported or downloaded after it.
_OBS_LAST_DAY = "2025-12-05"
# Per telescope: share of the nights. Ostrov (scopes 5 and 6) is cloudy: few clear nights, many lost ones.
_OBS_SCOPE_SHARE = {1: 22, 2: 18, 3: 24, 4: 20, 5: 16}
_OBS_CLEAR_ODDS = {1: 0.62, 2: 0.62, 3: 0.62, 4: 0.62, 5: 0.35, 6: 0.35}


def _obs_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 3303)
    scope_rows = [
        (1, f"KR-A{seed % 7}", "Kestrel Ridge", 120, 0),
        (2, f"KR-B{seed % 7}", "Kestrel Ridge", 60, 0),
        (3, f"LS-C{seed % 7}", "La Selva", 200, 0),
        (4, f"LS-R{seed % 7}", "La Selva", 40, 1),
        (5, f"OS-R{seed % 7}", "Ostrov", 35, 1),
        (6, f"OS-D{seed % 7}", "Ostrov", 80, 0),
    ]
    # Astronomers 17 and 18 never submit a proposal.
    astronomer_rows = [
        (
            aid,
            f"AS{seed % 13:02d}-{aid:04d}",
            rng.choice(("university", "university", "institute", "amateur")),
            rng.choice(("student", "postdoc", "postdoc", "faculty")),
            rng.randint(2003, 2024),
        )
        for aid in range(1, 19)
    ]

    proposal_rows = []
    for aid in range(1, 17):
        for _ in range(rng.randint(2, 4)):
            roll = rng.random()
            decision = "accepted" if roll < 0.45 else ("waitlisted" if roll < 0.65 else "declined")
            proposal_rows.append(
                (
                    len(proposal_rows) + 1,
                    aid,
                    f"PR{seed % 11:02d}-{len(proposal_rows) + 1:04d}",
                    rng.choice(_OBS_AREAS),
                    rng.choice((10.0, 20.0, 30.0, 40.0, 60.0)),
                    rand_date(rng, "2023-06-01", "2025-06-30"),
                    decision,
                )
            )
    # Proposal 1 is accepted and filed early, so the retired telescope 6 has a proposal to take its nights from.
    first = proposal_rows[0]
    proposal_rows[0] = (*first[:5], "2023-07-10", "accepted")

    night_rows = []
    exposure_rows = []
    download_rows = []
    night_dates = {}

    def add_night(proposal: tuple, scope_id: int, night_date: str) -> None:
        nid = len(night_rows) + 1
        robotic = scope_id in (4, 5)
        hours = rng.choice((2.0, 2.5, 3.0, 4.0)) if robotic else rng.choice((5.0, 6.5, 8.0, 9.5, 10.0))
        # The Ostrov robot has no seeing monitor.
        seeing = None if scope_id == 5 or rng.random() < 0.2 else round(rng.uniform(0.5, 2.4), 2)
        roll = rng.random()
        clear = _OBS_CLEAR_ODDS[scope_id]
        weather = "clear" if roll < clear else ("partial" if roll < clear + (1 - clear) / 2 else "clouded_out")
        night_rows.append((nid, scope_id, proposal[0], night_date, hours, seeing, weather))
        night_dates[nid] = night_date
        if weather == "clouded_out":
            return
        # A partial night often loses its whole run to an instrument fault and keeps no exposure.
        count = (0 if rng.random() < 0.3 else rng.randint(1, 3)) if weather == "partial" else rng.randint(3, 6)
        for _ in range(count):
            roll = rng.random()
            quality = "good" if roll < 0.65 else ("marginal" if roll < 0.85 else "bad")
            snr = None if rng.random() < 0.2 else round(rng.uniform(8.0, 120.0), 1)
            exposure_rows.append(
                (
                    len(exposure_rows) + 1,
                    nid,
                    f"T{rng.randint(100, 999)}",
                    rng.choice(_OBS_BANDS),
                    rng.choice((60, 120, 300, 600, 900)),
                    quality,
                    snr,
                )
            )

    scopes = tuple(_OBS_SCOPE_SHARE)
    weights = tuple(_OBS_SCOPE_SHARE.values())
    for proposal in proposal_rows:
        if proposal[6] == "declined":
            continue
        submitted = proposal[5]
        for _ in range(rng.randint(3, 7) if proposal[6] == "accepted" else rng.randint(1, 3)):
            scope_id = rng.choices(scopes, weights=weights)[0]
            night_date = rand_date(rng, add_days(submitted, 20), min(add_days(submitted, 330), _OBS_LAST_DAY))
            add_night(proposal, scope_id, night_date)
    # Telescope 6, the Ostrov dome, was retired on 2024-02-08, before every question's date range: a telescope-level
    # LEFT JOIN meets it but never counts one of its nights.
    early = [p for p in proposal_rows if p[5] <= "2023-12-31" and p[6] != "declined"]
    for _ in range(3):
        proposal = rng.choice(early)
        add_night(proposal, 6, rand_date(rng, add_days(proposal[5], 20), "2024-02-08"))

    exposure_nights = {row[0]: row[1] for row in exposure_rows}
    for exposure in exposure_rows:
        if exposure[5] == "bad" or rng.random() < 0.65:
            continue
        for _ in range(rng.randint(1, 2)):
            downloaded = add_days(night_dates[exposure_nights[exposure[0]]], rng.randint(1, 240))
            if downloaded > _OBS_LAST_DAY:
                continue
            download_rows.append(
                (
                    len(download_rows) + 1,
                    exposure[0],
                    rng.randint(1, 16),
                    downloaded,
                    round(rng.uniform(20.0, 900.0), 1),
                    "public" if rng.random() < 0.6 else "proprietary",
                )
            )

    fault_rows = []
    for scope_id in range(1, 6):
        for _ in range(rng.randint(3, 7)):
            reported = rand_date(rng, "2024-01-05", _OBS_LAST_DAY)
            roll = rng.random()
            severity = "minor" if roll < 0.5 else ("major" if roll < 0.8 else "critical")
            resolved = add_days(reported, rng.randint(1, 14))
            if resolved > _OBS_LAST_DAY or rng.random() < 0.1:
                resolved = None
            fault_rows.append(
                (len(fault_rows) + 1, scope_id, reported, severity, round(rng.uniform(1.0, 72.0), 1), resolved)
            )
    # Telescope 6 logs two faults before it was retired.
    for _ in range(2):
        reported = rand_date(rng, "2023-09-01", "2024-02-08")
        fault_rows.append(
            (len(fault_rows) + 1, 6, reported, "major", round(rng.uniform(1.0, 72.0), 1), add_days(reported, 3))
        )

    return join_inserts(
        [
            make_inserts(
                "telescopes", ["scope_id", "scope_code", "mountain", "aperture_cm", "is_robotic"], scope_rows
            ),
            make_inserts(
                "astronomers",
                ["astronomer_id", "astro_ref", "institution_type", "career_stage", "joined_year"],
                astronomer_rows,
            ),
            make_inserts(
                "proposals",
                [
                    "proposal_id",
                    "astronomer_id",
                    "proposal_code",
                    "science_area",
                    "hours_requested",
                    "submitted_date",
                    "decision",
                ],
                proposal_rows,
            ),
            make_inserts(
                "observing_nights",
                [
                    "night_id",
                    "scope_id",
                    "proposal_id",
                    "night_date",
                    "hours_allocated",
                    "seeing_arcsec",
                    "weather_status",
                ],
                night_rows,
            ),
            make_inserts(
                "exposures",
                ["exposure_id", "night_id", "target_code", "filter_band", "exposure_s", "quality_flag", "snr"],
                exposure_rows,
            ),
            make_inserts(
                "fault_reports",
                ["fault_id", "scope_id", "reported_date", "severity", "downtime_h", "resolved_date"],
                fault_rows,
            ),
            make_inserts(
                "archive_downloads",
                ["download_id", "exposure_id", "astronomer_id", "downloaded_date", "size_mb", "access_type"],
                download_rows,
            ),
        ]
    )


def _obs_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        min_nights = pick_variant((6, 7, 6, 7), v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT p.science_area, COUNT(n.night_id) AS night_count, SUM(n.hours_allocated) AS total_hours\n"
            f"FROM proposals p\n"
            f"JOIN observing_nights n ON n.proposal_id = p.proposal_id\n"
            f"WHERE n.weather_status != 'clouded_out' AND {window}\n"
            f"GROUP BY p.science_area\n"
            f"HAVING COUNT(n.night_id) >= {min_nights}\n"
            f"ORDER BY total_hours DESC, p.science_area ASC;"
        )
        threshold_on_all_nights = (
            f"SELECT p.science_area, SUM(CASE WHEN n.weather_status != 'clouded_out' THEN 1 ELSE 0 END) AS n,\n"
            f"       SUM(CASE WHEN n.weather_status != 'clouded_out' THEN n.hours_allocated ELSE 0 END) AS hours\n"
            f"FROM proposals p\n"
            f"JOIN observing_nights n ON n.proposal_id = p.proposal_id\n"
            f"WHERE {window}\n"
            f"GROUP BY p.science_area\n"
            f"HAVING COUNT(*) >= {min_nights}\n"
            f"ORDER BY hours DESC, p.science_area ASC;"
        )
        return RenderedTask(
            question=(
                f"Ignore every observing night whose weather_status is 'clouded_out'. Which science_area values, "
                f"taking the science_area of the proposal that each night was allocated to, have at least "
                f"{min_nights} of the remaining nights with a night_date from {w0} to {w1}, both days counted? "
                f"Return science_area, night_count and total_hours (the summed hours_allocated of those nights), in "
                f"that order. Put the area with the most total_hours first; areas with equal hours are ordered by "
                f"science_area, A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("n.weather_status != 'clouded_out'", _ANY),
                (window, _ANY),
                (f"COUNT(n.night_id) >= {min_nights}", _ANY),
                ("ORDER BY total_hours DESC", "ORDER BY night_count DESC"),
            )
            + (threshold_on_all_nights,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT a.career_stage, COUNT(n.night_id) AS night_count,\n"
            f"       ROUND(AVG(julianday(n.night_date) - julianday(p.submitted_date)), 1) AS avg_wait_days,\n"
            f"       MAX(julianday(n.night_date) - julianday(p.submitted_date)) AS longest_wait_days\n"
            f"FROM observing_nights n\n"
            f"JOIN proposals p ON p.proposal_id = n.proposal_id\n"
            f"JOIN astronomers a ON a.astronomer_id = p.astronomer_id\n"
            f"WHERE p.decision = 'accepted' AND n.weather_status != 'clouded_out' AND {window}\n"
            f"GROUP BY a.career_stage;"
        )
        return RenderedTask(
            question=(
                f"The wait of a night is julianday(night_date) minus julianday(submitted_date) of the proposal it "
                f"belongs to. Use the observing_nights with a night_date between {w0} and {w1} (inclusive) that were "
                f"not clouded out (weather_status is not 'clouded_out') and whose proposal has the decision "
                f"'accepted'. For each career_stage of the astronomer who filed the proposal, report night_count, "
                f"avg_wait_days (the mean wait, rounded to 1 decimal place) and longest_wait_days (the largest "
                f"wait). Columns: career_stage, night_count, avg_wait_days, longest_wait_days."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("p.decision = 'accepted'", _ANY),
                ("n.weather_status != 'clouded_out'", _ANY),
                (window, _ANY),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT e.filter_band, COUNT(e.exposure_id) AS exposure_count, COUNT(e.snr) AS snr_readings,\n"
            f"       ROUND(AVG(e.snr), 2) AS avg_snr\n"
            f"FROM exposures e\n"
            f"JOIN observing_nights n ON n.night_id = e.night_id\n"
            f"JOIN telescopes t ON t.scope_id = n.scope_id\n"
            f"WHERE t.is_robotic = 0 AND e.quality_flag != 'bad' AND {window}\n"
            f"GROUP BY e.filter_band;"
        )
        return RenderedTask(
            question=(
                f"Per filter_band, summarise the exposures taken on nights with a night_date no earlier than {w0} and "
                f"no later than {w1} at a telescope that is operated by hand (is_robotic = 0), leaving out exposures "
                f"whose quality_flag is 'bad'. Give exposure_count, snr_readings (how many of those exposures have "
                f"an snr) and avg_snr (the mean snr, rounded to 2 decimal places). Return the columns filter_band, "
                f"exposure_count, snr_readings and avg_snr."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("t.is_robotic = 0", _ANY),
                ("e.quality_flag != 'bad'", _ANY),
                (window, _ANY),
                ("COUNT(e.snr)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT a.astronomer_id, a.astro_ref, ROUND(COALESCE(SUM(n.hours_allocated), 0), 1) AS hours_observed\n"
            f"FROM astronomers a\n"
            f"LEFT JOIN proposals p ON p.astronomer_id = a.astronomer_id\n"
            f"LEFT JOIN observing_nights n ON n.proposal_id = p.proposal_id AND n.weather_status != 'clouded_out' "
            f"AND {window}\n"
            f"GROUP BY a.astronomer_id, a.astro_ref\n"
            f"ORDER BY hours_observed DESC, a.astronomer_id ASC;"
        )
        return RenderedTask(
            question=(
                f"List every astronomer, also those who observed nothing, with hours_observed: the hours_allocated "
                f"added up over the observing nights of all their proposals that are dated from {w0} through {w1} "
                f"(both ends included) and were not clouded out (weather_status is not 'clouded_out'), rounded to 1 "
                f"decimal place, or 0 when no night qualifies. Return astronomer_id, astro_ref, hours_observed. Sort "
                f"hours_observed from high to low, and astronomer_id from low to high when two astronomers are equal."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("n.weather_status != 'clouded_out'", _ANY),
                (window, _ANY),
                ("p.proposal_id AND n.weather_status", "p.proposal_id\nWHERE n.weather_status"),
                ("COALESCE(SUM(n.hours_allocated), 0)", "SUM(n.hours_allocated)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V3_SHORT_WINDOWS, v)
        window = f"f.reported_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT t.scope_id, t.scope_code, t.mountain\n"
            f"FROM telescopes t\n"
            f"LEFT JOIN fault_reports f ON f.scope_id = t.scope_id AND f.severity IN ('major', 'critical') "
            f"AND {window}\n"
            f"WHERE f.fault_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Which telescopes have no fault_reports row with a severity of 'major' or 'critical' and a "
                f"reported_date from {s0} to {s1}, both days counted? A fault that was resolved in the meantime "
                f"still counts as reported. Output scope_id, scope_code and mountain."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("f.severity IN ('major', 'critical')", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"p.submitted_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT a.institution_type, COUNT(p.proposal_id) AS proposals_filed,\n"
            f"       SUM(CASE WHEN p.decision = 'accepted' THEN 1 ELSE 0 END) AS accepted_count,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN p.decision = 'accepted' THEN 1 ELSE 0 END) "
            f"/ COUNT(p.proposal_id), 2) AS accepted_pct\n"
            f"FROM proposals p\n"
            f"JOIN astronomers a ON a.astronomer_id = p.astronomer_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.institution_type;"
        )
        return RenderedTask(
            question=(
                f"Group the proposals with a submitted_date on or after {w0} and on or before {w1} by the "
                f"institution_type of the astronomer who filed them. For each type return proposals_filed, "
                f"accepted_count (proposals whose decision is 'accepted') and accepted_pct, the accepted proposals "
                f"as a percentage of proposals_filed rounded to 2 decimal places. Only types with such proposals "
                f"appear. The columns, in order: institution_type, proposals_filed, accepted_count, accepted_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (
                    "p.decision = 'accepted' THEN 1 ELSE 0 END) / COUNT",
                    "p.decision != 'declined' THEN 1 ELSE 0 END) / COUNT",
                ),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        night_window = f"night_date BETWEEN '{w0}' AND '{w1}'"
        fault_window = f"reported_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH nc AS (\n"
            f"    SELECT scope_id, COUNT(night_id) AS n_nights FROM observing_nights WHERE {night_window} "
            f"GROUP BY scope_id\n"
            f"),\n"
            f"fc AS (\n"
            f"    SELECT scope_id, COUNT(fault_id) AS n_faults FROM fault_reports WHERE {fault_window} "
            f"GROUP BY scope_id\n"
            f")\n"
            f"SELECT t.scope_code, COALESCE(nc.n_nights, 0) AS nights_run, COALESCE(fc.n_faults, 0) AS faults_logged\n"
            f"FROM telescopes t\n"
            f"LEFT JOIN nc ON nc.scope_id = t.scope_id\n"
            f"LEFT JOIN fc ON fc.scope_id = t.scope_id\n"
            f"ORDER BY t.scope_code ASC;"
        )
        fanned_out = (
            f"SELECT t.scope_code, COUNT(n.night_id) AS nights_run, COUNT(f.fault_id) AS faults_logged\n"
            f"FROM telescopes t\n"
            f"LEFT JOIN observing_nights n ON n.scope_id = t.scope_id AND n.{night_window}\n"
            f"LEFT JOIN fault_reports f ON f.scope_id = t.scope_id AND f.{fault_window}\n"
            f"GROUP BY t.scope_id, t.scope_code\n"
            f"ORDER BY t.scope_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For every telescope, report nights_run, the number of observing_nights with a night_date from {w0} "
                f"up to and including {w1} (whatever the weather_status), and faults_logged, the number of "
                f"fault_reports of any severity with a reported_date in that same period. Count each night and each "
                f"fault once; a telescope with none shows 0. Columns: scope_code, nights_run, faults_logged, sorted "
                f"by scope_code ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (night_window, _ANY), (fault_window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        top_k = pick_variant((2, 2, 3, 2), v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH cn AS (\n"
            f"    SELECT a.career_stage, a.astronomer_id, COUNT(n.night_id) AS clear_nights\n"
            f"    FROM astronomers a\n"
            f"    JOIN proposals p ON p.astronomer_id = a.astronomer_id\n"
            f"    JOIN observing_nights n ON n.proposal_id = p.proposal_id\n"
            f"    WHERE n.weather_status = 'clear' AND {window}\n"
            f"    GROUP BY a.career_stage, a.astronomer_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT career_stage, astronomer_id, clear_nights,\n"
            f"           DENSE_RANK() OVER (PARTITION BY career_stage ORDER BY clear_nights DESC) AS stage_rank\n"
            f"    FROM cn\n"
            f")\n"
            f"SELECT career_stage, astronomer_id, clear_nights, stage_rank\n"
            f"FROM rk\n"
            f"WHERE stage_rank <= {top_k}\n"
            f"ORDER BY career_stage ASC, stage_rank ASC, astronomer_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Within each career_stage, rank astronomers by how many observing nights with weather_status 'clear' "
                f"their proposals were given from {w0} up to and including {w1}. Rank with DENSE_RANK, so the top "
                f"count is rank 1, astronomers on equal counts get the same rank, and the next lower count takes the "
                f"very next rank number. Astronomers without such "
                f"a night are left out. Keep stage_rank {top_k} or better (stage_rank <= {top_k}). Output "
                f"career_stage, astronomer_id, clear_nights, stage_rank, ordered by career_stage, then stage_rank, "
                f"then astronomer_id, all ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("n.weather_status = 'clear'", _ANY),
                (window, _ANY),
                (f"stage_rank <= {top_k}", _ANY),
                ("DENSE_RANK()", "RANK()"),
                ("DENSE_RANK()", "ROW_NUMBER()"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"night_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mh AS (\n"
            f"    SELECT substr(night_date, 1, 7) AS night_month, SUM(hours_allocated) AS monthly_hours\n"
            f"    FROM observing_nights\n"
            f"    WHERE weather_status != 'clouded_out' AND {window}\n"
            f"    GROUP BY substr(night_date, 1, 7)\n"
            f")\n"
            f"SELECT night_month, monthly_hours,\n"
            f"       monthly_hours - LAG(monthly_hours) OVER (ORDER BY night_month) AS change_hours,\n"
            f"       SUM(monthly_hours) OVER (ORDER BY night_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
            f"AS running_hours\n"
            f"FROM mh\n"
            f"ORDER BY night_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Month by month (YYYY-MM of night_date), add up the hours_allocated of observing nights dated "
                f"between {w0} and {w1}, counting both end dates, whose weather_status is not 'clouded_out'. Only "
                f"months with such nights appear. Add change_hours, this month's total less the "
                f"total of the month listed just before it (NULL on the first row), and running_hours, the "
                f"cumulative total over the listed months from the first one through the current one. Columns: night_month, monthly_hours, "
                f"change_hours, running_hours. Oldest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("weather_status != 'clouded_out'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"ad.downloaded_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH md AS (\n"
            f"    SELECT t.mountain, COUNT(ad.download_id) AS mountain_downloads\n"
            f"    FROM archive_downloads ad\n"
            f"    JOIN exposures e ON e.exposure_id = ad.exposure_id\n"
            f"    JOIN observing_nights n ON n.night_id = e.night_id\n"
            f"    JOIN telescopes t ON t.scope_id = n.scope_id\n"
            f"    WHERE ad.access_type = 'public' AND {window}\n"
            f"    GROUP BY t.mountain\n"
            f")\n"
            f"SELECT mountain, mountain_downloads,\n"
            f"       ROUND(100.0 * mountain_downloads / SUM(mountain_downloads) OVER (), 2) AS download_share_pct\n"
            f"FROM md\n"
            f"ORDER BY mountain_downloads DESC, mountain ASC;"
        )
        return RenderedTask(
            question=(
                f"Credit each archive download to the mountain of the telescope that took the exposure. Using the "
                f"archive_downloads dated (downloaded_date) in the period {w0} through {w1} (both ends included) "
                f"whose access_type is 'public', give per mountain: mountain, mountain_downloads (the number of such "
                f"downloads) and download_share_pct (the share of mountain_downloads in all such downloads, in "
                f"percent, rounded to 2 decimal places). Order: largest mountain_downloads first, ties by mountain "
                f"A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("ad.access_type = 'public'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT t.scope_id, t.scope_code, COUNT(n.night_id) AS clear_nights\n"
            f"FROM telescopes t\n"
            f"LEFT JOIN observing_nights n ON n.scope_id = t.scope_id\n"
            f"WHERE n.weather_status = 'clear' AND {window}\n"
            f"GROUP BY t.scope_id, t.scope_code\n"
            f"ORDER BY t.scope_id ASC;"
        )
        gold = (
            f"SELECT t.scope_id, t.scope_code, COUNT(n.night_id) AS clear_nights\n"
            f"FROM telescopes t\n"
            f"LEFT JOIN observing_nights n ON n.scope_id = t.scope_id AND n.weather_status = 'clear' AND {window}\n"
            f"GROUP BY t.scope_id, t.scope_code\n"
            f"ORDER BY t.scope_id ASC;"
        )
        return RenderedTask(
            question=(
                f"This query should list each telescope with clear_nights, counting its observing nights "
                f"that have weather_status 'clear' and a night_date between {w0} and {w1} inclusive. Telescopes with "
                f"no such night vanish from its output, yet they belong in it with a count of 0. Fix the query. "
                f"Output: scope_id, "
                f"scope_code, clear_nights; sort by scope_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("n.weather_status = 'clear'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT t.mountain, SUM(n.hours_allocated) AS total_hours, COUNT(e.exposure_id) AS exposures_taken\n"
            f"FROM telescopes t\n"
            f"JOIN observing_nights n ON n.scope_id = t.scope_id\n"
            f"JOIN exposures e ON e.night_id = n.night_id\n"
            f"WHERE n.weather_status != 'clouded_out' AND {window}\n"
            f"GROUP BY t.mountain\n"
            f"ORDER BY t.mountain ASC;"
        )
        gold = (
            f"WITH ec AS (\n"
            f"    SELECT night_id, COUNT(*) AS n_exposures FROM exposures GROUP BY night_id\n"
            f")\n"
            f"SELECT t.mountain, SUM(n.hours_allocated) AS total_hours, COALESCE(SUM(ec.n_exposures), 0) AS exposures_taken\n"
            f"FROM telescopes t\n"
            f"JOIN observing_nights n ON n.scope_id = t.scope_id\n"
            f"LEFT JOIN ec ON ec.night_id = n.night_id\n"
            f"WHERE n.weather_status != 'clouded_out' AND {window}\n"
            f"GROUP BY t.mountain\n"
            f"ORDER BY t.mountain ASC;"
        )
        return RenderedTask(
            question=(
                f"This query double counts. Per mountain, over the observing nights from {w0} up to and including "
                f"{w1} with a weather_status other than 'clouded_out', total_hours must add each night's "
                f"hours_allocated once, however many exposures it holds; a night that kept no exposure still counts. "
                f"exposures_taken must count the exposures taken on those nights. List only mountains that have such "
                f"nights. Fix it. Columns: mountain, total_hours, exposures_taken; order by mountain A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, ("n.weather_status != 'clouded_out'", _ANY), (window, _ANY), ("LEFT JOIN ec", "JOIN ec")
            ),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_WINDOWS, v)
        window = f"n.night_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT t.scope_code, COUNT(*) AS seeing_logged, ROUND(AVG(n.seeing_arcsec), 2) AS mean_seeing\n"
            f"FROM telescopes t\n"
            f"JOIN observing_nights n ON n.scope_id = t.scope_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.scope_code\n"
            f"ORDER BY t.scope_code ASC;"
        )
        gold = (
            f"SELECT t.scope_code, COUNT(n.seeing_arcsec) AS seeing_logged, ROUND(AVG(n.seeing_arcsec), 2) AS mean_seeing\n"
            f"FROM telescopes t\n"
            f"JOIN observing_nights n ON n.scope_id = t.scope_id\n"
            f"WHERE {window}\n"
            f"GROUP BY t.scope_code\n"
            f"ORDER BY t.scope_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Per telescope, over observing nights of any weather_status with a night_date no earlier than {w0} "
                f"and no later than {w1}, seeing_logged should count only the nights that have a seeing_arcsec "
                f"value, while mean_seeing stays the average recorded seeing_arcsec rounded to 2 decimal places. Every "
                f"telescope that has at least one such night stays in the output, with an empty mean when no night "
                f"has a value; a telescope without any such night stays out. Fix the query. Output: scope_code, seeing_logged, mean_seeing; order by scope_code "
                f"ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND n.seeing_arcsec IS NOT NULL")
            ),
        )

    return [
        TaskSpec(
            "m1_area_nights",
            "moderate",
            "join_having",
            True,
            "Drop clouded-out nights before grouping by science_area; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_stage_wait_days",
            "moderate",
            "date_arithmetic",
            False,
            "Join night -> proposal -> astronomer and take AVG and MAX of a julianday difference.",
            m2,
        ),
        TaskSpec(
            "m3_band_snr_readings",
            "moderate",
            "filter_agg",
            False,
            "COUNT(e.snr) skips exposures without a reading; filter on the telescope's is_robotic.",
            m3,
        ),
        TaskSpec(
            "h1_astronomer_hours_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the night filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_scopes_no_major_fault",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join telescopes against major or critical faults with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_type_accepted_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * accepted_count / proposals_filed per institution_type.",
            h3,
        ),
        TaskSpec(
            "h4_scope_nights_faults",
            "hard",
            "preagg_fanout",
            True,
            "Count nights and faults per telescope separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_stage_clear_rank",
            "extra_hard",
            "window_cte",
            True,
            "Count clear nights per astronomer first, then DENSE_RANK within career_stage.",
            x1,
        ),
        TaskSpec(
            "x2_monthly_hours_lag",
            "extra_hard",
            "window_lag_running",
            True,
            "Group by YYYY-MM, then subtract LAG and take a running SUM.",
            x2,
        ),
        TaskSpec(
            "x3_mountain_download_share",
            "extra_hard",
            "share_of_total",
            True,
            "Credit downloads through exposure and night to the mountain; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_scope_clear_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the night filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_hours_exposures_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count exposures per night_id, then LEFT JOIN it to observing_nights.",
            b2,
        ),
        TaskSpec(
            "b3_seeing_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(n.seeing_arcsec) instead of COUNT(*).",
            b3,
        ),
    ]


# =============================================================================
# SKI RESORT
# =============================================================================

_SKI_DDL = """CREATE TABLE lifts (
    lift_id INTEGER PRIMARY KEY,
    lift_code TEXT NOT NULL,
    zone TEXT NOT NULL,
    lift_type TEXT NOT NULL,
    capacity_pph INTEGER NOT NULL
);

CREATE TABLE pass_holders (
    holder_id INTEGER PRIMARY KEY,
    holder_ref TEXT NOT NULL,
    home_country TEXT NOT NULL,
    skill_level TEXT NOT NULL,
    first_season INTEGER NOT NULL
);

CREATE TABLE lift_passes (
    pass_id INTEGER PRIMARY KEY,
    holder_id INTEGER NOT NULL REFERENCES pass_holders(holder_id),
    pass_kind TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    price_eur REAL NOT NULL,
    pass_status TEXT NOT NULL
);

CREATE TABLE lift_scans (
    scan_id INTEGER PRIMARY KEY,
    pass_id INTEGER NOT NULL REFERENCES lift_passes(pass_id),
    lift_id INTEGER NOT NULL REFERENCES lifts(lift_id),
    scanned_date TEXT NOT NULL,
    scan_result TEXT NOT NULL
);

CREATE TABLE ski_instructors (
    instructor_id INTEGER PRIMARY KEY,
    instructor_code TEXT NOT NULL,
    discipline TEXT NOT NULL,
    certified_year INTEGER NOT NULL
);

CREATE TABLE snow_lessons (
    lesson_id INTEGER PRIMARY KEY,
    instructor_id INTEGER NOT NULL REFERENCES ski_instructors(instructor_id),
    holder_id INTEGER NOT NULL REFERENCES pass_holders(holder_id),
    lesson_date TEXT NOT NULL,
    lesson_kind TEXT NOT NULL,
    duration_h REAL NOT NULL,
    fee_eur REAL NOT NULL,
    lesson_status TEXT NOT NULL,
    rating INTEGER
);

CREATE TABLE lift_closures (
    closure_id INTEGER PRIMARY KEY,
    lift_id INTEGER NOT NULL REFERENCES lifts(lift_id),
    closed_date TEXT NOT NULL,
    reason TEXT NOT NULL,
    hours_closed REAL NOT NULL
);"""

# Both domains hold data up to this day; nothing is scanned, taught or closed after it.
_SKI_LAST_DAY = "2025-04-12"
# The two winters: first day of sale, last day of operation.
_SKI_SEASONS = (("2023-12-01", "2024-04-14"), ("2024-12-01", "2025-04-12"))
_SKI_COUNTRIES = ("NO", "DE", "NL", "FR")
# Per lift: share of the scans. The valley gondola is the busiest, the drag lifts are quiet.
_SKI_LIFT_SHARE = {1: 30, 2: 18, 3: 16, 4: 14, 5: 8, 6: 8, 7: 6}
_SKI_LESSON_RATE = {"group": 38.0, "private": 85.0, "kids": 30.0}


def _ski_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 3404)
    # Lift 8 opens after the data ends: no scan and no closure.
    lift_rows = [
        (1, f"LF-V1{seed % 7}", "valley", "gondola", 2400),
        (2, f"LF-V2{seed % 7}", "valley", "chair", 1800),
        (3, f"LF-M1{seed % 7}", "mid", "chair", 2000),
        (4, f"LF-M2{seed % 7}", "mid", "chair", 1500),
        (5, f"LF-S1{seed % 7}", "summit", "drag", 900),
        (6, f"LF-S2{seed % 7}", "summit", "drag", 700),
        (7, f"LF-M3{seed % 7}", "mid", "drag", 800),
        (8, f"LF-S3{seed % 7}", "summit", "chair", 2200),
    ]
    # Holders 17 and 18 never buy a pass or book a lesson.
    holder_rows = [
        (
            hid,
            f"SK{seed % 13:02d}-{hid:04d}",
            rng.choice(_SKI_COUNTRIES),
            rng.choice(("beginner", "intermediate", "intermediate", "advanced", "expert")),
            rng.randint(2005, 2023),
        )
        for hid in range(1, 19)
    ]
    # Instructor 9 teaches nothing.
    instructor_rows = [
        (
            iid,
            f"IN{seed % 9}-{iid:03d}",
            ("ski", "ski", "ski", "ski", "ski", "snowboard", "snowboard", "telemark", "ski")[iid - 1],
            rng.randint(2008, 2023),
        )
        for iid in range(1, 10)
    ]

    pass_rows = []
    scan_rows = []
    lesson_rows = []
    closure_rows = []
    lifts = tuple(_SKI_LIFT_SHARE)
    weights = tuple(_SKI_LIFT_SHARE.values())

    def add_scan(pass_id: int, scanned: str, result: str) -> None:
        lift_id = rng.choices(lifts, weights=weights)[0]
        scan_rows.append((len(scan_rows) + 1, pass_id, lift_id, scanned, result))

    for hid in range(1, 17):
        for _ in range(rng.randint(1, 3)):
            first_day, last_day = rng.choice(_SKI_SEASONS)
            kind = rng.choice(("day", "day", "multi_day", "multi_day", "season"))
            if kind == "season":
                valid_from = add_days(first_day, rng.randint(0, 40))
                valid_to = last_day
                price = rng.choice((480.0, 540.0, 610.0))
            else:
                days = 1 if kind == "day" else rng.randint(2, 6)
                valid_from = rand_date(rng, add_days(first_day, 10), add_days(last_day, -days))
                valid_to = add_days(valid_from, days - 1)
                price = days * rng.choice((52.5, 56.0, 58.5))
            status = "refunded" if rng.random() < 0.08 else "active"
            pid = len(pass_rows) + 1
            pass_rows.append((pid, hid, kind, valid_from, valid_to, price, status))
            # A refunded pass is never scanned, and one in ten day or multi-day passes was bought and left unused.
            if status == "refunded" or (kind != "season" and rng.random() < 0.1):
                continue
            if kind == "season":
                ride_days = {rand_date(rng, valid_from, valid_to) for _ in range(rng.randint(8, 14))}
            else:
                ride_days = {add_days(valid_from, offset) for offset in range(days)}
            for day in sorted(ride_days):
                for _ in range(rng.randint(2, 5)):
                    add_scan(pid, day, "denied_unknown" if rng.random() < 0.03 else "ok")
            if kind != "season" and rng.random() < 0.35:
                for _ in range(rng.randint(1, 2)):
                    late = add_days(valid_to, rng.randint(1, 3))
                    if late <= _SKI_LAST_DAY:
                        add_scan(pid, late, "denied_expired")

    for hid in range(1, 17):
        for _ in range(rng.randint(3, 8)):
            kind = rng.choice(("group", "group", "private", "kids"))
            duration = 1.5 if kind == "kids" else (2.0 if kind == "group" else rng.choice((1.0, 1.5, 2.0)))
            status = "cancelled" if rng.random() < 0.12 else "held"
            instructor = rng.randint(1, 8)
            # The telemark school (instructor 8) does not collect ratings.
            rating = None if status == "cancelled" or instructor == 8 or rng.random() < 0.3 else rng.randint(1, 5)
            first_day, last_day = rng.choice(_SKI_SEASONS)
            lesson_rows.append(
                (
                    len(lesson_rows) + 1,
                    instructor,
                    hid,
                    rand_date(rng, add_days(first_day, 10), last_day),
                    kind,
                    duration,
                    round(_SKI_LESSON_RATE[kind] * duration, 2),
                    status,
                    rating,
                )
            )

    for lid in range(1, 7):
        for _ in range(rng.randint(2, 6)):
            first_day, last_day = rng.choice(_SKI_SEASONS)
            roll = rng.random()
            reason = (
                "wind"
                if roll < 0.45
                else ("maintenance" if roll < 0.7 else ("avalanche_risk" if roll < 0.85 else "staff"))
            )
            closure_rows.append(
                (
                    len(closure_rows) + 1,
                    lid,
                    rand_date(rng, add_days(first_day, 14), last_day),
                    reason,
                    round(rng.uniform(1.0, 9.0), 1),
                )
            )
    # Lift 7 closed only in the first days of the first winter, before every question's date range.
    for _ in range(2):
        closure_rows.append(
            (
                len(closure_rows) + 1,
                7,
                rand_date(rng, "2023-12-03", "2023-12-12"),
                "wind",
                round(rng.uniform(1.0, 9.0), 1),
            )
        )

    return join_inserts(
        [
            make_inserts("lifts", ["lift_id", "lift_code", "zone", "lift_type", "capacity_pph"], lift_rows),
            make_inserts(
                "pass_holders",
                ["holder_id", "holder_ref", "home_country", "skill_level", "first_season"],
                holder_rows,
            ),
            make_inserts(
                "lift_passes",
                ["pass_id", "holder_id", "pass_kind", "valid_from", "valid_to", "price_eur", "pass_status"],
                pass_rows,
            ),
            make_inserts("lift_scans", ["scan_id", "pass_id", "lift_id", "scanned_date", "scan_result"], scan_rows),
            make_inserts(
                "ski_instructors",
                ["instructor_id", "instructor_code", "discipline", "certified_year"],
                instructor_rows,
            ),
            make_inserts(
                "snow_lessons",
                [
                    "lesson_id",
                    "instructor_id",
                    "holder_id",
                    "lesson_date",
                    "lesson_kind",
                    "duration_h",
                    "fee_eur",
                    "lesson_status",
                    "rating",
                ],
                lesson_rows,
            ),
            make_inserts(
                "lift_closures", ["closure_id", "lift_id", "closed_date", "reason", "hours_closed"], closure_rows
            ),
        ]
    )


def _ski_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        min_rides = pick_variant((60, 80, 60, 80), v)
        window = f"s.scanned_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT l.lift_type, COUNT(s.scan_id) AS ride_count, COUNT(DISTINCT s.pass_id) AS distinct_passes\n"
            f"FROM lifts l\n"
            f"JOIN lift_scans s ON s.lift_id = l.lift_id\n"
            f"WHERE s.scan_result = 'ok' AND {window}\n"
            f"GROUP BY l.lift_type\n"
            f"HAVING COUNT(s.scan_id) >= {min_rides}\n"
            f"ORDER BY ride_count DESC, l.lift_type ASC;"
        )
        threshold_on_all_scans = (
            f"SELECT l.lift_type, SUM(CASE WHEN s.scan_result = 'ok' THEN 1 ELSE 0 END) AS n,\n"
            f"       COUNT(DISTINCT CASE WHEN s.scan_result = 'ok' THEN s.pass_id END) AS passes\n"
            f"FROM lifts l\n"
            f"JOIN lift_scans s ON s.lift_id = l.lift_id\n"
            f"WHERE {window}\n"
            f"GROUP BY l.lift_type\n"
            f"HAVING COUNT(*) >= {min_rides}\n"
            f"ORDER BY n DESC, l.lift_type ASC;"
        )
        return RenderedTask(
            question=(
                f"Only scans whose scan_result is 'ok' count as rides. Which lift_type values have at least "
                f"{min_rides} rides with a scanned_date on or after {w0} and on or before {w1}? Report lift_type, "
                f"ride_count and distinct_passes (the number of different passes behind those rides), in that "
                f"order. The type with the most rides comes first; equal ride counts are settled alphabetically by "
                f"lift_type."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("s.scan_result = 'ok'", _ANY),
                (window, _ANY),
                (f"COUNT(s.scan_id) >= {min_rides}", _ANY),
                ("COUNT(DISTINCT s.pass_id)", "COUNT(s.pass_id)"),
            )
            + (threshold_on_all_scans,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"p.valid_from BETWEEN '{w0}' AND '{w1}'"
        span = "(julianday(p.valid_to) - julianday(p.valid_from) + 1)"
        gold = (
            f"SELECT p.pass_kind, COUNT(p.pass_id) AS pass_count,\n"
            f"       ROUND(AVG({span}), 1) AS avg_valid_days,\n"
            f"       ROUND(AVG(p.price_eur / {span}), 2) AS avg_price_per_day\n"
            f"FROM lift_passes p\n"
            f"WHERE p.pass_status = 'active' AND {window}\n"
            f"GROUP BY p.pass_kind;"
        )
        return RenderedTask(
            question=(
                f"A pass is valid for julianday(valid_to) minus julianday(valid_from) plus 1 days, and its price per "
                f"day is price_eur divided by that number of days. Take the lift_passes with a valid_from from {w0} "
                f"up to and including {w1} whose pass_status is 'active'. For each pass_kind, report how many there "
                f"are (pass_count), the mean number of valid days (avg_valid_days) rounded to 1 decimal place and "
                f"the mean price per day (avg_price_per_day) rounded to 2 decimal places. Output columns: pass_kind, "
                f"pass_count, avg_valid_days, avg_price_per_day."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("p.pass_status = 'active'", _ANY),
                (window, _ANY),
                (span, "(julianday(p.valid_to) - julianday(p.valid_from))"),
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"l.lesson_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT i.discipline, COUNT(l.lesson_id) AS lesson_count, COUNT(l.rating) AS rated_lessons,\n"
            f"       ROUND(AVG(l.rating), 2) AS avg_rating\n"
            f"FROM ski_instructors i\n"
            f"JOIN snow_lessons l ON l.instructor_id = i.instructor_id\n"
            f"WHERE l.lesson_status = 'held' AND l.lesson_kind != 'kids' AND {window}\n"
            f"GROUP BY i.discipline;"
        )
        return RenderedTask(
            question=(
                f"Per discipline of the instructor, summarise the snow_lessons with a lesson_date between {w0} and "
                f"{w1} (both days included) that were held (lesson_status = 'held'), skipping lessons whose "
                f"lesson_kind is 'kids'. Give lesson_count, rated_lessons (how many of those lessons have a rating) "
                f"and avg_rating (their mean rating, rounded to 2 decimal places). Return the columns discipline, "
                f"lesson_count, rated_lessons and avg_rating."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("l.lesson_status = 'held'", _ANY),
                ("l.lesson_kind != 'kids'", _ANY),
                (window, _ANY),
                ("COUNT(l.rating)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"l.lesson_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT ph.holder_id, ph.holder_ref, ROUND(COALESCE(SUM(l.fee_eur), 0), 2) AS lesson_spend\n"
            f"FROM pass_holders ph\n"
            f"LEFT JOIN snow_lessons l ON l.holder_id = ph.holder_id AND l.lesson_status = 'held' AND {window}\n"
            f"GROUP BY ph.holder_id, ph.holder_ref\n"
            f"ORDER BY lesson_spend DESC, ph.holder_id ASC;"
        )
        return RenderedTask(
            question=(
                f"List all pass holders, including those who booked no lesson, with lesson_spend: the fee_eur of "
                f"their snow_lessons dated in the period {w0} through {w1} (both ends included) whose lesson_status "
                f"is 'held', summed, rounded to 2 decimals and shown as 0 for a holder without a qualifying lesson. Return "
                f"holder_id, holder_ref, lesson_spend. Sort on lesson_spend from high to low, and on holder_id from "
                f"low to high when two holders are equal."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("l.lesson_status = 'held'", _ANY),
                (window, _ANY),
                ("ph.holder_id AND l.lesson_status", "ph.holder_id\nWHERE l.lesson_status"),
                ("COALESCE(SUM(l.fee_eur), 0)", "SUM(l.fee_eur)"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V3_SKI_SHORT_WINDOWS, v)
        window = f"c.closed_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT l.lift_id, l.lift_code, l.zone\n"
            f"FROM lifts l\n"
            f"LEFT JOIN lift_closures c ON c.lift_id = l.lift_id AND c.reason IN ('wind', 'avalanche_risk') "
            f"AND {window}\n"
            f"WHERE c.closure_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Which lifts have no lift_closures row with a reason of 'wind' or 'avalanche_risk' and a "
                f"closed_date from {s0} to {s1}, both days counted? A closure of any other reason does not matter. "
                f"Output lift_id, lift_code and zone."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("c.reason IN ('wind', 'avalanche_risk')", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"s.scanned_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT ph.skill_level, COUNT(s.scan_id) AS scans_total,\n"
            f"       SUM(CASE WHEN s.scan_result != 'ok' THEN 1 ELSE 0 END) AS denied_scans,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN s.scan_result != 'ok' THEN 1 ELSE 0 END) "
            f"/ COUNT(s.scan_id), 2) AS denied_pct\n"
            f"FROM lift_scans s\n"
            f"JOIN lift_passes p ON p.pass_id = s.pass_id\n"
            f"JOIN pass_holders ph ON ph.holder_id = p.holder_id\n"
            f"WHERE {window}\n"
            f"GROUP BY ph.skill_level;"
        )
        return RenderedTask(
            question=(
                f"Group the lift_scans with a scanned_date no earlier than {w0} and no later than {w1} by the "
                f"skill_level of the holder of the scanned pass. For each skill level return scans_total, "
                f"denied_scans (scans whose scan_result is anything other than 'ok') and denied_pct, the denied "
                f"scans as a percentage of scans_total rounded to 2 decimal places. Only skill levels with such "
                f"scans appear. The columns, in order: skill_level, scans_total, denied_scans, denied_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                (
                    "s.scan_result != 'ok' THEN 1 ELSE 0 END) / COUNT",
                    "s.scan_result = 'denied_expired' THEN 1 ELSE 0 END) / COUNT",
                ),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        pass_window = f"valid_from BETWEEN '{w0}' AND '{w1}'"
        lesson_window = f"lesson_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH pc AS (\n"
            f"    SELECT holder_id, COUNT(pass_id) AS n_passes FROM lift_passes WHERE {pass_window} "
            f"GROUP BY holder_id\n"
            f"),\n"
            f"lc AS (\n"
            f"    SELECT holder_id, COUNT(lesson_id) AS n_lessons FROM snow_lessons\n"
            f"    WHERE lesson_status = 'held' AND {lesson_window} GROUP BY holder_id\n"
            f")\n"
            f"SELECT ph.holder_ref, COALESCE(pc.n_passes, 0) AS passes_bought, COALESCE(lc.n_lessons, 0) AS lessons_taken\n"
            f"FROM pass_holders ph\n"
            f"LEFT JOIN pc ON pc.holder_id = ph.holder_id\n"
            f"LEFT JOIN lc ON lc.holder_id = ph.holder_id\n"
            f"ORDER BY ph.holder_ref ASC;"
        )
        fanned_out = (
            f"SELECT ph.holder_ref, COUNT(p.pass_id) AS passes_bought, COUNT(l.lesson_id) AS lessons_taken\n"
            f"FROM pass_holders ph\n"
            f"LEFT JOIN lift_passes p ON p.holder_id = ph.holder_id AND p.{pass_window}\n"
            f"LEFT JOIN snow_lessons l ON l.holder_id = ph.holder_id AND l.lesson_status = 'held' "
            f"AND l.{lesson_window}\n"
            f"GROUP BY ph.holder_id, ph.holder_ref\n"
            f"ORDER BY ph.holder_ref ASC;"
        )
        return RenderedTask(
            question=(
                f"For every pass holder, report passes_bought, the number of lift_passes (of any pass_status) with a "
                f"valid_from from {w0} up to and including {w1}, and lessons_taken, the number of snow_lessons held "
                f"(lesson_status = 'held') with a lesson_date in that same period. Count each pass and each lesson "
                f"once; a holder with none shows 0. Columns: holder_ref, passes_bought, lessons_taken, sorted by "
                f"holder_ref ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                (pass_window, _ANY),
                (lesson_window, _ANY),
                ("lesson_status = 'held' AND", _ANY + " AND"),
            )
            + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        top_k = pick_variant((2, 2, 3, 2), v)
        window = f"l.lesson_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH hl AS (\n"
            f"    SELECT ph.skill_level, ph.holder_id, COUNT(l.lesson_id) AS held_lessons\n"
            f"    FROM pass_holders ph\n"
            f"    JOIN snow_lessons l ON l.holder_id = ph.holder_id\n"
            f"    WHERE l.lesson_status = 'held' AND {window}\n"
            f"    GROUP BY ph.skill_level, ph.holder_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT skill_level, holder_id, held_lessons,\n"
            f"           DENSE_RANK() OVER (PARTITION BY skill_level ORDER BY held_lessons DESC) AS level_rank\n"
            f"    FROM hl\n"
            f")\n"
            f"SELECT skill_level, holder_id, held_lessons, level_rank\n"
            f"FROM rk\n"
            f"WHERE level_rank <= {top_k}\n"
            f"ORDER BY skill_level ASC, level_rank ASC, holder_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Within each skill_level, rank pass holders by how many snow_lessons with lesson_status 'held' they "
                f"took from {w0} up to and including {w1}. Rank with DENSE_RANK, so the top "
                f"count is rank 1, holders on equal counts get the same rank, and the next lower count takes the "
                f"very next rank number. Holders without such a lesson are left out. "
                f"Keep level_rank {top_k} or better (level_rank <= {top_k}). Output skill_level, holder_id, "
                f"held_lessons, level_rank, ordered by skill_level, then level_rank, then holder_id, all ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("l.lesson_status = 'held'", _ANY),
                (window, _ANY),
                (f"level_rank <= {top_k}", _ANY),
                ("DENSE_RANK()", "RANK()"),
                ("DENSE_RANK()", "ROW_NUMBER()"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"lesson_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mf AS (\n"
            f"    SELECT substr(lesson_date, 1, 7) AS lesson_month, SUM(fee_eur) AS monthly_fees\n"
            f"    FROM snow_lessons\n"
            f"    WHERE lesson_status = 'held' AND {window}\n"
            f"    GROUP BY substr(lesson_date, 1, 7)\n"
            f")\n"
            f"SELECT lesson_month, monthly_fees,\n"
            f"       monthly_fees - LAG(monthly_fees) OVER (ORDER BY lesson_month) AS change_fees,\n"
            f"       SUM(monthly_fees) OVER (ORDER BY lesson_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) "
            f"AS running_fees\n"
            f"FROM mf\n"
            f"ORDER BY lesson_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Month by month (YYYY-MM of lesson_date), add up the fee_eur of snow_lessons dated between {w0} and "
                f"{w1}, counting both end dates, whose lesson_status is 'held'. Only months with such lessons "
                f"appear. Add change_fees, this month's total less the total of "
                f"the month listed just before it (NULL on the first row), and running_fees, the cumulative total over "
                f"the listed months from the first one through the current one. Columns: lesson_month, monthly_fees, change_fees, running_fees. "
                f"Oldest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("lesson_status = 'held'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"p.valid_from BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH cr AS (\n"
            f"    SELECT ph.home_country, SUM(p.price_eur) AS country_eur\n"
            f"    FROM lift_passes p\n"
            f"    JOIN pass_holders ph ON ph.holder_id = p.holder_id\n"
            f"    WHERE p.pass_status = 'active' AND {window}\n"
            f"    GROUP BY ph.home_country\n"
            f")\n"
            f"SELECT home_country, country_eur, ROUND(100.0 * country_eur / SUM(country_eur) OVER (), 2) "
            f"AS eur_share_pct\n"
            f"FROM cr\n"
            f"ORDER BY country_eur DESC, home_country ASC;"
        )
        return RenderedTask(
            question=(
                f"Credit each pass to the home_country of its holder. Using the lift_passes with a valid_from in the "
                f"period {w0} through {w1} (both ends included) whose pass_status is 'active', give per country: "
                f"home_country, country_eur (the summed price_eur of such passes) and eur_share_pct (the share of country_eur in the "
                f"summed price of all such passes, in percent, rounded to 2 decimal places). Order: largest "
                f"country_eur first, ties by home_country A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("p.pass_status = 'active'", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"l.lesson_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT i.instructor_id, i.instructor_code, COUNT(l.lesson_id) AS held_lessons\n"
            f"FROM ski_instructors i\n"
            f"LEFT JOIN snow_lessons l ON l.instructor_id = i.instructor_id\n"
            f"WHERE l.lesson_status = 'held' AND {window}\n"
            f"GROUP BY i.instructor_id, i.instructor_code\n"
            f"ORDER BY i.instructor_id ASC;"
        )
        gold = (
            f"SELECT i.instructor_id, i.instructor_code, COUNT(l.lesson_id) AS held_lessons\n"
            f"FROM ski_instructors i\n"
            f"LEFT JOIN snow_lessons l ON l.instructor_id = i.instructor_id AND l.lesson_status = 'held' AND {window}\n"
            f"GROUP BY i.instructor_id, i.instructor_code\n"
            f"ORDER BY i.instructor_id ASC;"
        )
        return RenderedTask(
            question=(
                f"This query should list each instructor with held_lessons, counting their snow_lessons "
                f"that have lesson_status 'held' and a lesson_date between {w0} and {w1} inclusive. Instructors who "
                f"taught no such lesson vanish from its output, yet they belong in it with a count of 0. Fix the "
                f"query. Output: "
                f"instructor_id, instructor_code, held_lessons; sort by instructor_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("l.lesson_status = 'held'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"p.valid_from BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT ph.home_country, SUM(p.price_eur) AS total_price_eur, COUNT(s.scan_id) AS scans_logged\n"
            f"FROM pass_holders ph\n"
            f"JOIN lift_passes p ON p.holder_id = ph.holder_id\n"
            f"JOIN lift_scans s ON s.pass_id = p.pass_id\n"
            f"WHERE p.pass_status = 'active' AND {window}\n"
            f"GROUP BY ph.home_country\n"
            f"ORDER BY ph.home_country ASC;"
        )
        gold = (
            f"WITH sc AS (\n"
            f"    SELECT pass_id, COUNT(*) AS n_scans FROM lift_scans GROUP BY pass_id\n"
            f")\n"
            f"SELECT ph.home_country, SUM(p.price_eur) AS total_price_eur, COALESCE(SUM(sc.n_scans), 0) AS scans_logged\n"
            f"FROM pass_holders ph\n"
            f"JOIN lift_passes p ON p.holder_id = ph.holder_id\n"
            f"LEFT JOIN sc ON sc.pass_id = p.pass_id\n"
            f"WHERE p.pass_status = 'active' AND {window}\n"
            f"GROUP BY ph.home_country\n"
            f"ORDER BY ph.home_country ASC;"
        )
        return RenderedTask(
            question=(
                f"This query double counts. Per home_country, over the passes with a valid_from from {w0} up to and "
                f"including {w1} and a pass_status of 'active', total_price_eur must add each pass's price_eur once, "
                f"however many lift_scans it has; a pass that was never scanned still counts. scans_logged must "
                f"count the lift_scans of those passes, whatever their scan_result. List only countries that have "
                f"such passes. Fix it. Columns: home_country, total_price_eur, scans_logged; order by home_country "
                f"A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("p.pass_status = 'active'", _ANY), (window, _ANY), ("LEFT JOIN sc", "JOIN sc")),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V3_SKI_WINDOWS, v)
        window = f"l.lesson_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT i.discipline, COUNT(*) AS rated_count, ROUND(AVG(l.rating), 2) AS mean_rating\n"
            f"FROM ski_instructors i\n"
            f"JOIN snow_lessons l ON l.instructor_id = i.instructor_id\n"
            f"WHERE {window}\n"
            f"GROUP BY i.discipline\n"
            f"ORDER BY i.discipline ASC;"
        )
        gold = (
            f"SELECT i.discipline, COUNT(l.rating) AS rated_count, ROUND(AVG(l.rating), 2) AS mean_rating\n"
            f"FROM ski_instructors i\n"
            f"JOIN snow_lessons l ON l.instructor_id = i.instructor_id\n"
            f"WHERE {window}\n"
            f"GROUP BY i.discipline\n"
            f"ORDER BY i.discipline ASC;"
        )
        return RenderedTask(
            question=(
                f"Per instructor discipline, over snow_lessons of any lesson_status with a lesson_date no earlier "
                f"than {w0} and no later than {w1}, rated_count should count only the lessons that have a rating, "
                f"while mean_rating stays the average recorded rating rounded to 2 decimal places. Every "
                f"discipline that has at least one such lesson stays in the output, with an empty mean when no lesson "
                f"has a rating; a discipline without any such lesson stays out. Fix the query. Output: discipline, rated_count, mean_rating; order by discipline ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND l.rating IS NOT NULL")),
        )

    return [
        TaskSpec(
            "m1_type_rides",
            "moderate",
            "join_having",
            True,
            "Keep only ok scans before grouping by lift_type; filter groups with HAVING.",
            m1,
        ),
        TaskSpec(
            "m2_pass_valid_days",
            "moderate",
            "date_arithmetic",
            False,
            "Average a julianday difference plus one and the price divided by it; skip refunded passes.",
            m2,
        ),
        TaskSpec(
            "m3_discipline_ratings",
            "moderate",
            "filter_agg",
            False,
            "COUNT(l.rating) skips lessons without a rating; filter on the lesson kind.",
            m3,
        ),
        TaskSpec(
            "h1_holder_spend_left",
            "hard",
            "left_join_coalesce",
            True,
            "Keep the lesson filters in the LEFT JOIN ON clause and COALESCE the sum.",
            h1,
        ),
        TaskSpec(
            "h2_lifts_no_weather_closure",
            "hard",
            "left_join_antijoin",
            False,
            "Anti-join lifts against wind or avalanche closures with the date range in ON.",
            h2,
        ),
        TaskSpec(
            "h3_level_denied_pct",
            "hard",
            "conditional_agg",
            False,
            "Compute 100.0 * denied_scans / scans_total per holder skill_level.",
            h3,
        ),
        TaskSpec(
            "h4_holder_passes_lessons",
            "hard",
            "preagg_fanout",
            True,
            "Count passes and lessons per holder separately, then LEFT JOIN.",
            h4,
        ),
        TaskSpec(
            "x1_level_lesson_rank",
            "extra_hard",
            "window_cte",
            True,
            "Count held lessons per holder first, then DENSE_RANK within skill_level.",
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
            "x3_country_pass_share",
            "extra_hard",
            "share_of_total",
            True,
            "Sum active pass prices per holder country; divide by SUM() OVER ().",
            x3,
        ),
        TaskSpec(
            "b1_instructor_held_left_where",
            "bug_repair",
            "bug_left_join_where",
            True,
            "Move the lesson filters from WHERE into the LEFT JOIN ON.",
            b1,
        ),
        TaskSpec(
            "b2_price_scans_fanout",
            "bug_repair",
            "bug_fanout",
            True,
            "Count scans per pass_id, then LEFT JOIN it to lift_passes.",
            b2,
        ),
        TaskSpec(
            "b3_rating_null_count",
            "bug_repair",
            "bug_null_count",
            True,
            "Use COUNT(l.rating) instead of COUNT(*).",
            b3,
        ),
    ]


FRESH_DOMAINS_V3: tuple[DomainSchema, ...] = (
    DomainSchema(
        domain="observatory_time",
        split="fresh",
        description="Observatory telescopes, astronomers, observing proposals, observing nights, exposures, fault reports and archive downloads.",
        tables=(
            "telescopes",
            "astronomers",
            "proposals",
            "observing_nights",
            "exposures",
            "fault_reports",
            "archive_downloads",
        ),
        ddl=_OBS_DDL,
        generate_inserts=_obs_inserts,
        tasks=tuple(_obs_tasks()),
    ),
    DomainSchema(
        domain="ski_resort",
        split="fresh",
        description="Ski resort lifts, pass holders, lift passes, lift scans, ski instructors, snow lessons and lift closures.",
        tables=(
            "lifts",
            "pass_holders",
            "lift_passes",
            "lift_scans",
            "ski_instructors",
            "snow_lessons",
            "lift_closures",
        ),
        ddl=_SKI_DDL,
        generate_inserts=_ski_inserts,
        tasks=tuple(_ski_tasks()),
    ),
)
