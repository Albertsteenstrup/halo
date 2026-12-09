"""Second fresh DualDB-SQL set: domains blood_service and apiary_coop, kept out of every other split.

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

# Date strings that no training, held-out or first fresh question uses.
V2_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-02-19", "2025-01-08"),
    ("2024-05-27", "2025-04-16"),
    ("2024-08-14", "2025-07-02"),
    ("2025-01-13", "2025-11-21"),
)

V2_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-03-04", "2024-08-26"),
    ("2024-09-23", "2025-02-14"),
    ("2025-03-17", "2025-08-08"),
    ("2025-06-02", "2025-11-07"),
)

# Both domains hold data up to this day; nothing is issued, returned, ended or sold after it.
_LAST_DAY = "2025-12-05"

# Replaces a predicate to drop it from a trap query.
_ANY = "1 = 1"


def _swaps(sql: str, *pairs: tuple[str, str]) -> tuple[str, ...]:
    """One trap query per (old, new) pair: `sql` with every `old` replaced by `new`."""
    for old, _ in pairs:
        if old not in sql:
            raise ValueError(f"trap text {old!r} is not in the query")
    return tuple(sql.replace(old, new) for old, new in pairs)


# =============================================================================
# BLOOD SERVICE
# =============================================================================

_BLOOD_DDL = """CREATE TABLE collection_sites (
    site_id INTEGER PRIMARY KEY,
    site_code TEXT NOT NULL,
    county TEXT NOT NULL,
    is_mobile INTEGER NOT NULL
);

CREATE TABLE donors (
    donor_id INTEGER PRIMARY KEY,
    donor_ref TEXT NOT NULL,
    blood_group TEXT NOT NULL,
    birth_year INTEGER NOT NULL,
    enrolled_date TEXT NOT NULL
);

CREATE TABLE donations (
    donation_id INTEGER PRIMARY KEY,
    donor_id INTEGER NOT NULL REFERENCES donors(donor_id),
    site_id INTEGER NOT NULL REFERENCES collection_sites(site_id),
    drawn_date TEXT NOT NULL,
    volume_ml INTEGER NOT NULL,
    haemoglobin_g_dl REAL,
    draw_outcome TEXT NOT NULL
);

CREATE TABLE blood_units (
    unit_id INTEGER PRIMARY KEY,
    donation_id INTEGER NOT NULL REFERENCES donations(donation_id),
    component TEXT NOT NULL,
    expiry_date TEXT NOT NULL,
    unit_status TEXT NOT NULL
);

CREATE TABLE screening_tests (
    test_id INTEGER PRIMARY KEY,
    donation_id INTEGER NOT NULL REFERENCES donations(donation_id),
    marker TEXT NOT NULL,
    tested_date TEXT NOT NULL,
    signal_ratio REAL,
    result TEXT NOT NULL
);

CREATE TABLE hospitals (
    hospital_id INTEGER PRIMARY KEY,
    hospital_code TEXT NOT NULL,
    region TEXT NOT NULL,
    trauma_level INTEGER NOT NULL
);

CREATE TABLE unit_issues (
    issue_id INTEGER PRIMARY KEY,
    unit_id INTEGER NOT NULL REFERENCES blood_units(unit_id),
    hospital_id INTEGER NOT NULL REFERENCES hospitals(hospital_id),
    issued_date TEXT NOT NULL,
    priority TEXT NOT NULL,
    returned_date TEXT
);"""

_BLOOD_GROUPS = ("O+", "O-", "A+", "A-", "B+", "AB+")
_MARKERS = ("HBV", "HCV", "HIV", "syphilis")
_SHELF_DAYS = {"red_cells": 42, "plasma": 365, "platelets": 5}
# Per site: share of draws, odds of a stopped draw, odds of a short draw. Kelridge staff often end a slow draw early,
# and sooner than other sites, so Kelridge collects many donations of less volume; the Tolvern bus often has to stop
# a draw.
_SITE_DRAWS = {1: (22, 0.10, 0.15), 2: (19, 0.10, 0.15), 3: (24, 0.10, 0.45), 4: (21, 0.10, 0.45), 5: (14, 0.35, 0.15)}


def _blood_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 3101)
    site_rows = [
        (1, f"CS-AB{seed % 7}", "Ashby", 0),
        (2, f"CS-AW{seed % 7}", "Ashby", 1),
        (3, f"CS-KR{seed % 7}", "Kelridge", 0),
        (4, f"CS-KM{seed % 7}", "Kelridge", 1),
        (5, f"CS-TV{seed % 7}", "Tolvern", 1),
        (6, f"CS-NM{seed % 7}", "Northmoor", 1),
    ]
    # Donors 17 and 18 never give blood.
    donor_rows = [
        (did, f"DN{seed % 13:02d}-{did:04d}", rng.choice(_BLOOD_GROUPS), rng.randint(1958, 2005),
         rand_date(rng, "2015-01-01", "2023-12-31"))
        for did in range(1, 19)
    ]
    # Hospital 7 never receives a unit.
    hospital_rows = [
        (hid, f"HSP-{hid:02d}-{seed % 9}", ("North", "Coast", "Central")[(hid - 1) % 3], rng.randint(1, 3))
        for hid in range(1, 8)
    ]

    donation_rows = []
    unit_rows = []
    test_rows = []
    issue_rows = []

    def add_unit(donation_id: int, component: str, drawn: str) -> None:
        uid = len(unit_rows) + 1
        shelf = _SHELF_DAYS[component]
        expiry = add_days(drawn, shelf)
        issued = add_days(drawn, rng.randint(1, min(shelf - 1, 30)))
        if rng.random() < 0.6 and issued <= _LAST_DAY:
            # A returned unit came back to the blood service unused.
            returned = add_days(issued, rng.randint(1, 4)) if rng.random() < 0.2 else None
            if returned is not None and returned > _LAST_DAY:
                returned = None
            status = "issued" if returned is None else "returned"
            priority = rng.choice(("routine", "routine", "urgent", "emergency"))
            issue_rows.append((len(issue_rows) + 1, uid, rng.randint(1, 6), issued, priority, returned))
        elif expiry > _LAST_DAY:
            status = "in_stock"
        else:
            status = rng.choice(("expired", "expired", "discarded"))
        unit_rows.append((uid, donation_id, component, expiry, status))

    def add_test(donation_id: int, marker: str, drawn: str) -> None:
        roll = rng.random()
        if roll < 0.07:
            result, ratio = "reactive", round(rng.uniform(1.2, 9.0), 2)
        elif roll < 0.16:
            result, ratio = "invalid", None
        else:
            result = "negative"
            ratio = None if rng.random() < 0.2 else round(rng.uniform(0.05, 0.95), 2)
        test_rows.append((len(test_rows) + 1, donation_id, marker, add_days(drawn, rng.randint(0, 3)), ratio, result))

    def add_donation(donor_id: int, site_id: int, drawn: str, outcome: str) -> None:
        dnid = len(donation_rows) + 1
        if outcome == "complete":
            volume = rng.choice((450, 460, 470))
            components = ["red_cells", "plasma"] + (["platelets"] if rng.random() < 0.4 else [])
        elif outcome == "short_draw":
            # Kelridge (sites 3 and 4) stops a short draw under 300 ml.
            volume = rng.randrange(200, 300 if site_id in (3, 4) else 400, 10)
            # A bag under 250 ml is too light to process into a unit.
            components = ["plasma"] if volume >= 250 else []
        else:
            # A stopped draw yields no unit, but its pilot sample is still screened.
            volume = rng.randrange(30, 160, 10)
            components = []
        # The Tolvern bus (site 5) has no haemoglobin meter.
        hb = None if site_id == 5 or rng.random() < 0.2 else round(rng.uniform(12.1, 17.4), 1)
        donation_rows.append((dnid, donor_id, site_id, drawn, volume, hb, outcome))
        for component in components:
            add_unit(dnid, component, drawn)
        for marker in rng.sample(_MARKERS, rng.randint(1, 2) if outcome == "stopped" else rng.randint(2, 4)):
            add_test(dnid, marker, drawn)

    sites = tuple(_SITE_DRAWS)
    weights = tuple(share for share, _, _ in _SITE_DRAWS.values())
    for did in range(1, 17):
        for _ in range(rng.randint(4, 8)):
            site = rng.choices(sites, weights=weights)[0]
            _, stop_odds, short_odds = _SITE_DRAWS[site]
            roll = rng.random()
            outcome = "stopped" if roll < stop_odds else ("short_draw" if roll < stop_odds + short_odds else "complete")
            add_donation(did, site, rand_date(rng, "2024-01-05", "2025-11-28"), outcome)
    # Site 6, the Northmoor bus, was retired on 2024-02-10, before every question's date range: a site-level
    # LEFT JOIN meets its donations but never counts one.
    for _ in range(3):
        add_donation(rng.randint(1, 16), 6, rand_date(rng, "2024-01-05", "2024-02-10"), "complete")

    return join_inserts([
        make_inserts("collection_sites", ["site_id", "site_code", "county", "is_mobile"], site_rows),
        make_inserts("donors", ["donor_id", "donor_ref", "blood_group", "birth_year", "enrolled_date"], donor_rows),
        make_inserts("donations", ["donation_id", "donor_id", "site_id", "drawn_date", "volume_ml", "haemoglobin_g_dl", "draw_outcome"], donation_rows),
        make_inserts("blood_units", ["unit_id", "donation_id", "component", "expiry_date", "unit_status"], unit_rows),
        make_inserts("screening_tests", ["test_id", "donation_id", "marker", "tested_date", "signal_ratio", "result"], test_rows),
        make_inserts("hospitals", ["hospital_id", "hospital_code", "region", "trauma_level"], hospital_rows),
        make_inserts("unit_issues", ["issue_id", "unit_id", "hospital_id", "issued_date", "priority", "returned_date"], issue_rows),
    ])


def _blood_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        min_donations = pick_variant((5, 6, 5, 6), v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT cs.county, COUNT(d.donation_id) AS donation_count, SUM(d.volume_ml) AS total_volume_ml\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"WHERE d.draw_outcome != 'stopped' AND {window}\n"
            f"GROUP BY cs.county\n"
            f"HAVING COUNT(d.donation_id) >= {min_donations}\n"
            f"ORDER BY total_volume_ml DESC, cs.county ASC;"
        )
        threshold_on_all_draws = (
            f"SELECT cs.county, SUM(CASE WHEN d.draw_outcome != 'stopped' THEN 1 ELSE 0 END) AS n,\n"
            f"       SUM(CASE WHEN d.draw_outcome != 'stopped' THEN d.volume_ml ELSE 0 END) AS ml\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"WHERE {window}\n"
            f"GROUP BY cs.county\n"
            f"HAVING COUNT(*) >= {min_donations}\n"
            f"ORDER BY ml DESC, cs.county ASC;"
        )
        return RenderedTask(
            question=(
                f"Leave out every donation whose draw_outcome is 'stopped'. Which counties, taking the county of the "
                f"collection site where each donation was drawn, have at least {min_donations} of the remaining "
                f"donations with a drawn_date on or after {w0} and on or before {w1}? Report county, donation_count and "
                f"total_volume_ml (the summed volume_ml of those donations), in that order. The county with the largest "
                f"total_volume_ml comes first; equal totals are settled alphabetically by county."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.draw_outcome != 'stopped'", _ANY),
                (window, _ANY),
                (f"COUNT(d.donation_id) >= {min_donations}", _ANY),
                ("ORDER BY total_volume_ml DESC", "ORDER BY donation_count DESC"),
            ) + (threshold_on_all_draws,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"ui.issued_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT u.component, COUNT(ui.issue_id) AS issued_units,\n"
            f"       ROUND(AVG(julianday(ui.issued_date) - julianday(d.drawn_date)), 1) AS avg_age_days,\n"
            f"       ROUND(AVG(julianday(u.expiry_date) - julianday(ui.issued_date)), 1) AS avg_days_to_expiry\n"
            f"FROM unit_issues ui\n"
            f"JOIN blood_units u ON u.unit_id = ui.unit_id\n"
            f"JOIN donations d ON d.donation_id = u.donation_id\n"
            f"WHERE ui.returned_date IS NULL AND {window}\n"
            f"GROUP BY u.component;"
        )
        return RenderedTask(
            question=(
                f"A unit's age at issue is julianday(issued_date) minus julianday(drawn_date) of the donation it came "
                f"from, and its days to expiry is julianday(expiry_date) minus julianday(issued_date). Take the "
                f"unit_issues with an issued_date from {w0} up to and including {w1} that were never sent back "
                f"(returned_date is NULL). For each component, report how many there are (issued_units), the mean age "
                f"at issue (avg_age_days) and the mean days to expiry (avg_days_to_expiry), both means rounded to 1 "
                f"decimal place. Output columns: component, issued_units, avg_age_days, avg_days_to_expiry."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("ui.returned_date IS NULL", _ANY), (window, _ANY)),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"st.tested_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT st.marker, COUNT(st.test_id) AS test_count, COUNT(st.signal_ratio) AS ratio_readings,\n"
            f"       ROUND(AVG(st.signal_ratio), 3) AS avg_ratio\n"
            f"FROM screening_tests st\n"
            f"JOIN donations d ON d.donation_id = st.donation_id\n"
            f"JOIN collection_sites cs ON cs.site_id = d.site_id\n"
            f"WHERE cs.is_mobile = 0 AND st.result != 'invalid' AND {window}\n"
            f"GROUP BY st.marker;"
        )
        return RenderedTask(
            question=(
                f"Per marker, summarise the screening_tests with a tested_date between {w0} and {w1} (both days "
                f"included) whose sample comes from a donation drawn at a fixed site (is_mobile = 0), skipping tests "
                f"whose result is 'invalid'. Give test_count, ratio_readings (how many of those tests have a "
                f"signal_ratio) and avg_ratio (their mean signal_ratio, rounded to 3 decimal places). Columns in "
                f"order: marker, test_count, ratio_readings, avg_ratio."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                ("cs.is_mobile = 0", _ANY),
                ("st.result != 'invalid'", _ANY),
                (window, _ANY),
                ("COUNT(st.signal_ratio)", "COUNT(*)"),
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT dn.donor_id, dn.donor_ref, ROUND(COALESCE(SUM(d.volume_ml), 0) / 1000.0, 2) AS litres_given\n"
            f"FROM donors dn\n"
            f"LEFT JOIN donations d ON d.donor_id = dn.donor_id AND d.draw_outcome != 'stopped' AND {window}\n"
            f"GROUP BY dn.donor_id, dn.donor_ref\n"
            f"ORDER BY litres_given DESC, dn.donor_id ASC;"
        )
        return RenderedTask(
            question=(
                f"List all donors, including those who gave nothing, with litres_given: the volume_ml of their "
                f"donations drawn in the period {w0} through {w1} (both ends included) whose draw_outcome is not "
                f"'stopped', added up, divided by 1000.0 and rounded to 2 decimal places, or 0 when there is no such "
                f"donation. Return donor_id, donor_ref, litres_given. Sort on litres_given from high to low, and on "
                f"donor_id from low to high when two donors are equal."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.draw_outcome != 'stopped'", _ANY),
                (window, _ANY),
                ("dn.donor_id AND d.draw_outcome", "dn.donor_id\nWHERE d.draw_outcome"),
                ("/ 1000.0", "/ 1000"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V2_SHORT_WINDOWS, v)
        window = f"ui.issued_date BETWEEN '{s0}' AND '{s1}'"
        gold = (
            f"SELECT h.hospital_id, h.hospital_code, h.region\n"
            f"FROM hospitals h\n"
            f"LEFT JOIN unit_issues ui ON ui.hospital_id = h.hospital_id AND ui.priority = 'emergency' AND {window}\n"
            f"WHERE ui.issue_id IS NULL;"
        )
        return RenderedTask(
            question=(
                f"Which hospitals have no unit_issues row with priority 'emergency' and an issued_date from {s0} to "
                f"{s1}, both days counted? A unit that was later returned still counts as issued. Output hospital_id, "
                f"hospital_code and region."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("ui.priority = 'emergency'", _ANY), (window, _ANY)),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"st.tested_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT dn.blood_group, COUNT(st.test_id) AS tests_done,\n"
            f"       SUM(CASE WHEN st.result IN ('reactive', 'invalid') THEN 1 ELSE 0 END) AS flagged_tests,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN st.result IN ('reactive', 'invalid') THEN 1 ELSE 0 END) "
            f"/ COUNT(st.test_id), 2) AS flagged_pct\n"
            f"FROM screening_tests st\n"
            f"JOIN donations d ON d.donation_id = st.donation_id\n"
            f"JOIN donors dn ON dn.donor_id = d.donor_id\n"
            f"WHERE {window}\n"
            f"GROUP BY dn.blood_group;"
        )
        return RenderedTask(
            question=(
                f"Group the screening_tests with a tested_date no earlier than {w0} and no later than {w1} by the "
                f"blood_group of the donor who gave the sample. For each blood group return tests_done, flagged_tests "
                f"(tests whose result is 'reactive' or 'invalid') and flagged_pct, the flagged tests as a percentage "
                f"of tests_done rounded to 2 decimal places. Only blood groups with such tests appear. The columns, in "
                f"order: blood_group, tests_done, flagged_tests, flagged_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(
                gold,
                (window, _ANY),
                ("IN ('reactive', 'invalid')", "= 'reactive'"),
                ("100.0 *", "100 *"),
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"drawn_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH win AS (\n"
            f"    SELECT donation_id, site_id FROM donations WHERE {window}\n"
            f"),\n"
            f"uc AS (\n"
            f"    SELECT w.site_id, COUNT(u.unit_id) AS n_units\n"
            f"    FROM win w\n"
            f"    JOIN blood_units u ON u.donation_id = w.donation_id\n"
            f"    GROUP BY w.site_id\n"
            f"),\n"
            f"tc AS (\n"
            f"    SELECT w.site_id, COUNT(st.test_id) AS n_tests\n"
            f"    FROM win w\n"
            f"    JOIN screening_tests st ON st.donation_id = w.donation_id\n"
            f"    GROUP BY w.site_id\n"
            f")\n"
            f"SELECT cs.site_code, COALESCE(uc.n_units, 0) AS units_made, COALESCE(tc.n_tests, 0) AS tests_logged\n"
            f"FROM collection_sites cs\n"
            f"LEFT JOIN uc ON uc.site_id = cs.site_id\n"
            f"LEFT JOIN tc ON tc.site_id = cs.site_id\n"
            f"ORDER BY cs.site_code ASC;"
        )
        fanned_out = (
            f"SELECT cs.site_code, COUNT(u.unit_id) AS units_made, COUNT(st.test_id) AS tests_logged\n"
            f"FROM collection_sites cs\n"
            f"LEFT JOIN donations d ON d.site_id = cs.site_id AND d.{window}\n"
            f"LEFT JOIN blood_units u ON u.donation_id = d.donation_id\n"
            f"LEFT JOIN screening_tests st ON st.donation_id = d.donation_id\n"
            f"GROUP BY cs.site_id, cs.site_code\n"
            f"ORDER BY cs.site_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For every collection site, report units_made, the number of blood_units that came from its "
                f"donations drawn on or after {w0} and on or before {w1}, and tests_logged, the number of "
                f"screening_tests run on those same donations whatever their tested_date. Count each unit and each "
                f"test once; a site with none shows 0. Columns: site_code, units_made, tests_logged, sorted by "
                f"site_code ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY)) + (fanned_out,),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        top_k = pick_variant((2, 2, 3, 2), v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH dc AS (\n"
            f"    SELECT dn.blood_group, dn.donor_id, COUNT(d.donation_id) AS complete_donations\n"
            f"    FROM donors dn\n"
            f"    JOIN donations d ON d.donor_id = dn.donor_id\n"
            f"    WHERE d.draw_outcome = 'complete' AND {window}\n"
            f"    GROUP BY dn.blood_group, dn.donor_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT blood_group, donor_id, complete_donations,\n"
            f"           DENSE_RANK() OVER (PARTITION BY blood_group ORDER BY complete_donations DESC) AS group_rank\n"
            f"    FROM dc\n"
            f")\n"
            f"SELECT blood_group, donor_id, complete_donations, group_rank\n"
            f"FROM rk\n"
            f"WHERE group_rank <= {top_k}\n"
            f"ORDER BY blood_group ASC, group_rank ASC, donor_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Within each blood_group, rank donors by how many donations with draw_outcome 'complete' they gave "
                f"from {w0} up to and including {w1}. Use DENSE_RANK: the highest count gets rank 1, tied donors share "
                f"a rank and no rank number is skipped. Donors without such a donation are left out. Keep group_rank "
                f"{top_k} or better (group_rank <= {top_k}). Output blood_group, donor_id, complete_donations, "
                f"group_rank, ordered by blood_group, then group_rank, then donor_id, all ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("d.draw_outcome = 'complete'", _ANY),
                (window, _ANY),
                (f"group_rank <= {top_k}", _ANY),
                ("DENSE_RANK()", "RANK()"),
                ("DENSE_RANK()", "ROW_NUMBER()"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"drawn_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mv AS (\n"
            f"    SELECT substr(drawn_date, 1, 7) AS drawn_month, SUM(volume_ml) AS monthly_ml\n"
            f"    FROM donations\n"
            f"    WHERE draw_outcome != 'stopped' AND {window}\n"
            f"    GROUP BY substr(drawn_date, 1, 7)\n"
            f")\n"
            f"SELECT drawn_month, monthly_ml,\n"
            f"       monthly_ml - LAG(monthly_ml) OVER (ORDER BY drawn_month) AS change_ml,\n"
            f"       SUM(monthly_ml) OVER (ORDER BY drawn_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_ml\n"
            f"FROM mv\n"
            f"ORDER BY drawn_month ASC;"
        )
        return RenderedTask(
            question=(
                f"Month by month (YYYY-MM of drawn_date), add up the volume_ml of donations drawn between {w0} and "
                f"{w1}, counting both end dates, whose draw_outcome is not 'stopped'. Only months with such donations "
                f"appear. Beside each month's total give change_ml, that total minus the total of the previous listed "
                f"month (NULL for the first month), and running_ml, the sum of the monthly totals from the first month "
                f"up to this one. Columns: drawn_month, monthly_ml, change_ml, running_ml. Oldest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("draw_outcome != 'stopped'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"ui.issued_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH ru AS (\n"
            f"    SELECT h.region, COUNT(ui.issue_id) AS region_units\n"
            f"    FROM unit_issues ui\n"
            f"    JOIN hospitals h ON h.hospital_id = ui.hospital_id\n"
            f"    WHERE ui.returned_date IS NULL AND {window}\n"
            f"    GROUP BY h.region\n"
            f")\n"
            f"SELECT region, region_units, ROUND(100.0 * region_units / SUM(region_units) OVER (), 2) AS unit_share_pct\n"
            f"FROM ru\n"
            f"ORDER BY region_units DESC, region ASC;"
        )
        return RenderedTask(
            question=(
                f"Credit each issued unit to the region of the hospital that received it. Using the unit_issues dated "
                f"(issued_date) in the period {w0} through {w1} (both ends included) that were not returned "
                f"(returned_date IS NULL), give per region: region, region_units (the number of such issues) and "
                f"unit_share_pct (region_units as a percentage of the total over all regions, rounded to 2 decimal "
                f"places). Order: largest region_units first, ties by region A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("ui.returned_date IS NULL", _ANY), (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT cs.site_id, cs.site_code, COUNT(d.donation_id) AS complete_draws\n"
            f"FROM collection_sites cs\n"
            f"LEFT JOIN donations d ON d.site_id = cs.site_id\n"
            f"WHERE d.draw_outcome = 'complete' AND {window}\n"
            f"GROUP BY cs.site_id, cs.site_code\n"
            f"ORDER BY cs.site_id ASC;"
        )
        gold = (
            f"SELECT cs.site_id, cs.site_code, COUNT(d.donation_id) AS complete_draws\n"
            f"FROM collection_sites cs\n"
            f"LEFT JOIN donations d ON d.site_id = cs.site_id AND d.draw_outcome = 'complete' AND {window}\n"
            f"GROUP BY cs.site_id, cs.site_code\n"
            f"ORDER BY cs.site_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below is meant to show every collection site with complete_draws, the number of its "
                f"donations with draw_outcome 'complete' and a drawn_date between {w0} and {w1} inclusive. It loses the "
                f"sites that had no such donation, which must appear with 0. Correct it. Columns: site_id, site_code, "
                f"complete_draws; sort by site_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("d.draw_outcome = 'complete'", _ANY), (window, _ANY)),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT cs.county, SUM(d.volume_ml) AS total_volume_ml, COUNT(u.unit_id) AS units_made\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"JOIN blood_units u ON u.donation_id = d.donation_id\n"
            f"WHERE d.draw_outcome != 'stopped' AND {window}\n"
            f"GROUP BY cs.county\n"
            f"ORDER BY cs.county ASC;"
        )
        gold = (
            f"WITH uc AS (\n"
            f"    SELECT donation_id, COUNT(*) AS n_units FROM blood_units GROUP BY donation_id\n"
            f")\n"
            f"SELECT cs.county, SUM(d.volume_ml) AS total_volume_ml, COALESCE(SUM(uc.n_units), 0) AS units_made\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"LEFT JOIN uc ON uc.donation_id = d.donation_id\n"
            f"WHERE d.draw_outcome != 'stopped' AND {window}\n"
            f"GROUP BY cs.county\n"
            f"ORDER BY cs.county ASC;"
        )
        return RenderedTask(
            question=(
                f"This query double counts. Per county, over the donations drawn from {w0} up to and including {w1} "
                f"with a draw_outcome other than 'stopped', total_volume_ml must add each donation's volume_ml once, "
                f"however many blood_units it was split into; a donation that yielded no unit still counts. units_made "
                f"must count the blood_units made from those donations. List only counties that have such donations. "
                f"Fix it. "
                f"Columns: county, total_volume_ml, units_made; order by county A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, ("d.draw_outcome != 'stopped'", _ANY), (window, _ANY), ("LEFT JOIN uc", "JOIN uc")
            ),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"d.drawn_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT cs.site_code, COUNT(*) AS hb_tested, ROUND(AVG(d.haemoglobin_g_dl), 1) AS mean_hb\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"WHERE {window}\n"
            f"GROUP BY cs.site_code\n"
            f"ORDER BY cs.site_code ASC;"
        )
        gold = (
            f"SELECT cs.site_code, COUNT(d.haemoglobin_g_dl) AS hb_tested, ROUND(AVG(d.haemoglobin_g_dl), 1) AS mean_hb\n"
            f"FROM collection_sites cs\n"
            f"JOIN donations d ON d.site_id = cs.site_id\n"
            f"WHERE {window}\n"
            f"GROUP BY cs.site_code\n"
            f"ORDER BY cs.site_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Per collection site, over donations of any draw_outcome with a drawn_date no earlier than {w0} and no "
                f"later than {w1}, hb_tested should count only the donations that have a haemoglobin_g_dl value, while "
                f"mean_hb stays the average recorded haemoglobin_g_dl rounded to 1 decimal place. A site with such "
                f"donations is listed even if none has a value; a site without any is not listed. Repair the query. "
                f"Columns: site_code, hb_tested, mean_hb; order by site_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND d.haemoglobin_g_dl IS NOT NULL")
            ),
        )

    return [
        TaskSpec("m1_county_volume", "moderate", "join_having", True, "Drop stopped draws before grouping by county; filter groups with HAVING.", m1),
        TaskSpec("m2_issue_age_expiry", "moderate", "date_arithmetic", False, "Join issue -> unit -> donation and average two julianday differences; skip returned units.", m2),
        TaskSpec("m3_marker_ratio_readings", "moderate", "filter_agg", False, "COUNT(st.signal_ratio) skips tests without a ratio; filter on the site's is_mobile.", m3),
        TaskSpec("h1_donor_litres_left", "hard", "left_join_coalesce", True, "Keep the donation filters in the LEFT JOIN ON clause and COALESCE the sum before dividing.", h1),
        TaskSpec("h2_no_emergency_hospitals", "hard", "left_join_antijoin", False, "Anti-join hospitals against emergency issues with the date range in ON.", h2),
        TaskSpec("h3_group_flagged_pct", "hard", "conditional_agg", False, "Compute 100.0 * flagged_tests / tests_done per donor blood_group.", h3),
        TaskSpec("h4_site_units_tests", "hard", "preagg_fanout", True, "Count units and tests per site separately over the windowed donations, then LEFT JOIN.", h4),
        TaskSpec("x1_group_donor_rank", "extra_hard", "window_cte", True, "Count complete donations per donor first, then DENSE_RANK within blood_group.", x1),
        TaskSpec("x2_monthly_volume_change", "extra_hard", "window_lag_running", True, "Group by YYYY-MM, then subtract LAG and take a running SUM.", x2),
        TaskSpec("x3_region_issue_share", "extra_hard", "share_of_total", True, "Count kept issues per region; divide by SUM() OVER ().", x3),
        TaskSpec("b1_site_draws_left_where", "bug_repair", "bug_left_join_where", True, "Move the donation filters from WHERE into the LEFT JOIN ON.", b1),
        TaskSpec("b2_volume_units_fanout", "bug_repair", "bug_fanout", True, "Count units per donation_id, then LEFT JOIN it to donations.", b2),
        TaskSpec("b3_hb_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(d.haemoglobin_g_dl) instead of COUNT(*).", b3),
    ]


# =============================================================================
# APIARY COOPERATIVE
# =============================================================================

_APIARY_DDL = """CREATE TABLE apiaries (
    apiary_id INTEGER PRIMARY KEY,
    apiary_code TEXT NOT NULL,
    landscape TEXT NOT NULL,
    altitude_m INTEGER NOT NULL
);

CREATE TABLE beekeepers (
    keeper_id INTEGER PRIMARY KEY,
    member_no TEXT NOT NULL,
    membership_tier TEXT NOT NULL,
    joined_year INTEGER NOT NULL
);

CREATE TABLE hives (
    hive_id INTEGER PRIMARY KEY,
    apiary_id INTEGER NOT NULL REFERENCES apiaries(apiary_id),
    keeper_id INTEGER NOT NULL REFERENCES beekeepers(keeper_id),
    hive_tag TEXT NOT NULL,
    bee_race TEXT NOT NULL,
    installed_date TEXT NOT NULL
);

CREATE TABLE hive_inspections (
    inspection_id INTEGER PRIMARY KEY,
    hive_id INTEGER NOT NULL REFERENCES hives(hive_id),
    inspected_date TEXT NOT NULL,
    brood_frames INTEGER NOT NULL,
    mite_count INTEGER,
    temperament TEXT NOT NULL,
    queen_seen INTEGER NOT NULL
);

CREATE TABLE honey_harvests (
    harvest_id INTEGER PRIMARY KEY,
    hive_id INTEGER NOT NULL REFERENCES hives(hive_id),
    harvest_date TEXT NOT NULL,
    supers_taken INTEGER NOT NULL,
    net_kg REAL NOT NULL,
    moisture_pct REAL,
    honey_grade TEXT NOT NULL
);

CREATE TABLE mite_treatments (
    treatment_id INTEGER PRIMARY KEY,
    hive_id INTEGER NOT NULL REFERENCES hives(hive_id),
    product TEXT NOT NULL,
    started_date TEXT NOT NULL,
    ended_date TEXT,
    cost_eur REAL NOT NULL
);

CREATE TABLE jar_sales (
    sale_id INTEGER PRIMARY KEY,
    harvest_id INTEGER NOT NULL REFERENCES honey_harvests(harvest_id),
    sold_date TEXT NOT NULL,
    jars INTEGER NOT NULL,
    price_per_jar REAL NOT NULL,
    channel TEXT NOT NULL
);"""

_BEE_RACES = ("carnica", "buckfast", "ligustica", "mellifera")
# The apiary of hives 1-15: the urban apiary (3) holds hive 3 only, beside hive 16.
_HIVE_APIARY = (1, 2, 3, 4, 5, 1, 2, 5, 4, 5, 1, 2, 5, 4, 2)
# Price of one dose; a treatment uses one or two doses.
_DOSE_EUR = {"oxalic": 6.4, "formic": 11.9, "thymol": 9.25}


def _apiary_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 3202)
    # Apiary 6 holds no hive.
    apiary_rows = [
        (1, f"AP-HTH{seed % 6}", "heath", rng.randint(180, 320)),
        (2, f"AP-ORC{seed % 6}", "orchard", rng.randint(40, 140)),
        (3, f"AP-URB{seed % 6}", "urban", rng.randint(10, 60)),
        (4, f"AP-MDW{seed % 6}", "meadow", rng.randint(60, 200)),
        (5, f"AP-OKN{seed % 6}", "orchard", rng.randint(40, 140)),
        (6, f"AP-HLN{seed % 6}", "heath", rng.randint(180, 320)),
    ]
    # Beekeeper 9 keeps no hive.
    keeper_rows = [
        (kid, f"BK-{seed % 17:02d}-{kid:03d}", rng.choice(("hobby", "hobby", "sideline", "commercial")),
         rng.randint(2004, 2023))
        for kid in range(1, 10)
    ]
    hive_rows = [
        (hid, _HIVE_APIARY[hid - 1], rng.randint(1, 8), f"HV{seed % 9}-{hid:03d}", rng.choice(_BEE_RACES),
         rand_date(rng, "2019-03-01", "2023-09-30"))
        for hid in range(1, 16)
    ]
    # Hive 16 was installed after every question's date range: no inspection, harvest, treatment or sale.
    hive_rows.append((16, 3, rng.randint(1, 8), f"HV{seed % 9}-016", rng.choice(_BEE_RACES), "2025-11-28"))
    # Hive 17, a heath hive installed before every date range, was never inspected, harvested or treated: an
    # anti-join that starts from inspection rows loses it. It draws nothing from rng, so the other rows stay the same.
    hive_rows.append((17, 1, 1 + seed % 8, f"HV{seed % 9}-017", _BEE_RACES[seed % len(_BEE_RACES)], "2022-06-14"))

    inspection_rows = []
    harvest_rows = []
    treatment_rows = []
    sale_rows = []
    for hid in range(1, 16):
        for _ in range(rng.randint(7, 11)):
            mites = None if rng.random() < 0.2 else rng.randint(0, 30)
            temperament = rng.choice(("calm", "calm", "calm", "nervous", "nervous", "defensive"))
            inspection_rows.append((
                len(inspection_rows) + 1, hid, rand_date(rng, "2024-01-05", _LAST_DAY), rng.randint(2, 10),
                mites, temperament, 1 if rng.random() < 0.65 else 0,
            ))
        for _ in range(rng.randint(3, 7)):
            season = rng.choice((("2024-04-01", "2024-10-15"), ("2025-04-01", "2025-10-15")))
            harvested = rand_date(rng, *season)
            roll = rng.random()
            grade = "rejected" if roll < 0.15 else ("B" if roll < 0.45 else "A")
            # The meadow apiary (4) has no refractometer; elsewhere a quarter of harvests go unmeasured.
            if _HIVE_APIARY[hid - 1] == 4 or rng.random() < 0.25:
                moisture = None
            else:
                moisture = round(rng.uniform(15.5, 20.5), 1)
            hvid = len(harvest_rows) + 1
            # The cooperative scale weighs to the half kilogram.
            harvest_rows.append((hvid, hid, harvested, rng.randint(1, 4), rng.randint(6, 48) / 2, moisture, grade))
            # Rejected honey is never jarred; other harvests sell zero to three times.
            for _ in range(0 if grade == "rejected" else rng.randint(0, 3)):
                sold = add_days(harvested, rng.randint(3, 120))
                if sold > _LAST_DAY:
                    continue
                sale_rows.append((
                    len(sale_rows) + 1, hvid, sold, rng.randint(4, 30),
                    rng.choice((6.5, 7.0, 7.5, 8.25, 9.5)), rng.choice(("market", "shop", "online")),
                ))
        for _ in range(rng.randint(1, 3)):
            started = rand_date(rng, "2024-01-05", _LAST_DAY)
            ended = add_days(started, rng.randint(7, 42))
            if ended > _LAST_DAY or rng.random() < 0.15:
                ended = None
            product = rng.choice(tuple(_DOSE_EUR))
            treatment_rows.append((
                len(treatment_rows) + 1, hid, product, started, ended, round(_DOSE_EUR[product] * rng.choice((1, 1, 2)), 2),
            ))

    return join_inserts([
        make_inserts("apiaries", ["apiary_id", "apiary_code", "landscape", "altitude_m"], apiary_rows),
        make_inserts("beekeepers", ["keeper_id", "member_no", "membership_tier", "joined_year"], keeper_rows),
        make_inserts("hives", ["hive_id", "apiary_id", "keeper_id", "hive_tag", "bee_race", "installed_date"], hive_rows),
        make_inserts("hive_inspections", ["inspection_id", "hive_id", "inspected_date", "brood_frames", "mite_count", "temperament", "queen_seen"], inspection_rows),
        make_inserts("honey_harvests", ["harvest_id", "hive_id", "harvest_date", "supers_taken", "net_kg", "moisture_pct", "honey_grade"], harvest_rows),
        make_inserts("mite_treatments", ["treatment_id", "hive_id", "product", "started_date", "ended_date", "cost_eur"], treatment_rows),
        make_inserts("jar_sales", ["sale_id", "harvest_id", "sold_date", "jars", "price_per_jar", "channel"], sale_rows),
    ])


def _apiary_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        min_harvests = pick_variant((6, 5, 5, 6), v)
        window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT h.bee_race, COUNT(hv.harvest_id) AS harvest_count, ROUND(SUM(hv.net_kg), 2) AS total_net_kg\n"
            f"FROM hives h\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"WHERE hv.honey_grade != 'rejected' AND {window}\n"
            f"GROUP BY h.bee_race\n"
            f"HAVING COUNT(hv.harvest_id) >= {min_harvests}\n"
            f"ORDER BY harvest_count DESC, h.bee_race ASC;"
        )
        threshold_on_all_harvests = (
            f"SELECT h.bee_race, SUM(CASE WHEN hv.honey_grade != 'rejected' THEN 1 ELSE 0 END) AS n,\n"
            f"       ROUND(SUM(CASE WHEN hv.honey_grade != 'rejected' THEN hv.net_kg ELSE 0 END), 2) AS kg\n"
            f"FROM hives h\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"WHERE {window}\n"
            f"GROUP BY h.bee_race\n"
            f"HAVING COUNT(*) >= {min_harvests}\n"
            f"ORDER BY n DESC, h.bee_race ASC;"
        )
        return RenderedTask(
            question=(
                f"Set aside every honey harvest whose honey_grade is 'rejected'. Which bee_race values have "
                f"{min_harvests} or more of the remaining harvests dated from {w0} through {w1} (both days count)? "
                f"Give bee_race, harvest_count and total_net_kg (the summed net_kg, rounded to 2 decimal places). Most "
                f"harvests first; races with equal counts in alphabetical order."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("hv.honey_grade != 'rejected'", _ANY),
                (window, _ANY),
                (f"COUNT(hv.harvest_id) >= {min_harvests}", _ANY),
                ("ORDER BY harvest_count DESC", "ORDER BY total_net_kg DESC"),
            ) + (threshold_on_all_harvests,),
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"t.started_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT t.product, COUNT(t.treatment_id) AS finished_treatments,\n"
            f"       ROUND(AVG(julianday(t.ended_date) - julianday(t.started_date)), 1) AS avg_length_days,\n"
            f"       MAX(julianday(t.ended_date) - julianday(t.started_date)) AS longest_days\n"
            f"FROM mite_treatments t\n"
            f"WHERE t.ended_date IS NOT NULL AND {window}\n"
            f"GROUP BY t.product;"
        )
        return RenderedTask(
            question=(
                f"Look only at mite_treatments that have an ended_date and whose started_date falls between {w0} and "
                f"{w1}, both days included. A treatment's length is julianday(ended_date) minus julianday(started_date). "
                f"For each product return finished_treatments (how many), avg_length_days (the mean length rounded to "
                f"1 decimal place) and longest_days (the largest length). Columns, in order: product, "
                f"finished_treatments, avg_length_days, longest_days."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("t.ended_date IS NOT NULL", _ANY), (window, _ANY)),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"i.inspected_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT k.membership_tier, COUNT(i.inspection_id) AS inspections, COUNT(i.mite_count) AS boards_read,\n"
            f"       SUM(i.mite_count) AS total_mites\n"
            f"FROM beekeepers k\n"
            f"JOIN hives h ON h.keeper_id = k.keeper_id\n"
            f"JOIN hive_inspections i ON i.hive_id = h.hive_id\n"
            f"WHERE i.queen_seen = 1 AND {window}\n"
            f"GROUP BY k.membership_tier;"
        )
        return RenderedTask(
            question=(
                f"Take the hive_inspections dated on or after {w0} and on or before {w1} in which the queen was seen "
                f"(queen_seen = 1). Per membership_tier of the beekeeper who keeps the hive, give inspections (how "
                f"many), boards_read (how many of them have a mite_count) and total_mites (the sum of mite_count). "
                f"Only tiers with such inspections appear. Return membership_tier, inspections, boards_read, "
                f"total_mites."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, ("i.queen_seen = 1", _ANY), (window, _ANY), ("COUNT(i.mite_count)", "COUNT(*)")),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT k.keeper_id, k.member_no, ROUND(COALESCE(SUM(hv.net_kg), 0), 2) AS kg_harvested\n"
            f"FROM beekeepers k\n"
            f"LEFT JOIN hives h ON h.keeper_id = k.keeper_id\n"
            f"LEFT JOIN honey_harvests hv ON hv.hive_id = h.hive_id AND hv.honey_grade != 'rejected' AND {window}\n"
            f"GROUP BY k.keeper_id, k.member_no\n"
            f"ORDER BY kg_harvested DESC, k.keeper_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Every beekeeper, also those with no harvest, with kg_harvested: the net_kg summed over the harvests "
                f"of the hives they keep that are dated no earlier than {w0} and no later than {w1} and not graded "
                f"'rejected', rounded to 2 decimal places, and 0 when nothing qualifies. Columns: keeper_id, member_no, "
                f"kg_harvested. Highest rounded kg_harvested first, then keeper_id ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("hv.honey_grade != 'rejected'", _ANY),
                (window, _ANY),
                ("h.hive_id AND hv.honey_grade", "h.hive_id\nWHERE hv.honey_grade"),
            ),
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(V2_SHORT_WINDOWS, v)
        window = f"i.inspected_date BETWEEN '{s0}' AND '{s1}'"
        installed = f"h.installed_date < '{s0}'"
        inspected_hives_only = (
            f"SELECT h.hive_id, h.hive_tag, h.bee_race\n"
            f"FROM hives h\n"
            f"JOIN hive_inspections i ON i.hive_id = h.hive_id\n"
            f"WHERE {installed}\n"
            f"GROUP BY h.hive_id, h.hive_tag, h.bee_race\n"
            f"HAVING SUM(CASE WHEN i.queen_seen = 1 AND {window} THEN 1 ELSE 0 END) = 0;"
        )
        gold = (
            f"SELECT h.hive_id, h.hive_tag, h.bee_race\n"
            f"FROM hives h\n"
            f"WHERE {installed} AND NOT EXISTS (\n"
            f"    SELECT 1 FROM hive_inspections i\n"
            f"    WHERE i.hive_id = h.hive_id AND i.queen_seen = 1 AND {window}\n"
            f");"
        )
        return RenderedTask(
            question=(
                f"Among the hives installed before {s0}, list those for which there is no hive_inspections row dated "
                f"from {s0} up to and including {s1} with queen_seen = 1. Give hive_id, hive_tag and bee_race."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, (installed, _ANY), ("i.queen_seen = 1", _ANY), (window, _ANY)) + (inspected_hives_only,),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"i.inspected_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"SELECT a.landscape, COUNT(i.inspection_id) AS all_inspections,\n"
            f"       SUM(CASE WHEN i.temperament != 'calm' THEN 1 ELSE 0 END) AS uneasy_inspections,\n"
            f"       ROUND(100.0 * SUM(CASE WHEN i.temperament != 'calm' THEN 1 ELSE 0 END) "
            f"/ COUNT(i.inspection_id), 2) AS uneasy_pct\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN hive_inspections i ON i.hive_id = h.hive_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.landscape;"
        )
        return RenderedTask(
            question=(
                f"By apiary landscape, look at the inspections with an inspected_date in the period {w0} through {w1} "
                f"(both ends included): all_inspections, uneasy_inspections (temperament anything other than 'calm') "
                f"and uneasy_pct, uneasy_inspections as a percentage of all_inspections rounded to 2 decimal places. "
                f"Columns in order: landscape, all_inspections, uneasy_inspections, uneasy_pct."
            ),
            gold_sql=gold,
            trap_sqls=_swaps(gold, (window, _ANY), ("100.0 *", "100 *")),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        harvest_window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        treatment_window = f"t.started_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH hk AS (\n"
            f"    SELECT h.apiary_id, SUM(hv.net_kg) AS kg\n"
            f"    FROM hives h\n"
            f"    JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"    WHERE hv.honey_grade != 'rejected' AND {harvest_window}\n"
            f"    GROUP BY h.apiary_id\n"
            f"),\n"
            f"tc AS (\n"
            f"    SELECT h.apiary_id, SUM(t.cost_eur) AS cost\n"
            f"    FROM hives h\n"
            f"    JOIN mite_treatments t ON t.hive_id = h.hive_id\n"
            f"    WHERE {treatment_window}\n"
            f"    GROUP BY h.apiary_id\n"
            f")\n"
            f"SELECT a.apiary_code, ROUND(COALESCE(hk.kg, 0), 2) AS kg_taken, ROUND(COALESCE(tc.cost, 0), 2) AS treatment_cost\n"
            f"FROM apiaries a\n"
            f"LEFT JOIN hk ON hk.apiary_id = a.apiary_id\n"
            f"LEFT JOIN tc ON tc.apiary_id = a.apiary_id\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        joined = (
            f"SELECT a.apiary_code, ROUND(COALESCE(SUM({{agg}}hv.net_kg), 0), 2), ROUND(COALESCE(SUM({{agg}}t.cost_eur), 0), 2)\n"
            f"FROM apiaries a\n"
            f"LEFT JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"LEFT JOIN honey_harvests hv ON hv.hive_id = h.hive_id AND hv.honey_grade != 'rejected' AND {harvest_window}\n"
            f"LEFT JOIN mite_treatments t ON t.hive_id = h.hive_id AND {treatment_window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        return RenderedTask(
            question=(
                f"For each apiary give kg_taken, the net_kg of its hives' harvests dated between {w0} and {w1} "
                f"(both days included) that were not graded 'rejected', and treatment_cost, the cost_eur of its hives' "
                f"mite_treatments with a started_date in that same range. Each harvest and each treatment counts once, "
                f"an apiary with nothing shows 0 in that column, and both sums are rounded to 2 decimal places. Columns: "
                f"apiary_code, kg_taken, treatment_cost, sorted by apiary_code ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("hv.honey_grade != 'rejected'", _ANY),
                (harvest_window, _ANY),
                (treatment_window, _ANY),
            ) + (joined.format(agg=""), joined.format(agg="DISTINCT ")),
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        top_k = pick_variant((2, 3, 2, 3), v)
        window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH hc AS (\n"
            f"    SELECT a.landscape, h.hive_id, COUNT(hv.harvest_id) AS harvests\n"
            f"    FROM apiaries a\n"
            f"    JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"    JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"    WHERE hv.honey_grade != 'rejected' AND {window}\n"
            f"    GROUP BY a.landscape, h.hive_id\n"
            f"),\n"
            f"rk AS (\n"
            f"    SELECT landscape, hive_id, harvests,\n"
            f"           RANK() OVER (PARTITION BY landscape ORDER BY harvests DESC) AS landscape_rank\n"
            f"    FROM hc\n"
            f")\n"
            f"SELECT landscape, hive_id, harvests, landscape_rank\n"
            f"FROM rk\n"
            f"WHERE landscape_rank <= {top_k}\n"
            f"ORDER BY landscape ASC, landscape_rank ASC, hive_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Within each landscape, rank hives by how many harvests not graded 'rejected' they gave from {w0} up "
                f"to and including {w1}, using RANK(): the most harvests is rank 1, tied hives share a rank, and the "
                f"next rank skips the tied places. Only hives with at least one such harvest are ranked. Keep "
                f"landscape_rank <= {top_k}. Output landscape, hive_id, harvests, landscape_rank, ordered by landscape, "
                f"landscape_rank and hive_id, each ascending."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold,
                ("hv.honey_grade != 'rejected'", _ANY),
                (window, _ANY),
                (f"landscape_rank <= {top_k}", _ANY),
                ("RANK()", "DENSE_RANK()"),
                ("    JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n    WHERE",
                 "    LEFT JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n    AND"),
            ),
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"sold_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH mj AS (\n"
            f"    SELECT substr(sold_date, 1, 7) AS sold_month, SUM(jars) AS jars_sold\n"
            f"    FROM jar_sales\n"
            f"    WHERE channel != 'online' AND {window}\n"
            f"    GROUP BY substr(sold_date, 1, 7)\n"
            f")\n"
            f"SELECT sold_month, jars_sold,\n"
            f"       LAG(jars_sold) OVER (ORDER BY sold_month) AS prev_month_jars,\n"
            f"       SUM(jars_sold) OVER (ORDER BY sold_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_jars\n"
            f"FROM mj\n"
            f"ORDER BY sold_month ASC;"
        )
        return RenderedTask(
            question=(
                f"For jar_sales through any channel except 'online' with a sold_date on or after {w0} and on or before "
                f"{w1}, add up the jars sold per month (YYYY-MM of sold_date). On each month's row put the jar total "
                f"of the previous row, meaning the nearest earlier month with such sales (NULL on the first row), and "
                f"the cumulative jars from the first month through this one. Columns: sold_month, jars_sold, "
                f"prev_month_jars, cumulative_jars. Earliest month first."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, ("channel != 'online'", _ANY), (window, _ANY)),
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"s.sold_date BETWEEN '{w0}' AND '{w1}'"
        gold = (
            f"WITH lr AS (\n"
            f"    SELECT a.landscape, SUM(s.jars * s.price_per_jar) AS raw_revenue\n"
            f"    FROM jar_sales s\n"
            f"    JOIN honey_harvests hv ON hv.harvest_id = s.harvest_id\n"
            f"    JOIN hives h ON h.hive_id = hv.hive_id\n"
            f"    JOIN apiaries a ON a.apiary_id = h.apiary_id\n"
            f"    WHERE {window}\n"
            f"    GROUP BY a.landscape\n"
            f")\n"
            f"SELECT landscape, ROUND(raw_revenue, 2) AS landscape_revenue,\n"
            f"       ROUND(100.0 * raw_revenue / SUM(raw_revenue) OVER (), 2) AS revenue_share_pct\n"
            f"FROM lr\n"
            f"ORDER BY landscape_revenue DESC, landscape ASC;"
        )
        return RenderedTask(
            question=(
                f"Split jar_sales revenue (jars times price_per_jar) for sales dated between {w0} and {w1}, counting "
                f"both end dates, by the landscape of the apiary whose hive gave the honey. Columns: landscape, "
                f"landscape_revenue (rounded to 2 decimal places), revenue_share_pct (that landscape's percent of all "
                f"revenue in the range, rounded to 2 decimal places). Only landscapes with such sales appear. Biggest "
                f"landscape_revenue first, then landscape A to Z."
            ),
            gold_sql=gold,
            order_sensitive=True,
            trap_sqls=_swaps(gold, (window, _ANY)),
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"i.inspected_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT h.hive_id, h.hive_tag, COUNT(i.inspection_id) AS heavy_mite_checks\n"
            f"FROM hives h\n"
            f"LEFT JOIN hive_inspections i ON i.hive_id = h.hive_id\n"
            f"WHERE i.mite_count > 10 AND {window}\n"
            f"GROUP BY h.hive_id, h.hive_tag\n"
            f"ORDER BY h.hive_id ASC;"
        )
        gold = (
            f"SELECT h.hive_id, h.hive_tag, COUNT(i.inspection_id) AS heavy_mite_checks\n"
            f"FROM hives h\n"
            f"LEFT JOIN hive_inspections i ON i.hive_id = h.hive_id AND i.mite_count > 10 AND {window}\n"
            f"GROUP BY h.hive_id, h.hive_tag\n"
            f"ORDER BY h.hive_id ASC;"
        )
        return RenderedTask(
            question=(
                f"The query below should list every hive with heavy_mite_checks, the number of its inspections dated "
                f"between {w0} and {w1} inclusive whose mite_count is greater than 10, and a hive with none must still "
                f"show 0. Repair it. Columns: hive_id, hive_tag, heavy_mite_checks. Order by hive_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, ("i.mite_count > 10", _ANY), (window, _ANY), ("i.mite_count > 10", "i.mite_count >= 10")
            ),
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT a.apiary_code, ROUND(SUM(hv.net_kg), 2) AS total_kg, SUM(s.jars) AS jars_sold\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"JOIN jar_sales s ON s.harvest_id = hv.harvest_id\n"
            f"WHERE hv.honey_grade != 'rejected' AND {window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        gold = (
            f"WITH hj AS (\n"
            f"    SELECT harvest_id, SUM(jars) AS harvest_jars FROM jar_sales GROUP BY harvest_id\n"
            f")\n"
            f"SELECT a.apiary_code, ROUND(SUM(hv.net_kg), 2) AS total_kg, COALESCE(SUM(hj.harvest_jars), 0) AS jars_sold\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"LEFT JOIN hj ON hj.harvest_id = hv.harvest_id\n"
            f"WHERE hv.honey_grade != 'rejected' AND {window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        distinct_kg = (
            f"SELECT a.apiary_code, ROUND(SUM(DISTINCT hv.net_kg), 2) AS total_kg, COALESCE(SUM(s.jars), 0) AS jars_sold\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"LEFT JOIN jar_sales s ON s.harvest_id = hv.harvest_id\n"
            f"WHERE hv.honey_grade != 'rejected' AND {window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix this query. Per apiary, over the harvests dated from {w0} through {w1} (both days count) that are "
                f"not graded 'rejected', total_kg must add each harvest's net_kg once, rounded to 2 decimal places, "
                f"whether the harvest had several sales or none, and jars_sold must add up jars over all sales of those "
                f"harvests, whatever their sold_date, or 0 if there are none. List only apiaries that have such "
                f"harvests. Columns: apiary_code, total_kg, jars_sold; order by apiary_code A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, ("hv.honey_grade != 'rejected'", _ANY), (window, _ANY), ("LEFT JOIN hj", "JOIN hj")
            ) + (distinct_kg,),
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(V2_WINDOWS, v)
        window = f"hv.harvest_date BETWEEN '{w0}' AND '{w1}'"
        buggy = (
            f"SELECT a.apiary_code, COUNT(*) AS moisture_checked, ROUND(AVG(hv.moisture_pct), 1) AS avg_moisture\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        gold = (
            f"SELECT a.apiary_code, COUNT(hv.moisture_pct) AS moisture_checked, ROUND(AVG(hv.moisture_pct), 1) AS avg_moisture\n"
            f"FROM apiaries a\n"
            f"JOIN hives h ON h.apiary_id = a.apiary_id\n"
            f"JOIN honey_harvests hv ON hv.hive_id = h.hive_id\n"
            f"WHERE {window}\n"
            f"GROUP BY a.apiary_id, a.apiary_code\n"
            f"ORDER BY a.apiary_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Rewrite the query so that moisture_checked counts only the harvests that have a moisture_pct "
                f"reading. It works per apiary over harvests of any honey_grade dated on or after {w0} and on or "
                f"before {w1}, and avg_moisture stays the mean recorded moisture_pct rounded to 1 decimal place. An "
                f"apiary with such harvests is listed even if none has a reading; an apiary without any is not listed. "
                f"Columns: apiary_code, moisture_checked, avg_moisture; order by apiary_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
            trap_sqls=_swaps(
                gold, (window, _ANY), (f"WHERE {window}", f"WHERE {window} AND hv.moisture_pct IS NOT NULL")
            ),
        )

    return [
        TaskSpec("m1_race_harvests", "moderate", "join_having", True, "Drop rejected harvests before grouping by bee_race; filter groups with HAVING.", m1),
        TaskSpec("m2_treatment_length", "moderate", "date_arithmetic", False, "Keep ended treatments only; AVG and MAX of a julianday difference.", m2),
        TaskSpec("m3_tier_mite_boards", "moderate", "filter_agg", False, "COUNT(i.mite_count) skips inspections without a board reading.", m3),
        TaskSpec("h1_keeper_kg_left", "hard", "left_join_coalesce", True, "Keep the harvest filters in the LEFT JOIN ON clause and COALESCE the sum.", h1),
        TaskSpec("h2_hives_no_queen_seen", "hard", "left_join_antijoin", False, "Anti-join hives against queen-seen inspections in the date range.", h2),
        TaskSpec("h3_landscape_uneasy_pct", "hard", "conditional_agg", False, "Compute 100.0 * uneasy_inspections / all_inspections.", h3),
        TaskSpec("h4_apiary_kg_treatments", "hard", "preagg_fanout", True, "Aggregate harvests and treatments per apiary separately, then LEFT JOIN.", h4),
        TaskSpec("x1_landscape_hive_rank", "extra_hard", "window_cte", True, "Count harvests per hive first, then RANK within landscape.", x1),
        TaskSpec("x2_monthly_jars_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM, then LAG and a running SUM over the months.", x2),
        TaskSpec("x3_landscape_revenue_share", "extra_hard", "share_of_total", True, "Credit sales through harvest and hive to the apiary landscape; divide by SUM() OVER ().", x3),
        TaskSpec("b1_hive_mites_left_where", "bug_repair", "bug_left_join_where", True, "Move the inspection filters from WHERE into the LEFT JOIN ON.", b1),
        TaskSpec("b2_kg_jars_fanout", "bug_repair", "bug_fanout", True, "Sum jars per harvest_id before a LEFT JOIN to honey_harvests.", b2),
        TaskSpec("b3_moisture_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(hv.moisture_pct) instead of COUNT(*).", b3),
    ]


FRESH_DOMAINS_V2: tuple[DomainSchema, ...] = (
    DomainSchema(
        domain="blood_service",
        split="fresh",
        description="Regional blood service collection sites, donors, donations, blood units, screening tests, hospitals and unit issues.",
        tables=("collection_sites", "donors", "donations", "blood_units", "screening_tests", "hospitals", "unit_issues"),
        ddl=_BLOOD_DDL,
        generate_inserts=_blood_inserts,
        tasks=tuple(_blood_tasks()),
    ),
    DomainSchema(
        domain="apiary_coop",
        split="fresh",
        description="Beekeeping cooperative apiaries, beekeepers, hives, inspections, honey harvests, mite treatments and jar sales.",
        tables=("apiaries", "beekeepers", "hives", "hive_inspections", "honey_harvests", "mite_treatments", "jar_sales"),
        ddl=_APIARY_DDL,
        generate_inserts=_apiary_inserts,
        tasks=tuple(_apiary_tasks()),
    ),
)
