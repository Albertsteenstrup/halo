"""Held-out eval domains 13-15: maritime_port, microgrid_energy, clinical_trials."""
from __future__ import annotations

from typing import List, Tuple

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

# Strictly distinct date windows for held-out eval domains (zero overlap with train window strings)
EVAL_WINDOWS: Tuple[Tuple[str, str], ...] = (
    ("2024-02-01", "2024-11-30"),
    ("2025-02-01", "2025-11-30"),
    ("2024-05-01", "2025-04-30"),
    ("2024-08-01", "2025-07-31"),
    ("2024-03-01", "2025-02-28"),
    ("2024-06-01", "2025-05-31"),
    ("2024-11-01", "2025-10-31"),
    ("2024-02-15", "2025-08-15"),
)

EVAL_SHORT_WINDOWS: Tuple[Tuple[str, str], ...] = (
    ("2024-02-01", "2024-07-31"),
    ("2024-08-01", "2025-01-31"),
    ("2025-02-01", "2025-07-31"),
    ("2025-05-01", "2025-11-30"),
    ("2024-05-01", "2024-10-31"),
    ("2024-11-01", "2025-04-30"),
)


# =============================================================================
# 13. MARITIME PORT
# =============================================================================

_PORT_DDL = """CREATE TABLE vessels (
    vessel_id INTEGER PRIMARY KEY,
    imo_code TEXT NOT NULL,
    vessel_name TEXT NOT NULL,
    flag_state TEXT NOT NULL,
    teu_capacity INTEGER NOT NULL
);

CREATE TABLE berths (
    berth_id INTEGER PRIMARY KEY,
    berth_code TEXT NOT NULL,
    terminal_zone TEXT NOT NULL,
    max_draft_m REAL NOT NULL
);

CREATE TABLE cranes (
    crane_id INTEGER PRIMARY KEY,
    berth_id INTEGER NOT NULL REFERENCES berths(berth_id),
    crane_code TEXT NOT NULL,
    boom_reach_m REAL NOT NULL
);

CREATE TABLE port_calls (
    call_id INTEGER PRIMARY KEY,
    vessel_id INTEGER NOT NULL REFERENCES vessels(vessel_id),
    berth_id INTEGER NOT NULL REFERENCES berths(berth_id),
    arrival_date TEXT NOT NULL,
    departure_date TEXT,
    berth_fee_usd REAL NOT NULL,
    call_status TEXT NOT NULL
);

CREATE TABLE containers (
    container_id INTEGER PRIMARY KEY,
    call_id INTEGER NOT NULL REFERENCES port_calls(call_id),
    box_code TEXT NOT NULL,
    cargo_class TEXT NOT NULL,
    gross_tons REAL,
    teu_size INTEGER NOT NULL
);

CREATE TABLE customs_holds (
    hold_id INTEGER PRIMARY KEY,
    container_id INTEGER NOT NULL REFERENCES containers(container_id),
    placed_date TEXT NOT NULL,
    cleared_date TEXT,
    hold_reason TEXT NOT NULL
);

CREATE TABLE crane_moves (
    move_id INTEGER PRIMARY KEY,
    call_id INTEGER NOT NULL REFERENCES port_calls(call_id),
    crane_id INTEGER NOT NULL REFERENCES cranes(crane_id),
    move_date TEXT NOT NULL,
    lifts_completed INTEGER NOT NULL,
    downtime_min INTEGER
);"""


def _port_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1313)
    flags = ["PA", "SG", "DK", "MH"]
    ves_rows = []
    for vid in range(1, 13):
        ves_rows.append((vid, f"IMO{9100000 + seed * 17 + vid}", f"MV-Horizon-{vid:02d}-{seed % 7}", flags[(vid - 1) % 4], rng.choice([4500, 8200, 12000, 18000])))

    berth_rows = [
        (1, "B-N1", "NorthQuay", 14.5),
        (2, "B-N2", "NorthQuay", 16.0),
        (3, "B-S1", "SouthQuay", 13.5),
        (4, "B-S2", "SouthQuay", 15.5),
        (5, "B-E1", "EastBasin", 12.0),  # berth 5 gets zero calls!
    ]
    crane_rows = [
        (1, 1, "STS-01", 52.0),
        (2, 1, "STS-02", 56.0),
        (3, 2, "STS-03", 62.0),
        (4, 3, "STS-04", 50.0),
        (5, 4, "STS-05", 60.0),
    ]

    # Vessels 11, 12 have ZERO port calls
    call_rows = []
    cont_rows = []
    hold_rows = []
    move_rows = []
    cid = 1
    bxid = 1
    hid = 1
    mvid = 1
    tied_fee = round(14200.0 + (seed % 7) * 300.0, 2)
    for vid in range(1, 11):
        for j in range(rng.randint(3, 5)):
            bid = rng.randint(1, 4)
            adate = rand_date(rng, "2024-01-15", "2025-11-25")
            st = "aborted" if (j == 0 and vid % 3 == 0) else rng.choice(["departed", "departed", "departed", "berthed"])
            ddate = add_days(adate, rng.randint(1, 6)) if st == "departed" else None
            fee = tied_fee if (vid in (2, 3) and j == 0) else round(rng.uniform(4800.0, 26000.0), 2)
            call_rows.append((cid, vid, bid, adate, ddate, fee, st))

            if st != "aborted":
                # 2-4 containers per call
                for k in range(rng.randint(2, 4)):
                    tons = None if bxid % 5 == 0 else round(rng.uniform(8.5, 29.5), 2)
                    cont_rows.append((bxid, cid, f"BOX{seed % 9}{bxid:04d}", rng.choice(["dry", "reefer", "hazmat"]), tons, rng.choice([1, 2])))
                    if bxid % 4 == 0:
                        clr = None if hid % 3 == 0 else add_days(adate, rng.randint(2, 9))
                        hold_rows.append((hid, bxid, add_days(adate, 1), clr, rng.choice(["manifest_mismatch", "xray_scan", "tariff_audit"])))
                        hid += 1
                    bxid += 1
                # 2-3 crane_moves per call (fan-out with containers!)
                berth_cranes = [cr[0] for cr in crane_rows if cr[1] == bid]
                for k in range(rng.randint(2, 3)):
                    cr_id = rng.choice(berth_cranes)
                    dt = None if mvid % 4 == 0 else rng.randint(0, 95)
                    move_rows.append((mvid, cid, cr_id, add_days(adate, k % 2), rng.randint(45, 320), dt))
                    mvid += 1
            cid += 1

    return join_inserts([
        make_inserts("vessels", ["vessel_id", "imo_code", "vessel_name", "flag_state", "teu_capacity"], ves_rows),
        make_inserts("berths", ["berth_id", "berth_code", "terminal_zone", "max_draft_m"], berth_rows),
        make_inserts("cranes", ["crane_id", "berth_id", "crane_code", "boom_reach_m"], crane_rows),
        make_inserts("port_calls", ["call_id", "vessel_id", "berth_id", "arrival_date", "departure_date", "berth_fee_usd", "call_status"], call_rows),
        make_inserts("containers", ["container_id", "call_id", "box_code", "cargo_class", "gross_tons", "teu_size"], cont_rows),
        make_inserts("customs_holds", ["hold_id", "container_id", "placed_date", "cleared_date", "hold_reason"], hold_rows),
        make_inserts("crane_moves", ["move_id", "call_id", "crane_id", "move_date", "lifts_completed", "downtime_min"], move_rows),
    ])


def _port_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_calls = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Report each terminal_zone recording at least {min_calls} non-aborted port_calls arriving from {w0} through {w1}. "
                f"Output fields: terminal_zone, call_count, total_fees (2 decimal places). "
                f"Order highest total_fees first, breaking ties by terminal_zone ascending."
            ),
            gold_sql=(
                f"SELECT b.terminal_zone, COUNT(pc.call_id) AS call_count, ROUND(SUM(pc.berth_fee_usd), 2) AS total_fees\n"
                f"FROM berths b\n"
                f"JOIN port_calls pc ON pc.berth_id = b.berth_id\n"
                f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY b.terminal_zone\n"
                f"HAVING COUNT(pc.call_id) >= {min_calls}\n"
                f"ORDER BY total_fees DESC, b.terminal_zone ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_calls}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For departed port_calls arriving during {w0}..{w1} where departure_date is populated, determine mean berth stay "
                f"in days (julianday(departure_date) - julianday(arrival_date)) grouped by vessel flag_state. "
                f"Output fields: flag_state, departed_calls, mean_stay_days (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT v.flag_state, COUNT(pc.call_id) AS departed_calls, "
                f"ROUND(AVG(julianday(pc.departure_date) - julianday(pc.arrival_date)), 2) AS mean_stay_days\n"
                f"FROM vessels v\n"
                f"JOIN port_calls pc ON pc.vessel_id = v.vessel_id\n"
                f"WHERE pc.call_status = 'departed' AND pc.departure_date IS NOT NULL "
                f"AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY v.flag_state;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Summarize containers handled on non-aborted port_calls arriving spanning {w0}..{w1} by cargo_class, "
                f"counting only containers with non-null gross_tons and summing teu_size. "
                f"Output fields: cargo_class, weighed_boxes, total_teu."
            ),
            gold_sql=(
                f"SELECT c.cargo_class, COUNT(c.gross_tons) AS weighed_boxes, SUM(c.teu_size) AS total_teu\n"
                f"FROM containers c\n"
                f"JOIN port_calls pc ON pc.call_id = c.call_id\n"
                f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.cargo_class;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every vessel in vessels alongside its cumulative TEU discharged on non-aborted port_calls arriving "
                f"during {w0}..{w1}, keeping vessels with zero calls at 0. "
                f"Output fields: vessel_id, vessel_name, discharged_teu. Order highest discharged_teu first, ties by vessel_id ascending."
            ),
            gold_sql=(
                f"SELECT v.vessel_id, v.vessel_name, COALESCE(SUM(c.teu_size), 0) AS discharged_teu\n"
                f"FROM vessels v\n"
                f"LEFT JOIN port_calls pc ON pc.vessel_id = v.vessel_id AND pc.call_status != 'aborted' "
                f"AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN containers c ON c.call_id = pc.call_id\n"
                f"GROUP BY v.vessel_id, v.vessel_name\n"
                f"ORDER BY discharged_teu DESC, v.vessel_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve vessels that logged zero non-aborted port_calls arriving spanning {w0} to {w1}. "
                f"Output fields: vessel_id, imo_code, flag_state."
            ),
            gold_sql=(
                f"SELECT v.vessel_id, v.imo_code, v.flag_state\n"
                f"FROM vessels v\n"
                f"LEFT JOIN port_calls pc ON pc.vessel_id = v.vessel_id AND pc.call_status != 'aborted' "
                f"AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE pc.call_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per vessel flag_state, tabulate all port_calls arriving spanning {w0}..{w1}, aborted port_calls, "
                f"and abort proportion percentage (2 decimal places). "
                f"Output fields: flag_state, all_calls, aborted_calls, abort_pct."
            ),
            gold_sql=(
                f"SELECT v.flag_state, COUNT(pc.call_id) AS all_calls, "
                f"SUM(CASE WHEN pc.call_status = 'aborted' THEN 1 ELSE 0 END) AS aborted_calls, "
                f"ROUND(100.0 * SUM(CASE WHEN pc.call_status = 'aborted' THEN 1 ELSE 0 END) / NULLIF(COUNT(pc.call_id), 0), 2) AS abort_pct\n"
                f"FROM vessels v\n"
                f"JOIN port_calls pc ON pc.vessel_id = v.vessel_id\n"
                f"WHERE pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY v.flag_state;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each berth with non-aborted port_calls arriving from {w0} to {w1}, aggregate total container TEU "
                f"and total crane lifts_completed on those calls while preventing container-to-crane row multiplication. "
                f"Output fields: berth_id, berth_code, total_teu, total_lifts. Order by berth_id ascending."
            ),
            gold_sql=(
                f"WITH bx_c AS (\n"
                f"    SELECT call_id, SUM(teu_size) AS teu_sum FROM containers GROUP BY call_id\n"
                f"),\n"
                f"mv_c AS (\n"
                f"    SELECT call_id, SUM(lifts_completed) AS lift_sum FROM crane_moves GROUP BY call_id\n"
                f")\n"
                f"SELECT b.berth_id, b.berth_code, COALESCE(SUM(bx.teu_sum), 0) AS total_teu, "
                f"COALESCE(SUM(mv.lift_sum), 0) AS total_lifts\n"
                f"FROM berths b\n"
                f"JOIN port_calls pc ON pc.berth_id = b.berth_id\n"
                f"LEFT JOIN bx_c bx ON bx.call_id = pc.call_id\n"
                f"LEFT JOIN mv_c mv ON mv.call_id = pc.call_id\n"
                f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY b.berth_id, b.berth_code\n"
                f"ORDER BY b.berth_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to vessels inside every flag_state according to total berth_fee_usd on non-aborted "
                f"port_calls arriving during {w0}..{w1}; retain rows with flag_rank <= {top_k}. "
                f"Output fields: flag_state, vessel_id, fee_total (2 decimal places), flag_rank. "
                f"Order by flag_state ascending, flag_rank ascending, vessel_id ascending."
            ),
            gold_sql=(
                f"WITH vf AS (\n"
                f"    SELECT v.flag_state, v.vessel_id, ROUND(SUM(pc.berth_fee_usd), 2) AS fee_total\n"
                f"    FROM vessels v\n"
                f"    JOIN port_calls pc ON pc.vessel_id = v.vessel_id\n"
                f"    WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY v.flag_state, v.vessel_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT flag_state, vessel_id, fee_total,\n"
                f"           DENSE_RANK() OVER (PARTITION BY flag_state ORDER BY fee_total DESC) AS flag_rank\n"
                f"    FROM vf\n"
                f")\n"
                f"SELECT flag_state, vessel_id, fee_total, flag_rank\n"
                f"FROM rk\n"
                f"WHERE flag_rank <= {top_k}\n"
                f"ORDER BY flag_state ASC, flag_rank ASC, vessel_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly crane lifts_completed across non-aborted calls arriving from {w0} to {w1} (grouped by YYYY-MM arrival month), "
                f"appending prior-month lifts via LAG and cumulative running lifts. "
                f"Output fields: arr_month, monthly_lifts, prior_lifts, running_lifts. Order chronologically by arr_month ascending."
            ),
            gold_sql=(
                f"WITH ml AS (\n"
                f"    SELECT substr(pc.arrival_date, 1, 7) AS arr_month, SUM(cm.lifts_completed) AS monthly_lifts\n"
                f"    FROM port_calls pc\n"
                f"    JOIN crane_moves cm ON cm.call_id = pc.call_id\n"
                f"    WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(pc.arrival_date, 1, 7)\n"
                f")\n"
                f"SELECT arr_month, monthly_lifts,\n"
                f"       LAG(monthly_lifts) OVER (ORDER BY arr_month) AS prior_lifts,\n"
                f"       SUM(monthly_lifts) OVER (ORDER BY arr_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_lifts\n"
                f"FROM ml\n"
                f"ORDER BY arr_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each terminal_zone's proportion of total berth_fee_usd collected from non-aborted calls arriving "
                f"spanning {w0}..{w1}. Output fields: terminal_zone, zone_fees (2 decimal places), fee_share_pct (2 decimal places). "
                f"Order highest zone_fees first, breaking ties by terminal_zone ascending."
            ),
            gold_sql=(
                f"WITH zf AS (\n"
                f"    SELECT b.terminal_zone, SUM(pc.berth_fee_usd) AS raw_fee\n"
                f"    FROM berths b\n"
                f"    JOIN port_calls pc ON pc.berth_id = b.berth_id\n"
                f"    WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY b.terminal_zone\n"
                f")\n"
                f"SELECT terminal_zone, ROUND(raw_fee, 2) AS zone_fees,\n"
                f"       ROUND(100.0 * raw_fee / NULLIF(SUM(raw_fee) OVER (), 0), 2) AS fee_share_pct\n"
                f"FROM zf\n"
                f"ORDER BY zone_fees DESC, terminal_zone ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT b.berth_id, b.berth_code, COUNT(pc.call_id) AS valid_calls\n"
            f"FROM berths b\n"
            f"LEFT JOIN port_calls pc ON pc.berth_id = b.berth_id\n"
            f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.berth_id, b.berth_code\n"
            f"ORDER BY b.berth_id ASC;"
        )
        gold = (
            f"SELECT b.berth_id, b.berth_code, COUNT(pc.call_id) AS valid_calls\n"
            f"FROM berths b\n"
            f"LEFT JOIN port_calls pc ON pc.berth_id = b.berth_id AND pc.call_status != 'aborted' "
            f"AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.berth_id, b.berth_code\n"
            f"ORDER BY b.berth_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so berths lacking non-aborted calls arriving during {w0}..{w1} "
                f"still appear with valid_calls = 0. Output fields: berth_id, berth_code, valid_calls. Order by berth_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT pc.berth_id, SUM(c.teu_size) AS total_teu, SUM(cm.lifts_completed) AS total_lifts\n"
            f"FROM port_calls pc\n"
            f"JOIN containers c ON c.call_id = pc.call_id\n"
            f"JOIN crane_moves cm ON cm.call_id = pc.call_id\n"
            f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY pc.berth_id\n"
            f"ORDER BY pc.berth_id ASC;"
        )
        gold = (
            f"WITH bx AS (\n"
            f"    SELECT call_id, SUM(teu_size) AS tsum FROM containers GROUP BY call_id\n"
            f"),\n"
            f"mv AS (\n"
            f"    SELECT call_id, SUM(lifts_completed) AS lsum FROM crane_moves GROUP BY call_id\n"
            f")\n"
            f"SELECT pc.berth_id, SUM(bx.tsum) AS total_teu, SUM(mv.lsum) AS total_lifts\n"
            f"FROM port_calls pc\n"
            f"JOIN bx ON bx.call_id = pc.call_id\n"
            f"JOIN mv ON mv.call_id = pc.call_id\n"
            f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY pc.berth_id\n"
            f"ORDER BY pc.berth_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining containers with crane_moves per port_call arriving during {w0}..{w1} "
                f"eliminates multiplicative overcounting in total_teu and total_lifts. Output fields: berth_id, total_teu, total_lifts. Order by berth_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT cr.crane_code, COUNT(*) AS logged_downtime_moves\n"
            f"FROM cranes cr\n"
            f"JOIN crane_moves cm ON cm.crane_id = cr.crane_id\n"
            f"JOIN port_calls pc ON pc.call_id = cm.call_id\n"
            f"WHERE pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY cr.crane_code\n"
            f"ORDER BY cr.crane_code ASC;"
        )
        gold = (
            f"SELECT cr.crane_code, COUNT(cm.downtime_min) AS logged_downtime_moves\n"
            f"FROM cranes cr\n"
            f"JOIN crane_moves cm ON cm.crane_id = cr.crane_id\n"
            f"JOIN port_calls pc ON pc.call_id = cm.call_id\n"
            f"WHERE pc.call_status != 'aborted' AND pc.arrival_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY cr.crane_code\n"
            f"ORDER BY cr.crane_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so logged_downtime_moves tallies only crane_moves with non-null downtime_min "
                f"on non-aborted calls arriving spanning {w0}..{w1}. Output fields: crane_code, logged_downtime_moves. Order by crane_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_zone_fees", "moderate", "join_having", True, "Exclude aborted port_calls before grouping by terminal_zone.", m1),
        TaskSpec("m2_flag_berth_stay", "moderate", "date_arithmetic", False, "Filter departure_date IS NOT NULL and compute julianday difference.", m2),
        TaskSpec("m3_cargo_weighed", "moderate", "filter_agg", False, "Use COUNT(c.gross_tons) so unweighed containers are omitted from count.", m3),
        TaskSpec("h1_vessel_teu_left", "hard", "left_join_coalesce", True, "Retain vessels without calls via LEFT JOIN with call predicates in ON.", h1),
        TaskSpec("h2_uncalled_vessels", "hard", "left_join_antijoin", False, "Anti-join vessels against non-aborted port_calls in window.", h2),
        TaskSpec("h3_flag_abort_rate", "hard", "conditional_agg", False, "Compute 100.0 * aborted_calls / NULLIF(all_calls, 0).", h3),
        TaskSpec("h4_berth_teu_vs_lifts", "hard", "preagg_fanout", True, "Aggregate containers and crane_moves per call_id before joining.", h4),
        TaskSpec("x1_flag_vessel_rank", "extra_hard", "window_cte", True, "Aggregate berth fees per vessel first, then DENSE_RANK by flag_state.", x1),
        TaskSpec("x2_monthly_lifts_lag", "extra_hard", "window_lag_running", True, "Group lifts by YYYY-MM arrival month then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_zone_fee_share", "extra_hard", "share_of_total", True, "Divide zone fees by SUM(raw_fee) OVER () for share.", x3),
        TaskSpec("b1_berth_left_where", "bug_repair", "bug_left_join_where", True, "Move port_call predicates from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_container_crane_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate containers and crane_moves per call_id before joining.", b2),
        TaskSpec("b3_downtime_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(cm.downtime_min) and exclude aborted calls.", b3),
    ]


# =============================================================================
# 14. MICROGRID ENERGY
# =============================================================================

_GRID_DDL = """CREATE TABLE substations (
    substation_id INTEGER PRIMARY KEY,
    substation_code TEXT NOT NULL,
    grid_zone TEXT NOT NULL,
    rated_mw REAL NOT NULL
);

CREATE TABLE tariffs (
    tariff_id INTEGER PRIMARY KEY,
    tariff_code TEXT NOT NULL,
    rate_per_kwh REAL NOT NULL,
    demand_charge REAL NOT NULL
);

CREATE TABLE generators (
    generator_id INTEGER PRIMARY KEY,
    substation_id INTEGER NOT NULL REFERENCES substations(substation_id),
    source_type TEXT NOT NULL,
    capacity_kw REAL NOT NULL,
    commissioned_date TEXT NOT NULL
);

CREATE TABLE meters (
    meter_id INTEGER PRIMARY KEY,
    substation_id INTEGER NOT NULL REFERENCES substations(substation_id),
    tariff_id INTEGER NOT NULL REFERENCES tariffs(tariff_id),
    meter_serial TEXT NOT NULL,
    customer_class TEXT NOT NULL
);

CREATE TABLE meter_readings (
    reading_id INTEGER PRIMARY KEY,
    meter_id INTEGER NOT NULL REFERENCES meters(meter_id),
    reading_date TEXT NOT NULL,
    kwh_consumed REAL NOT NULL,
    peak_kw REAL,
    quality_flag TEXT NOT NULL
);

CREATE TABLE outages (
    outage_id INTEGER PRIMARY KEY,
    substation_id INTEGER NOT NULL REFERENCES substations(substation_id),
    started_date TEXT NOT NULL,
    restored_date TEXT,
    duration_min INTEGER NOT NULL,
    cause_code TEXT NOT NULL
);

CREATE TABLE battery_cycles (
    cycle_id INTEGER PRIMARY KEY,
    substation_id INTEGER NOT NULL REFERENCES substations(substation_id),
    cycle_date TEXT NOT NULL,
    charged_kwh REAL NOT NULL,
    discharged_kwh REAL NOT NULL,
    efficiency_pct REAL
);"""


def _grid_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1414)
    sub_rows = [
        (1, f"SUB-A{seed % 7}", "Coastal", 24.0),
        (2, f"SUB-B{seed % 7}", "Coastal", 30.0),
        (3, f"SUB-C{seed % 7}", "Inland", 18.0),
        (4, f"SUB-D{seed % 7}", "Inland", 26.0),
        (5, f"SUB-E{seed % 7}", "Highland", 15.0),  # substation 5 gets zero outages & zero battery cycles
    ]
    tar_rows = [
        (1, "RES-TOU", round(0.16 + (seed % 4) * 0.01, 3), 12.0),
        (2, "COM-STD", round(0.13 + (seed % 4) * 0.01, 3), 45.0),
        (3, "IND-HV", round(0.09 + (seed % 4) * 0.01, 3), 120.0),
    ]
    gen_rows = []
    gid = 1
    for sid in range(1, 5):
        for src in ["solar", "wind", "gas_peaker"]:
            gen_rows.append((gid, sid, src, round(rng.uniform(450.0, 3500.0), 1), rand_date(rng, "2020-01-01", "2023-12-01")))
            gid += 1

    # Meters: meters 11, 12 have ZERO meter_readings
    meter_rows = []
    for mid in range(1, 13):
        sid = ((mid - 1) % 4) + 1 if mid <= 10 else 5
        tid = ((mid - 1) % 3) + 1
        ccls = ["residential", "commercial", "industrial"][tid - 1]
        meter_rows.append((mid, sid, tid, f"MTR-{seed % 9}-{mid:03d}", ccls))

    read_rows = []
    rid = 1
    tied_kwh = round(680.0 + (seed % 7) * 25.0, 2)
    for mid in range(1, 11):
        for j in range(rng.randint(5, 8)):
            rdate = rand_date(rng, "2024-01-15", "2025-12-05")
            kwh = tied_kwh if (mid in (2, 3) and j == 0) else round(rng.uniform(180.0, 2400.0), 2)
            pkw = None if rid % 4 == 0 else round(kwh / rng.uniform(12.0, 24.0), 2)
            qf = "invalid" if (j == 0 and mid % 3 == 0) else rng.choice(["verified", "verified", "verified", "estimated"])
            read_rows.append((rid, mid, rdate, kwh, pkw, qf))
            rid += 1

    # Outages & battery_cycles on substations 1..4 (fan-out when joined by substation_id!)
    out_rows = []
    bat_rows = []
    oid = 1
    bcid = 1
    for sid in range(1, 5):
        for j in range(rng.randint(4, 6)):
            sdate = rand_date(rng, "2024-01-15", "2025-11-25")
            rdate = None if oid % 4 == 0 else add_days(sdate, rng.randint(0, 3))
            out_rows.append((oid, sid, sdate, rdate, rng.randint(15, 240), rng.choice(["storm", "equipment", "overload", "vegetation"])))
            oid += 1
        for j in range(rng.randint(4, 6)):
            cdate = rand_date(rng, "2024-01-20", "2025-11-28")
            chg = round(rng.uniform(400.0, 1800.0), 2)
            dis = round(chg * rng.uniform(0.82, 0.94), 2)
            eff = None if bcid % 4 == 0 else round(100.0 * dis / chg, 2)
            bat_rows.append((bcid, sid, cdate, chg, dis, eff))
            bcid += 1

    return join_inserts([
        make_inserts("substations", ["substation_id", "substation_code", "grid_zone", "rated_mw"], sub_rows),
        make_inserts("tariffs", ["tariff_id", "tariff_code", "rate_per_kwh", "demand_charge"], tar_rows),
        make_inserts("generators", ["generator_id", "substation_id", "source_type", "capacity_kw", "commissioned_date"], gen_rows),
        make_inserts("meters", ["meter_id", "substation_id", "tariff_id", "meter_serial", "customer_class"], meter_rows),
        make_inserts("meter_readings", ["reading_id", "meter_id", "reading_date", "kwh_consumed", "peak_kw", "quality_flag"], read_rows),
        make_inserts("outages", ["outage_id", "substation_id", "started_date", "restored_date", "duration_min", "cause_code"], out_rows),
        make_inserts("battery_cycles", ["cycle_id", "substation_id", "cycle_date", "charged_kwh", "discharged_kwh", "efficiency_pct"], bat_rows),
    ])


def _grid_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_r = [3, 4, 3, 5, 3, 4, 3, 5][v % 8]
        return RenderedTask(
            question=(
                f"Report each tariff_code recording at least {min_r} non-invalid meter_readings dated spanning {w0}..{w1}. "
                f"Multiply kwh_consumed by rate_per_kwh for energy_bill_usd. "
                f"Output fields: tariff_code, reading_count, energy_bill_usd (2 decimal places). "
                f"Order highest energy_bill_usd first, breaking ties by tariff_code ascending."
            ),
            gold_sql=(
                f"SELECT t.tariff_code, COUNT(mr.reading_id) AS reading_count, "
                f"ROUND(SUM(mr.kwh_consumed * t.rate_per_kwh), 2) AS energy_bill_usd\n"
                f"FROM tariffs t\n"
                f"JOIN meters m ON m.tariff_id = t.tariff_id\n"
                f"JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
                f"WHERE mr.quality_flag != 'invalid' AND mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY t.tariff_id, t.tariff_code\n"
                f"HAVING COUNT(mr.reading_id) >= {min_r}\n"
                f"ORDER BY energy_bill_usd DESC, t.tariff_code ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_r}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For outages starting during {w0}..{w1} with a populated restored_date, compute distinct affected substations "
                f"and average restoration span in days (julianday(restored_date) - julianday(started_date)) per cause_code. "
                f"Output fields: cause_code, affected_substations, mean_restore_days (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT cause_code, COUNT(DISTINCT substation_id) AS affected_substations, "
                f"ROUND(AVG(julianday(restored_date) - julianday(started_date)), 2) AS mean_restore_days\n"
                f"FROM outages\n"
                f"WHERE restored_date IS NOT NULL AND started_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY cause_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For battery_cycles dated from {w0} through {w1}, count cycles with a non-null efficiency_pct and sum "
                f"discharged_kwh per grid_zone. Output fields: grid_zone, measured_cycles, total_discharged_kwh (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT s.grid_zone, COUNT(bc.efficiency_pct) AS measured_cycles, "
                f"ROUND(SUM(bc.discharged_kwh), 2) AS total_discharged_kwh\n"
                f"FROM substations s\n"
                f"JOIN battery_cycles bc ON bc.substation_id = s.substation_id\n"
                f"WHERE bc.cycle_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY s.grid_zone;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every meter alongside its total verified kwh_consumed during {w0}..{w1}, keeping silent meters at 0.0. "
                f"Output fields: meter_id, meter_serial, verified_kwh (2 decimal places). "
                f"Order highest verified_kwh first, ties by meter_id ascending."
            ),
            gold_sql=(
                f"SELECT m.meter_id, m.meter_serial, ROUND(COALESCE(SUM(mr.kwh_consumed), 0.0), 2) AS verified_kwh\n"
                f"FROM meters m\n"
                f"LEFT JOIN meter_readings mr ON mr.meter_id = m.meter_id AND mr.quality_flag = 'verified' "
                f"AND mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY m.meter_id, m.meter_serial\n"
                f"ORDER BY verified_kwh DESC, m.meter_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve substations experiencing zero outages starting spanning {w0} to {w1}. "
                f"Output fields: substation_id, substation_code, grid_zone."
            ),
            gold_sql=(
                f"SELECT s.substation_id, s.substation_code, s.grid_zone\n"
                f"FROM substations s\n"
                f"LEFT JOIN outages o ON o.substation_id = s.substation_id AND o.started_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE o.outage_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per customer_class, tabulate all meter_readings dated during {w0}..{w1}, invalid readings, "
                f"and invalid percentage (2 decimal places). "
                f"Output fields: customer_class, total_readings, invalid_readings, invalid_pct."
            ),
            gold_sql=(
                f"SELECT m.customer_class, COUNT(mr.reading_id) AS total_readings, "
                f"SUM(CASE WHEN mr.quality_flag = 'invalid' THEN 1 ELSE 0 END) AS invalid_readings, "
                f"ROUND(100.0 * SUM(CASE WHEN mr.quality_flag = 'invalid' THEN 1 ELSE 0 END) / NULLIF(COUNT(mr.reading_id), 0), 2) AS invalid_pct\n"
                f"FROM meters m\n"
                f"JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
                f"WHERE mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY m.customer_class;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every substation, report total outage duration_min (started_date in {w0}..{w1}) and total battery "
                f"discharged_kwh (cycle_date in {w0}..{w1}) without multiplying outage and battery rows together. "
                f"Output fields: substation_id, substation_code, outage_min, discharged_kwh (2 decimal places). Order by substation_id ascending."
            ),
            gold_sql=(
                f"WITH o_s AS (\n"
                f"    SELECT substation_id, SUM(duration_min) AS omin FROM outages "
                f"WHERE started_date BETWEEN '{w0}' AND '{w1}' GROUP BY substation_id\n"
                f"),\n"
                f"b_s AS (\n"
                f"    SELECT substation_id, SUM(discharged_kwh) AS dkwh FROM battery_cycles "
                f"WHERE cycle_date BETWEEN '{w0}' AND '{w1}' GROUP BY substation_id\n"
                f")\n"
                f"SELECT s.substation_id, s.substation_code, COALESCE(o.omin, 0) AS outage_min, "
                f"ROUND(COALESCE(b.dkwh, 0.0), 2) AS discharged_kwh\n"
                f"FROM substations s\n"
                f"LEFT JOIN o_s o ON o.substation_id = s.substation_id\n"
                f"LEFT JOIN b_s b ON b.substation_id = s.substation_id\n"
                f"ORDER BY s.substation_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to meters inside each grid_zone by total non-invalid kwh_consumed during {w0}..{w1}; "
                f"retain rows with zone_rank <= {top_k}. "
                f"Output fields: grid_zone, meter_id, total_kwh (2 decimal places), zone_rank. "
                f"Order by grid_zone ascending, zone_rank ascending, meter_id ascending."
            ),
            gold_sql=(
                f"WITH mk AS (\n"
                f"    SELECT s.grid_zone, m.meter_id, ROUND(SUM(mr.kwh_consumed), 2) AS total_kwh\n"
                f"    FROM substations s\n"
                f"    JOIN meters m ON m.substation_id = s.substation_id\n"
                f"    JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
                f"    WHERE mr.quality_flag != 'invalid' AND mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY s.grid_zone, m.meter_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT grid_zone, meter_id, total_kwh,\n"
                f"           DENSE_RANK() OVER (PARTITION BY grid_zone ORDER BY total_kwh DESC) AS zone_rank\n"
                f"    FROM mk\n"
                f")\n"
                f"SELECT grid_zone, meter_id, total_kwh, zone_rank\n"
                f"FROM rk\n"
                f"WHERE zone_rank <= {top_k}\n"
                f"ORDER BY grid_zone ASC, zone_rank ASC, meter_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly non-invalid kwh_consumed spanning {w0}..{w1}, appending prior-month kWh via LAG "
                f"and cumulative running kWh. Output fields: read_month, monthly_kwh, prior_kwh, running_kwh (2 decimal places). "
                f"Order chronologically by read_month ascending."
            ),
            gold_sql=(
                f"WITH mk AS (\n"
                f"    SELECT substr(reading_date, 1, 7) AS read_month, ROUND(SUM(kwh_consumed), 2) AS monthly_kwh\n"
                f"    FROM meter_readings\n"
                f"    WHERE quality_flag != 'invalid' AND reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(reading_date, 1, 7)\n"
                f")\n"
                f"SELECT read_month, monthly_kwh,\n"
                f"       LAG(monthly_kwh) OVER (ORDER BY read_month) AS prior_kwh,\n"
                f"       ROUND(SUM(monthly_kwh) OVER (ORDER BY read_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_kwh\n"
                f"FROM mk\n"
                f"ORDER BY read_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each customer_class's proportion of total non-invalid kwh_consumed during {w0}..{w1}. "
                f"Output fields: customer_class, class_kwh (2 decimal places), kwh_share_pct (2 decimal places). "
                f"Order highest class_kwh first, ties by customer_class ascending."
            ),
            gold_sql=(
                f"WITH ck AS (\n"
                f"    SELECT m.customer_class, SUM(mr.kwh_consumed) AS raw_kwh\n"
                f"    FROM meters m\n"
                f"    JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
                f"    WHERE mr.quality_flag != 'invalid' AND mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY m.customer_class\n"
                f")\n"
                f"SELECT customer_class, ROUND(raw_kwh, 2) AS class_kwh,\n"
                f"       ROUND(100.0 * raw_kwh / NULLIF(SUM(raw_kwh) OVER (), 0), 2) AS kwh_share_pct\n"
                f"FROM ck\n"
                f"ORDER BY class_kwh DESC, customer_class ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT s.substation_id, s.substation_code, COUNT(o.outage_id) AS outage_cnt\n"
            f"FROM substations s\n"
            f"LEFT JOIN outages o ON o.substation_id = s.substation_id\n"
            f"WHERE o.started_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.substation_id, s.substation_code\n"
            f"ORDER BY s.substation_id ASC;"
        )
        gold = (
            f"SELECT s.substation_id, s.substation_code, COUNT(o.outage_id) AS outage_cnt\n"
            f"FROM substations s\n"
            f"LEFT JOIN outages o ON o.substation_id = s.substation_id AND o.started_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.substation_id, s.substation_code\n"
            f"ORDER BY s.substation_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so substations experiencing zero outages starting spanning {w0}..{w1} "
                f"still appear with outage_cnt = 0. Output fields: substation_id, substation_code, outage_cnt. Order by substation_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT s.substation_id, SUM(o.duration_min) AS outage_min, ROUND(SUM(bc.discharged_kwh), 2) AS dis_kwh\n"
            f"FROM substations s\n"
            f"JOIN outages o ON o.substation_id = s.substation_id\n"
            f"JOIN battery_cycles bc ON bc.substation_id = s.substation_id\n"
            f"WHERE o.started_date BETWEEN '{w0}' AND '{w1}' AND bc.cycle_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.substation_id\n"
            f"ORDER BY s.substation_id ASC;"
        )
        gold = (
            f"WITH o_s AS (\n"
            f"    SELECT substation_id, SUM(duration_min) AS omin FROM outages WHERE started_date BETWEEN '{w0}' AND '{w1}' GROUP BY substation_id\n"
            f"),\n"
            f"b_s AS (\n"
            f"    SELECT substation_id, SUM(discharged_kwh) AS dkwh FROM battery_cycles WHERE cycle_date BETWEEN '{w0}' AND '{w1}' GROUP BY substation_id\n"
            f")\n"
            f"SELECT o_s.substation_id, o_s.omin AS outage_min, ROUND(b_s.dkwh, 2) AS dis_kwh\n"
            f"FROM o_s\n"
            f"JOIN b_s ON b_s.substation_id = o_s.substation_id\n"
            f"ORDER BY o_s.substation_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining outages with battery_cycles per substation during {w0}..{w1} "
                f"eliminates multiplicative overcounting in outage_min and dis_kwh. Output fields: substation_id, outage_min, dis_kwh. Order by substation_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT m.customer_class, COUNT(*) AS peak_readings\n"
            f"FROM meters m\n"
            f"JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
            f"WHERE mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY m.customer_class\n"
            f"ORDER BY m.customer_class ASC;"
        )
        gold = (
            f"SELECT m.customer_class, COUNT(mr.peak_kw) AS peak_readings\n"
            f"FROM meters m\n"
            f"JOIN meter_readings mr ON mr.meter_id = m.meter_id\n"
            f"WHERE mr.quality_flag != 'invalid' AND mr.reading_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY m.customer_class\n"
            f"ORDER BY m.customer_class ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so peak_readings tallies only non-invalid meter_readings dated spanning {w0}..{w1} "
                f"where peak_kw is populated. Output fields: customer_class, peak_readings. Order by customer_class ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_tariff_energy_bill", "moderate", "join_having", True, "Exclude invalid readings and multiply kwh_consumed by rate_per_kwh.", m1),
        TaskSpec("m2_outage_restore_span", "moderate", "date_arithmetic", False, "Filter restored_date IS NOT NULL and compute julianday difference.", m2),
        TaskSpec("m3_zone_battery_eff", "moderate", "filter_agg", False, "Use COUNT(bc.efficiency_pct) so NULL efficiency rows are not counted.", m3),
        TaskSpec("h1_meter_verified_left", "hard", "left_join_coalesce", True, "Keep silent meters via LEFT JOIN with quality_flag and date predicates in ON.", h1),
        TaskSpec("h2_outage_free_substations", "hard", "left_join_antijoin", False, "Anti-join substations against outages in window.", h2),
        TaskSpec("h3_class_invalid_pct", "hard", "conditional_agg", False, "Compute 100.0 * invalid_readings / NULLIF(total_readings, 0).", h3),
        TaskSpec("h4_substation_outage_battery", "hard", "preagg_fanout", True, "Pre-aggregate outages and battery_cycles per substation_id in separate CTEs.", h4),
        TaskSpec("x1_zone_meter_rank", "extra_hard", "window_cte", True, "Aggregate kWh per meter first, then DENSE_RANK by grid_zone.", x1),
        TaskSpec("x2_monthly_kwh_lag", "extra_hard", "window_lag_running", True, "Group readings by YYYY-MM month, then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_class_kwh_share", "extra_hard", "share_of_total", True, "Divide class_kwh by SUM(raw_kwh) OVER () for share.", x3),
        TaskSpec("b1_substation_left_where", "bug_repair", "bug_left_join_where", True, "Move outage date filter from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_outage_battery_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate outages and battery_cycles per substation_id before joining.", b2),
        TaskSpec("b3_peak_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(mr.peak_kw) and exclude invalid readings.", b3),
    ]


# =============================================================================
# 15. CLINICAL TRIALS
# =============================================================================

_TRIAL_DDL = """CREATE TABLE trial_sites (
    site_id INTEGER PRIMARY KEY,
    site_code TEXT NOT NULL,
    country_iso TEXT NOT NULL,
    target_enrollment INTEGER NOT NULL
);

CREATE TABLE protocols (
    protocol_id INTEGER PRIMARY KEY,
    protocol_code TEXT NOT NULL,
    phase_num INTEGER NOT NULL,
    target_dose_mg REAL NOT NULL
);

CREATE TABLE subjects (
    subject_id INTEGER PRIMARY KEY,
    site_id INTEGER NOT NULL REFERENCES trial_sites(site_id),
    protocol_id INTEGER NOT NULL REFERENCES protocols(protocol_id),
    subject_code TEXT NOT NULL,
    arm_label TEXT NOT NULL,
    enrolled_date TEXT NOT NULL,
    withdrawal_date TEXT
);

CREATE TABLE visits (
    visit_id INTEGER PRIMARY KEY,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    visit_date TEXT NOT NULL,
    visit_num INTEGER NOT NULL,
    visit_status TEXT NOT NULL
);

CREATE TABLE dosing_logs (
    dose_id INTEGER PRIMARY KEY,
    visit_id INTEGER NOT NULL REFERENCES visits(visit_id),
    administered_mg REAL NOT NULL,
    adherence_pct REAL
);

CREATE TABLE adverse_events (
    ae_id INTEGER PRIMARY KEY,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    onset_date TEXT NOT NULL,
    resolved_date TEXT,
    grade_level INTEGER NOT NULL,
    is_serious INTEGER NOT NULL
);

CREATE TABLE lab_markers (
    marker_id INTEGER PRIMARY KEY,
    visit_id INTEGER NOT NULL REFERENCES visits(visit_id),
    biomarker TEXT NOT NULL,
    reading_val REAL,
    out_of_range INTEGER NOT NULL
);"""


def _trial_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1515)
    site_rows = [
        (1, f"SITE-DK{seed % 5}", "DK", 40),
        (2, f"SITE-DE{seed % 5}", "DE", 50),
        (3, f"SITE-NL{seed % 5}", "NL", 35),
        (4, f"SITE-CH{seed % 5}", "CH", 45),
        (5, f"SITE-NO{seed % 5}", "NO", 30),  # site 5 has subjects with zero visits!
    ]
    prot_rows = [
        (1, "ONC-201", 2, 150.0),
        (2, "IMM-304", 3, 250.0),
        (3, "MET-210", 2, 100.0),
    ]

    # Subjects 13, 14 at site 5 get ZERO visits and ZERO adverse events
    subj_rows = []
    for sid in range(1, 15):
        site_id = ((sid - 1) % 4) + 1 if sid <= 12 else 5
        pid = ((sid - 1) % 3) + 1
        arm = "placebo" if sid % 3 == 0 else "active_drug"
        edate = rand_date(rng, "2023-10-01", "2024-03-01")
        wdate = rand_date(rng, "2025-04-01", "2025-10-01") if sid in (11,) else None
        subj_rows.append((sid, site_id, pid, f"SUBJ-{seed % 9}-{sid:03d}", arm, edate, wdate))

    vis_rows = []
    dose_rows = []
    ae_rows = []
    mk_rows = []
    vid = 1
    did = 1
    aeid = 1
    mkid = 1
    tied_mg = round(180.0 + (seed % 5) * 10.0, 1)
    for sid in range(1, 13):
        for vnum in range(1, rng.randint(5, 7)):
            vdate = rand_date(rng, "2024-01-15", "2025-11-25")
            st = "missed" if (vnum == 1 and sid % 3 == 0) else "completed"
            vis_rows.append((vid, sid, vdate, vnum, st))
            if st == "completed":
                # 1-2 dosing rows
                for k in range(rng.randint(1, 2)):
                    mg = tied_mg if (sid in (2, 3) and vnum == 2 and k == 0) else round(rng.uniform(75.0, 280.0), 1)
                    adh = None if did % 4 == 0 else round(rng.uniform(72.0, 100.0), 1)
                    dose_rows.append((did, vid, mg, adh))
                    did += 1
                # 1-2 lab_markers (fan-out with dosing_logs on visit_id!)
                for k in range(rng.randint(1, 2)):
                    rval = None if mkid % 4 == 0 else round(rng.uniform(1.2, 145.0), 2)
                    oor = 1 if (rval is not None and mkid % 3 == 0) else 0
                    mk_rows.append((mkid, vid, rng.choice(["CRP", "ALT", "IL6", "TNF"]), rval, oor))
                    mkid += 1
            vid += 1

        # 1-3 adverse events per subject 1..11
        if sid <= 11:
            for k in range(rng.randint(1, 3)):
                odate = rand_date(rng, "2024-02-01", "2025-11-15")
                rdate = None if aeid % 3 == 0 else add_days(odate, rng.randint(2, 18))
                grd = rng.randint(1, 4)
                ae_rows.append((aeid, sid, odate, rdate, grd, 1 if grd >= 3 else 0))
                aeid += 1

    return join_inserts([
        make_inserts("trial_sites", ["site_id", "site_code", "country_iso", "target_enrollment"], site_rows),
        make_inserts("protocols", ["protocol_id", "protocol_code", "phase_num", "target_dose_mg"], prot_rows),
        make_inserts("subjects", ["subject_id", "site_id", "protocol_id", "subject_code", "arm_label", "enrolled_date", "withdrawal_date"], subj_rows),
        make_inserts("visits", ["visit_id", "subject_id", "visit_date", "visit_num", "visit_status"], vis_rows),
        make_inserts("dosing_logs", ["dose_id", "visit_id", "administered_mg", "adherence_pct"], dose_rows),
        make_inserts("adverse_events", ["ae_id", "subject_id", "onset_date", "resolved_date", "grade_level", "is_serious"], ae_rows),
        make_inserts("lab_markers", ["marker_id", "visit_id", "biomarker", "reading_val", "out_of_range"], mk_rows),
    ])


def _trial_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_v = [3, 4, 3, 5, 3, 4, 3, 5][v % 8]
        return RenderedTask(
            question=(
                f"Report each protocol_code recording at least {min_v} completed visits dated spanning {w0}..{w1}. "
                f"Output fields: protocol_code, completed_visits, total_mg (sum of administered_mg, 2 decimal places). "
                f"Order highest total_mg first, ties by protocol_code ascending."
            ),
            gold_sql=(
                f"SELECT pr.protocol_code, COUNT(DISTINCT vi.visit_id) AS completed_visits, "
                f"ROUND(SUM(dl.administered_mg), 2) AS total_mg\n"
                f"FROM protocols pr\n"
                f"JOIN subjects su ON su.protocol_id = pr.protocol_id\n"
                f"JOIN visits vi ON vi.subject_id = su.subject_id\n"
                f"JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
                f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY pr.protocol_id, pr.protocol_code\n"
                f"HAVING COUNT(DISTINCT vi.visit_id) >= {min_v}\n"
                f"ORDER BY total_mg DESC, pr.protocol_code ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_v}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For adverse_events starting during {w0}..{w1} that have a populated resolved_date, calculate distinct "
                f"affected subjects and mean recovery days (julianday(resolved_date) - julianday(onset_date)) per arm_label. "
                f"Output fields: arm_label, affected_subjects, mean_recovery_days (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT su.arm_label, COUNT(DISTINCT ae.subject_id) AS affected_subjects, "
                f"ROUND(AVG(julianday(ae.resolved_date) - julianday(ae.onset_date)), 2) AS mean_recovery_days\n"
                f"FROM subjects su\n"
                f"JOIN adverse_events ae ON ae.subject_id = su.subject_id\n"
                f"WHERE ae.resolved_date IS NOT NULL AND ae.onset_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY su.arm_label;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For lab_markers drawn on completed visits dated from {w0} to {w1}, count markers with non-null reading_val "
                f"and compute average reading_val (2 decimal places) per biomarker. "
                f"Output fields: biomarker, valid_readings, mean_val."
            ),
            gold_sql=(
                f"SELECT lm.biomarker, COUNT(lm.reading_val) AS valid_readings, ROUND(AVG(lm.reading_val), 2) AS mean_val\n"
                f"FROM lab_markers lm\n"
                f"JOIN visits vi ON vi.visit_id = lm.visit_id\n"
                f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY lm.biomarker;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every subject alongside their cumulative administered_mg across completed visits during {w0}..{w1}, "
                f"keeping subjects with no completed visits at 0.0. "
                f"Output fields: subject_id, subject_code, cumulative_mg (2 decimal places). "
                f"Order highest cumulative_mg first, ties by subject_id ascending."
            ),
            gold_sql=(
                f"SELECT su.subject_id, su.subject_code, ROUND(COALESCE(SUM(dl.administered_mg), 0.0), 2) AS cumulative_mg\n"
                f"FROM subjects su\n"
                f"LEFT JOIN visits vi ON vi.subject_id = su.subject_id AND vi.visit_status = 'completed' "
                f"AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
                f"GROUP BY su.subject_id, su.subject_code\n"
                f"ORDER BY cumulative_mg DESC, su.subject_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve subjects reporting zero adverse_events with onset_date spanning {w0} to {w1}. "
                f"Output fields: subject_id, subject_code, arm_label."
            ),
            gold_sql=(
                f"SELECT su.subject_id, su.subject_code, su.arm_label\n"
                f"FROM subjects su\n"
                f"LEFT JOIN adverse_events ae ON ae.subject_id = su.subject_id AND ae.onset_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE ae.ae_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per trial site_code, tabulate all scheduled visits during {w0}..{w1}, missed visits, "
                f"and missed percentage (2 decimal places). Output fields: site_code, total_visits, missed_visits, missed_pct."
            ),
            gold_sql=(
                f"SELECT ts.site_code, COUNT(vi.visit_id) AS total_visits, "
                f"SUM(CASE WHEN vi.visit_status = 'missed' THEN 1 ELSE 0 END) AS missed_visits, "
                f"ROUND(100.0 * SUM(CASE WHEN vi.visit_status = 'missed' THEN 1 ELSE 0 END) / NULLIF(COUNT(vi.visit_id), 0), 2) AS missed_pct\n"
                f"FROM trial_sites ts\n"
                f"JOIN subjects su ON su.site_id = ts.site_id\n"
                f"JOIN visits vi ON vi.subject_id = su.subject_id\n"
                f"WHERE vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ts.site_id, ts.site_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each subject with completed visits spanning {w0}..{w1}, aggregate total administered_mg and count of "
                f"out_of_range lab_markers (= 1) across those visits while avoiding dosing-to-marker row fan-out. "
                f"Output fields: subject_id, subject_code, total_mg (2 decimal places), oor_markers. Order by subject_id ascending."
            ),
            gold_sql=(
                f"WITH dl_v AS (\n"
                f"    SELECT visit_id, SUM(administered_mg) AS mg_sum FROM dosing_logs GROUP BY visit_id\n"
                f"),\n"
                f"lm_v AS (\n"
                f"    SELECT visit_id, SUM(CASE WHEN out_of_range = 1 THEN 1 ELSE 0 END) AS oor_cnt FROM lab_markers GROUP BY visit_id\n"
                f")\n"
                f"SELECT su.subject_id, su.subject_code, ROUND(COALESCE(SUM(d.mg_sum), 0.0), 2) AS total_mg, "
                f"COALESCE(SUM(l.oor_cnt), 0) AS oor_markers\n"
                f"FROM subjects su\n"
                f"JOIN visits vi ON vi.subject_id = su.subject_id\n"
                f"LEFT JOIN dl_v d ON d.visit_id = vi.visit_id\n"
                f"LEFT JOIN lm_v l ON l.visit_id = vi.visit_id\n"
                f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY su.subject_id, su.subject_code\n"
                f"ORDER BY su.subject_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to subjects inside each protocol_code by total administered_mg across completed visits "
                f"dated during {w0}..{w1}; retain rows with proto_rank <= {top_k}. "
                f"Output fields: protocol_code, subject_id, total_mg (2 decimal places), proto_rank. "
                f"Order by protocol_code ascending, proto_rank ascending, subject_id ascending."
            ),
            gold_sql=(
                f"WITH sm AS (\n"
                f"    SELECT pr.protocol_code, su.subject_id, ROUND(SUM(dl.administered_mg), 2) AS total_mg\n"
                f"    FROM protocols pr\n"
                f"    JOIN subjects su ON su.protocol_id = pr.protocol_id\n"
                f"    JOIN visits vi ON vi.subject_id = su.subject_id\n"
                f"    JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
                f"    WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY pr.protocol_code, su.subject_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT protocol_code, subject_id, total_mg,\n"
                f"           DENSE_RANK() OVER (PARTITION BY protocol_code ORDER BY total_mg DESC) AS proto_rank\n"
                f"    FROM sm\n"
                f")\n"
                f"SELECT protocol_code, subject_id, total_mg, proto_rank\n"
                f"FROM rk\n"
                f"WHERE proto_rank <= {top_k}\n"
                f"ORDER BY protocol_code ASC, proto_rank ASC, subject_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly total administered_mg from completed visits dated spanning {w0}..{w1}, appending prior-month "
                f"dosage via LAG and cumulative running dosage. "
                f"Output fields: visit_month, monthly_mg, prior_mg, running_mg (2 decimal places). Order chronologically by visit_month ascending."
            ),
            gold_sql=(
                f"WITH mm AS (\n"
                f"    SELECT substr(vi.visit_date, 1, 7) AS visit_month, ROUND(SUM(dl.administered_mg), 2) AS monthly_mg\n"
                f"    FROM visits vi\n"
                f"    JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
                f"    WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(vi.visit_date, 1, 7)\n"
                f")\n"
                f"SELECT visit_month, monthly_mg,\n"
                f"       LAG(monthly_mg) OVER (ORDER BY visit_month) AS prior_mg,\n"
                f"       ROUND(SUM(monthly_mg) OVER (ORDER BY visit_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_mg\n"
                f"FROM mm\n"
                f"ORDER BY visit_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each trial site country_iso's proportion of total completed visits dated during {w0}..{w1}. "
                f"Output fields: country_iso, site_visits, visit_share_pct (2 decimal places). "
                f"Order highest site_visits first, ties by country_iso ascending."
            ),
            gold_sql=(
                f"WITH cv AS (\n"
                f"    SELECT ts.country_iso, COUNT(vi.visit_id) AS site_visits\n"
                f"    FROM trial_sites ts\n"
                f"    JOIN subjects su ON su.site_id = ts.site_id\n"
                f"    JOIN visits vi ON vi.subject_id = su.subject_id\n"
                f"    WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY ts.country_iso\n"
                f")\n"
                f"SELECT country_iso, site_visits,\n"
                f"       ROUND(100.0 * site_visits / NULLIF(SUM(site_visits) OVER (), 0), 2) AS visit_share_pct\n"
                f"FROM cv\n"
                f"ORDER BY site_visits DESC, country_iso ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT ts.site_id, ts.site_code, COUNT(vi.visit_id) AS comp_visits\n"
            f"FROM trial_sites ts\n"
            f"LEFT JOIN subjects su ON su.site_id = ts.site_id\n"
            f"LEFT JOIN visits vi ON vi.subject_id = su.subject_id\n"
            f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ts.site_id, ts.site_code\n"
            f"ORDER BY ts.site_id ASC;"
        )
        gold = (
            f"SELECT ts.site_id, ts.site_code, COUNT(vi.visit_id) AS comp_visits\n"
            f"FROM trial_sites ts\n"
            f"LEFT JOIN subjects su ON su.site_id = ts.site_id\n"
            f"LEFT JOIN visits vi ON vi.subject_id = su.subject_id AND vi.visit_status = 'completed' "
            f"AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ts.site_id, ts.site_code\n"
            f"ORDER BY ts.site_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so trial_sites having zero completed visits during {w0}..{w1} "
                f"still appear with comp_visits = 0. Output fields: site_id, site_code, comp_visits. Order by site_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT vi.subject_id, ROUND(SUM(dl.administered_mg), 2) AS mg_total, COUNT(lm.marker_id) AS marker_cnt\n"
            f"FROM visits vi\n"
            f"JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
            f"JOIN lab_markers lm ON lm.visit_id = vi.visit_id\n"
            f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY vi.subject_id\n"
            f"ORDER BY vi.subject_id ASC;"
        )
        gold = (
            f"WITH d_v AS (\n"
            f"    SELECT visit_id, SUM(administered_mg) AS mg FROM dosing_logs GROUP BY visit_id\n"
            f"),\n"
            f"m_v AS (\n"
            f"    SELECT visit_id, COUNT(marker_id) AS mcnt FROM lab_markers GROUP BY visit_id\n"
            f")\n"
            f"SELECT vi.subject_id, ROUND(SUM(d_v.mg), 2) AS mg_total, SUM(m_v.mcnt) AS marker_cnt\n"
            f"FROM visits vi\n"
            f"JOIN d_v ON d_v.visit_id = vi.visit_id\n"
            f"JOIN m_v ON m_v.visit_id = vi.visit_id\n"
            f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY vi.subject_id\n"
            f"ORDER BY vi.subject_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining dosing_logs with lab_markers per completed visit spanning {w0}..{w1} "
                f"eliminates multiplicative overcounting in mg_total and marker_cnt. Output fields: subject_id, mg_total, marker_cnt. Order by subject_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT su.arm_label, COUNT(*) AS adhered_doses\n"
            f"FROM subjects su\n"
            f"JOIN visits vi ON vi.subject_id = su.subject_id\n"
            f"JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
            f"WHERE vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY su.arm_label\n"
            f"ORDER BY su.arm_label ASC;"
        )
        gold = (
            f"SELECT su.arm_label, COUNT(dl.adherence_pct) AS adhered_doses\n"
            f"FROM subjects su\n"
            f"JOIN visits vi ON vi.subject_id = su.subject_id\n"
            f"JOIN dosing_logs dl ON dl.visit_id = vi.visit_id\n"
            f"WHERE vi.visit_status = 'completed' AND vi.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY su.arm_label\n"
            f"ORDER BY su.arm_label ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so adhered_doses tallies only dosing_logs on completed visits spanning {w0}..{w1} "
                f"where adherence_pct is populated. Output fields: arm_label, adhered_doses. Order by arm_label ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_protocol_dosage", "moderate", "join_having", True, "Use COUNT(DISTINCT visit_id) when multiple dosing logs exist per visit.", m1),
        TaskSpec("m2_arm_ae_recovery", "moderate", "date_arithmetic", False, "Filter resolved_date IS NOT NULL and compute julianday difference.", m2),
        TaskSpec("m3_biomarker_valid", "moderate", "filter_agg", False, "Use COUNT(lm.reading_val) so NULL readings are omitted.", m3),
        TaskSpec("h1_subject_mg_left", "hard", "left_join_coalesce", True, "Retain subjects without completed visits via LEFT JOIN with predicates in ON.", h1),
        TaskSpec("h2_ae_free_subjects", "hard", "left_join_antijoin", False, "Anti-join subjects against adverse_events in window.", h2),
        TaskSpec("h3_site_missed_pct", "hard", "conditional_agg", False, "Compute 100.0 * missed_visits / NULLIF(total_visits, 0).", h3),
        TaskSpec("h4_subject_mg_vs_markers", "hard", "preagg_fanout", True, "Pre-aggregate dosing_logs and lab_markers per visit_id before joining.", h4),
        TaskSpec("x1_protocol_subject_rank", "extra_hard", "window_cte", True, "Sum administered_mg per subject first, then DENSE_RANK by protocol_code.", x1),
        TaskSpec("x2_monthly_mg_lag", "extra_hard", "window_lag_running", True, "Aggregate monthly administered_mg then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_country_visit_share", "extra_hard", "share_of_total", True, "Divide site_visits by SUM(site_visits) OVER () for share.", x3),
        TaskSpec("b1_site_left_where", "bug_repair", "bug_left_join_where", True, "Move visit predicates from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_dose_marker_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate dosing_logs and lab_markers per visit_id before joining.", b2),
        TaskSpec("b3_adherence_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(dl.adherence_pct) and filter vi.visit_status = 'completed'.", b3),
    ]


EVAL_DOMAINS_A = [
    DomainSchema(
        domain="maritime_port",
        split="eval",
        description="Seaport vessels, berths, port calls, container manifests, customs holds, and STS cranes.",
        tables=("vessels", "berths", "cranes", "port_calls", "containers", "customs_holds", "crane_moves"),
        ddl=_PORT_DDL,
        generate_inserts=_port_inserts,
        tasks=tuple(_port_tasks()),
    ),
    DomainSchema(
        domain="microgrid_energy",
        split="eval",
        description="Distribution substations, renewable generators, smart meters, tariffs, outages, and battery storage.",
        tables=("substations", "tariffs", "generators", "meters", "meter_readings", "outages", "battery_cycles"),
        ddl=_GRID_DDL,
        generate_inserts=_grid_inserts,
        tasks=tuple(_grid_tasks()),
    ),
    DomainSchema(
        domain="clinical_trials",
        split="eval",
        description="Multi-center clinical trial sites, study protocols, enrolled subjects, dosing logs, AEs, and biomarkers.",
        tables=("trial_sites", "protocols", "subjects", "visits", "dosing_logs", "adverse_events", "lab_markers"),
        ddl=_TRIAL_DDL,
        generate_inserts=_trial_inserts,
        tasks=tuple(_trial_tasks()),
    ),
]
