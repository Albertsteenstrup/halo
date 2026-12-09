"""Held-out eval domains 16-18: municipal_transit, museum_conservation, brewery_batches."""
from __future__ import annotations

from typing import List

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
from competition_ft._eval_domains_a import EVAL_SHORT_WINDOWS, EVAL_WINDOWS


# =============================================================================
# 16. MUNICIPAL TRANSIT
# =============================================================================

_TRANSIT_DDL = """CREATE TABLE transit_lines (
    line_id INTEGER PRIMARY KEY,
    line_code TEXT NOT NULL,
    mode TEXT NOT NULL,
    zone_span INTEGER NOT NULL
);

CREATE TABLE stations (
    station_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL REFERENCES transit_lines(line_id),
    station_name TEXT NOT NULL,
    fare_zone INTEGER NOT NULL,
    has_elevator INTEGER NOT NULL
);

CREATE TABLE vehicles_tr (
    veh_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL REFERENCES transit_lines(line_id),
    fleet_code TEXT NOT NULL,
    passenger_cap INTEGER NOT NULL,
    in_service INTEGER NOT NULL
);

CREATE TABLE passes (
    pass_id INTEGER PRIMARY KEY,
    pass_type TEXT NOT NULL,
    rider_group TEXT,
    issued_date TEXT NOT NULL,
    price_usd REAL NOT NULL
);

CREATE TABLE trips_tr (
    trip_tr_id INTEGER PRIMARY KEY,
    veh_id INTEGER NOT NULL REFERENCES vehicles_tr(veh_id),
    service_date TEXT NOT NULL,
    scheduled_min INTEGER NOT NULL,
    actual_min INTEGER,
    run_status TEXT NOT NULL
);

CREATE TABLE fare_taps (
    tap_id INTEGER PRIMARY KEY,
    station_id INTEGER NOT NULL REFERENCES stations(station_id),
    pass_id INTEGER REFERENCES passes(pass_id),
    tap_date TEXT NOT NULL,
    fare_charged REAL NOT NULL,
    tap_result TEXT NOT NULL
);

CREATE TABLE service_alerts (
    alert_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL REFERENCES transit_lines(line_id),
    alert_date TEXT NOT NULL,
    cleared_date TEXT,
    impact_level TEXT NOT NULL,
    delay_min INTEGER NOT NULL
);"""


def _transit_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1616)
    line_rows = [
        (1, "M1-Red", "metro", 3),
        (2, "M2-Blue", "metro", 4),
        (3, "T1-Tram", "tram", 2),
        (4, "B9-Express", "bus", 3),
        (5, "F1-Ferry", "ferry", 2),  # line 5 gets zero service_alerts and zero vehicles!
    ]
    st_rows = []
    sid = 1
    for lid in range(1, 5):
        for k in range(3):
            st_rows.append((sid, lid, f"Station-L{lid}-{k + 1}-{seed % 5}", (k % 3) + 1, 1 if sid % 3 != 0 else 0))
            sid += 1
    st_rows.append((sid, 5, f"Pier-North-{seed % 5}", 1, 1))  # station 13 gets zero fare_taps!

    veh_rows = []
    vid = 1
    for lid in range(1, 5):
        for k in range(2):
            veh_rows.append((vid, lid, f"TRV-{lid}{k + 1}-{seed % 7}", rng.choice([120, 240, 420]), 1))
            vid += 1
    veh_rows.append((vid, 4, f"TRV-RES-{seed % 7}", 110, 0))  # vehicle 9 gets zero trips!

    pass_rows = []
    for pid in range(1, 13):
        rg = None if pid in (2, 7) else rng.choice(["commuter", "student", "senior"])
        ptype = rng.choice(["monthly", "weekly", "payg"])
        pass_rows.append((pid, ptype, rg, rand_date(rng, "2023-11-01", "2024-04-01"), rng.choice([25.0, 65.0, 95.0])))

    trip_rows = []
    tap_rows = []
    al_rows = []
    trid = 1
    tpid = 1
    alid = 1
    tied_fare = round(3.25 + (seed % 4) * 0.25, 2)
    for v_id in range(1, 9):
        for j in range(rng.randint(5, 8)):
            sdate = rand_date(rng, "2024-01-15", "2025-11-28")
            st = "cancelled" if (j == 0 and v_id % 3 == 0) else "completed"
            smin = rng.randint(25, 65)
            amin = None if (st == "cancelled" or trid % 5 == 0) else smin + rng.randint(-2, 18)
            trip_rows.append((trid, v_id, sdate, smin, amin, st))
            trid += 1

    # Fare taps on stations 1..12 (station 13 has zero taps; passes 11, 12 have zero taps)
    for st_id in range(1, 13):
        for j in range(rng.randint(5, 9)):
            tdate = rand_date(rng, "2024-01-15", "2025-11-28")
            pid = None if tpid % 5 == 0 else rng.randint(1, 10)
            fare = tied_fare if (st_id in (2, 3) and j == 0) else round(rng.choice([2.25, 2.75, 3.50, 4.25, 5.00]), 2)
            res = "rejected" if (j == 0 and st_id % 3 == 0) else "accepted"
            tap_rows.append((tpid, st_id, pid, tdate, fare, res))
            tpid += 1

    # Service alerts on lines 1..4 (fan-out with fare_taps on line_id!)
    for lid in range(1, 5):
        for j in range(rng.randint(4, 6)):
            adate = rand_date(rng, "2024-01-20", "2025-11-20")
            cdate = None if alid % 3 == 0 else add_days(adate, rng.randint(0, 2))
            al_rows.append((alid, lid, adate, cdate, rng.choice(["minor", "major", "critical"]), rng.randint(8, 95)))
            alid += 1

    return join_inserts([
        make_inserts("transit_lines", ["line_id", "line_code", "mode", "zone_span"], line_rows),
        make_inserts("stations", ["station_id", "line_id", "station_name", "fare_zone", "has_elevator"], st_rows),
        make_inserts("vehicles_tr", ["veh_id", "line_id", "fleet_code", "passenger_cap", "in_service"], veh_rows),
        make_inserts("passes", ["pass_id", "pass_type", "rider_group", "issued_date", "price_usd"], pass_rows),
        make_inserts("trips_tr", ["trip_tr_id", "veh_id", "service_date", "scheduled_min", "actual_min", "run_status"], trip_rows),
        make_inserts("fare_taps", ["tap_id", "station_id", "pass_id", "tap_date", "fare_charged", "tap_result"], tap_rows),
        make_inserts("service_alerts", ["alert_id", "line_id", "alert_date", "cleared_date", "impact_level", "delay_min"], al_rows),
    ])


def _transit_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_t = [4, 5, 4, 6, 4, 5, 4, 6][v % 8]
        return RenderedTask(
            question=(
                f"Report each transit line_code recording at least {min_t} accepted fare_taps dated spanning {w0}..{w1}. "
                f"Output fields: line_code, accepted_taps, fare_total (2 decimal places). "
                f"Order highest fare_total first, ties by line_code ascending."
            ),
            gold_sql=(
                f"SELECT tl.line_code, COUNT(ft.tap_id) AS accepted_taps, ROUND(SUM(ft.fare_charged), 2) AS fare_total\n"
                f"FROM transit_lines tl\n"
                f"JOIN stations st ON st.line_id = tl.line_id\n"
                f"JOIN fare_taps ft ON ft.station_id = st.station_id\n"
                f"WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY tl.line_id, tl.line_code\n"
                f"HAVING COUNT(ft.tap_id) >= {min_t}\n"
                f"ORDER BY fare_total DESC, tl.line_code ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_t}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For completed trips_tr running during {w0}..{w1} where actual_min is populated, calculate average schedule "
                f"overrun (actual_min - scheduled_min) per transit mode. "
                f"Output fields: mode, timed_runs, mean_overrun_min (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT tl.mode, COUNT(tr.actual_min) AS timed_runs, "
                f"ROUND(AVG(tr.actual_min - tr.scheduled_min), 2) AS mean_overrun_min\n"
                f"FROM transit_lines tl\n"
                f"JOIN vehicles_tr v ON v.line_id = tl.line_id\n"
                f"JOIN trips_tr tr ON tr.veh_id = v.veh_id\n"
                f"WHERE tr.run_status = 'completed' AND tr.actual_min IS NOT NULL "
                f"AND tr.service_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY tl.mode;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For accepted fare_taps linked to passes having a non-null rider_group dated from {w0} through {w1}, "
                f"tally distinct passes and total fare_charged per rider_group. "
                f"Output fields: rider_group, active_passes, fare_sum (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT p.rider_group, COUNT(DISTINCT p.pass_id) AS active_passes, ROUND(SUM(ft.fare_charged), 2) AS fare_sum\n"
                f"FROM passes p\n"
                f"JOIN fare_taps ft ON ft.pass_id = p.pass_id\n"
                f"WHERE p.rider_group IS NOT NULL AND ft.tap_result = 'accepted' "
                f"AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY p.rider_group;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every station alongside its total accepted fare_charged during {w0}..{w1}, keeping silent stations at 0.0. "
                f"Output fields: station_id, station_name, station_fare (2 decimal places). "
                f"Order highest station_fare first, ties by station_id ascending."
            ),
            gold_sql=(
                f"SELECT st.station_id, st.station_name, ROUND(COALESCE(SUM(ft.fare_charged), 0.0), 2) AS station_fare\n"
                f"FROM stations st\n"
                f"LEFT JOIN fare_taps ft ON ft.station_id = st.station_id AND ft.tap_result = 'accepted' "
                f"AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY st.station_id, st.station_name\n"
                f"ORDER BY station_fare DESC, st.station_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve transit passes that logged zero accepted fare_taps spanning {w0} to {w1}. "
                f"Output fields: pass_id, pass_type, price_usd."
            ),
            gold_sql=(
                f"SELECT p.pass_id, p.pass_type, p.price_usd\n"
                f"FROM passes p\n"
                f"LEFT JOIN fare_taps ft ON ft.pass_id = p.pass_id AND ft.tap_result = 'accepted' "
                f"AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE ft.tap_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per transit mode, tabulate all scheduled trips_tr running spanning {w0}..{w1}, cancelled trips, "
                f"and cancellation percentage (2 decimal places). Output fields: mode, total_runs, cancelled_runs, cancel_pct."
            ),
            gold_sql=(
                f"SELECT tl.mode, COUNT(tr.trip_tr_id) AS total_runs, "
                f"SUM(CASE WHEN tr.run_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_runs, "
                f"ROUND(100.0 * SUM(CASE WHEN tr.run_status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(tr.trip_tr_id), 0), 2) AS cancel_pct\n"
                f"FROM transit_lines tl\n"
                f"JOIN vehicles_tr v ON v.line_id = tl.line_id\n"
                f"JOIN trips_tr tr ON tr.veh_id = v.veh_id\n"
                f"WHERE tr.service_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY tl.mode;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every transit_line, report total accepted fare_charged (tap_date in {w0}..{w1}) and total service_alert "
                f"delay_min (alert_date in {w0}..{w1}) without multiplying fare_taps and service_alerts rows together. "
                f"Output fields: line_id, line_code, fare_total (2 decimal places), alert_delay_min. Order by line_id ascending."
            ),
            gold_sql=(
                f"WITH ft_l AS (\n"
                f"    SELECT st.line_id, SUM(ft.fare_charged) AS fsum\n"
                f"    FROM stations st JOIN fare_taps ft ON ft.station_id = st.station_id\n"
                f"    WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY st.line_id\n"
                f"),\n"
                f"al_l AS (\n"
                f"    SELECT line_id, SUM(delay_min) AS dsum FROM service_alerts "
                f"WHERE alert_date BETWEEN '{w0}' AND '{w1}' GROUP BY line_id\n"
                f")\n"
                f"SELECT tl.line_id, tl.line_code, ROUND(COALESCE(f.fsum, 0.0), 2) AS fare_total, "
                f"COALESCE(a.dsum, 0) AS alert_delay_min\n"
                f"FROM transit_lines tl\n"
                f"LEFT JOIN ft_l f ON f.line_id = tl.line_id\n"
                f"LEFT JOIN al_l a ON a.line_id = tl.line_id\n"
                f"ORDER BY tl.line_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to stations inside every transit line_code by accepted fare_charged during {w0}..{w1}; "
                f"retain rows with line_rank <= {top_k}. "
                f"Output fields: line_code, station_id, fare_total (2 decimal places), line_rank. "
                f"Order by line_code ascending, line_rank ascending, station_id ascending."
            ),
            gold_sql=(
                f"WITH sf AS (\n"
                f"    SELECT tl.line_code, st.station_id, ROUND(SUM(ft.fare_charged), 2) AS fare_total\n"
                f"    FROM transit_lines tl\n"
                f"    JOIN stations st ON st.line_id = tl.line_id\n"
                f"    JOIN fare_taps ft ON ft.station_id = st.station_id\n"
                f"    WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY tl.line_code, st.station_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT line_code, station_id, fare_total,\n"
                f"           DENSE_RANK() OVER (PARTITION BY line_code ORDER BY fare_total DESC) AS line_rank\n"
                f"    FROM sf\n"
                f")\n"
                f"SELECT line_code, station_id, fare_total, line_rank\n"
                f"FROM rk\n"
                f"WHERE line_rank <= {top_k}\n"
                f"ORDER BY line_code ASC, line_rank ASC, station_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly accepted fare revenue spanning {w0}..{w1}, appending prior-month revenue via LAG "
                f"and cumulative running revenue. Output fields: tap_month, monthly_fare, prior_fare, running_fare (2 decimal places). "
                f"Order chronologically by tap_month ascending."
            ),
            gold_sql=(
                f"WITH mf AS (\n"
                f"    SELECT substr(tap_date, 1, 7) AS tap_month, ROUND(SUM(fare_charged), 2) AS monthly_fare\n"
                f"    FROM fare_taps\n"
                f"    WHERE tap_result = 'accepted' AND tap_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(tap_date, 1, 7)\n"
                f")\n"
                f"SELECT tap_month, monthly_fare,\n"
                f"       LAG(monthly_fare) OVER (ORDER BY tap_month) AS prior_fare,\n"
                f"       ROUND(SUM(monthly_fare) OVER (ORDER BY tap_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_fare\n"
                f"FROM mf\n"
                f"ORDER BY tap_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each transit mode's proportion of total service_alert delay_min dated during {w0}..{w1}. "
                f"Output fields: mode, mode_delay_min, delay_share_pct (2 decimal places). "
                f"Order highest mode_delay_min first, ties by mode ascending."
            ),
            gold_sql=(
                f"WITH md AS (\n"
                f"    SELECT tl.mode, SUM(sa.delay_min) AS mode_delay_min\n"
                f"    FROM transit_lines tl\n"
                f"    JOIN service_alerts sa ON sa.line_id = tl.line_id\n"
                f"    WHERE sa.alert_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY tl.mode\n"
                f")\n"
                f"SELECT mode, mode_delay_min,\n"
                f"       ROUND(100.0 * mode_delay_min / NULLIF(SUM(mode_delay_min) OVER (), 0), 2) AS delay_share_pct\n"
                f"FROM md\n"
                f"ORDER BY mode_delay_min DESC, mode ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT v.veh_id, v.fleet_code, COUNT(tr.trip_tr_id) AS done_runs\n"
            f"FROM vehicles_tr v\n"
            f"LEFT JOIN trips_tr tr ON tr.veh_id = v.veh_id\n"
            f"WHERE tr.run_status = 'completed' AND tr.service_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.veh_id, v.fleet_code\n"
            f"ORDER BY v.veh_id ASC;"
        )
        gold = (
            f"SELECT v.veh_id, v.fleet_code, COUNT(tr.trip_tr_id) AS done_runs\n"
            f"FROM vehicles_tr v\n"
            f"LEFT JOIN trips_tr tr ON tr.veh_id = v.veh_id AND tr.run_status = 'completed' "
            f"AND tr.service_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.veh_id, v.fleet_code\n"
            f"ORDER BY v.veh_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so vehicles_tr logging zero completed runs during {w0}..{w1} "
                f"still appear with done_runs = 0. Output fields: veh_id, fleet_code, done_runs. Order by veh_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT tl.line_id, ROUND(SUM(ft.fare_charged), 2) AS fare_sum, SUM(sa.delay_min) AS delay_sum\n"
            f"FROM transit_lines tl\n"
            f"JOIN stations st ON st.line_id = tl.line_id\n"
            f"JOIN fare_taps ft ON ft.station_id = st.station_id\n"
            f"JOIN service_alerts sa ON sa.line_id = tl.line_id\n"
            f"WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}' "
            f"AND sa.alert_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY tl.line_id\n"
            f"ORDER BY tl.line_id ASC;"
        )
        gold = (
            f"WITH ft_l AS (\n"
            f"    SELECT st.line_id, SUM(ft.fare_charged) AS fsum\n"
            f"    FROM stations st JOIN fare_taps ft ON ft.station_id = st.station_id\n"
            f"    WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY st.line_id\n"
            f"),\n"
            f"al_l AS (\n"
            f"    SELECT line_id, SUM(delay_min) AS dsum FROM service_alerts WHERE alert_date BETWEEN '{w0}' AND '{w1}' GROUP BY line_id\n"
            f")\n"
            f"SELECT ft_l.line_id, ROUND(ft_l.fsum, 2) AS fare_sum, al_l.dsum AS delay_sum\n"
            f"FROM ft_l\n"
            f"JOIN al_l ON al_l.line_id = ft_l.line_id\n"
            f"ORDER BY ft_l.line_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining fare_taps with service_alerts per transit line spanning {w0}..{w1} "
                f"eliminates multiplicative overcounting in fare_sum and delay_sum. Output fields: line_id, fare_sum, delay_sum. Order by line_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT tl.line_code, COUNT(*) AS pass_taps\n"
            f"FROM transit_lines tl\n"
            f"JOIN stations st ON st.line_id = tl.line_id\n"
            f"JOIN fare_taps ft ON ft.station_id = st.station_id\n"
            f"WHERE ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY tl.line_code\n"
            f"ORDER BY tl.line_code ASC;"
        )
        gold = (
            f"SELECT tl.line_code, COUNT(ft.pass_id) AS pass_taps\n"
            f"FROM transit_lines tl\n"
            f"JOIN stations st ON st.line_id = tl.line_id\n"
            f"JOIN fare_taps ft ON ft.station_id = st.station_id\n"
            f"WHERE ft.tap_result = 'accepted' AND ft.tap_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY tl.line_code\n"
            f"ORDER BY tl.line_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so pass_taps tallies only accepted fare_taps dated spanning {w0}..{w1} "
                f"where pass_id is populated. Output fields: line_code, pass_taps. Order by line_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_line_fare_total", "moderate", "join_having", True, "Filter accepted fare_taps before grouping by transit line.", m1),
        TaskSpec("m2_mode_overrun", "moderate", "date_arithmetic", False, "Filter completed runs and non-null actual_min before averaging overrun.", m2),
        TaskSpec("m3_rider_group_passes", "moderate", "null_distinct_having", False, "Filter rider_group IS NOT NULL and use COUNT(DISTINCT pass_id).", m3),
        TaskSpec("h1_station_fare_left", "hard", "left_join_coalesce", True, "Keep silent stations via LEFT JOIN with tap filters in ON.", h1),
        TaskSpec("h2_unused_passes", "hard", "left_join_antijoin", False, "Anti-join passes against accepted fare_taps in window.", h2),
        TaskSpec("h3_mode_cancel_pct", "hard", "conditional_agg", False, "Compute 100.0 * cancelled_runs / NULLIF(total_runs, 0).", h3),
        TaskSpec("h4_line_fare_vs_alerts", "hard", "preagg_fanout", True, "Pre-aggregate fare_taps and service_alerts per line_id in separate CTEs.", h4),
        TaskSpec("x1_line_station_rank", "extra_hard", "window_cte", True, "Aggregate accepted fare per station first, then DENSE_RANK by line_code.", x1),
        TaskSpec("x2_monthly_fare_lag", "extra_hard", "window_lag_running", True, "Aggregate monthly accepted fare then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_mode_delay_share", "extra_hard", "share_of_total", True, "Divide mode_delay_min by SUM(mode_delay_min) OVER () for share.", x3),
        TaskSpec("b1_vehicle_left_where", "bug_repair", "bug_left_join_where", True, "Move trips_tr predicates from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_tap_alert_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate fare_taps and service_alerts per line_id before joining.", b2),
        TaskSpec("b3_pass_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(ft.pass_id) and filter ft.tap_result = 'accepted'.", b3),
    ]


# =============================================================================
# 17. MUSEUM CONSERVATION
# =============================================================================

_MUSEUM_DDL = """CREATE TABLE galleries (
    gallery_id INTEGER PRIMARY KEY,
    gallery_name TEXT NOT NULL,
    wing TEXT NOT NULL,
    climate_controlled INTEGER NOT NULL
);

CREATE TABLE artists (
    artist_id INTEGER PRIMARY KEY,
    artist_name TEXT NOT NULL,
    nationality TEXT NOT NULL,
    movement TEXT
);

CREATE TABLE artworks (
    artwork_id INTEGER PRIMARY KEY,
    artist_id INTEGER NOT NULL REFERENCES artists(artist_id),
    gallery_id INTEGER REFERENCES galleries(gallery_id),
    catalog_num TEXT NOT NULL,
    medium TEXT NOT NULL,
    insured_value_usd REAL NOT NULL
);

CREATE TABLE exhibitions (
    exhibition_id INTEGER PRIMARY KEY,
    gallery_id INTEGER NOT NULL REFERENCES galleries(gallery_id),
    title TEXT NOT NULL,
    open_date TEXT NOT NULL,
    close_date TEXT NOT NULL,
    visitor_count INTEGER NOT NULL
);

CREATE TABLE loans (
    loan_id INTEGER PRIMARY KEY,
    artwork_id INTEGER NOT NULL REFERENCES artworks(artwork_id),
    borrowing_inst TEXT NOT NULL,
    ship_out_date TEXT NOT NULL,
    return_date TEXT,
    loan_fee_usd REAL NOT NULL,
    loan_status TEXT NOT NULL
);

CREATE TABLE condition_reports (
    report_id INTEGER PRIMARY KEY,
    artwork_id INTEGER NOT NULL REFERENCES artworks(artwork_id),
    inspected_date TEXT NOT NULL,
    condition_grade INTEGER,
    humidity_pct REAL
);

CREATE TABLE treatments (
    treatment_id INTEGER PRIMARY KEY,
    artwork_id INTEGER NOT NULL REFERENCES artworks(artwork_id),
    started_date TEXT NOT NULL,
    completed_date TEXT,
    treatment_type TEXT NOT NULL,
    material_cost REAL NOT NULL,
    status TEXT NOT NULL
);"""


def _museum_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1717)
    gal_rows = [
        (1, "Renaissance Hall", "NorthWing", 1),
        (2, "Modern Pavilion", "WestWing", 1),
        (3, "Sculpture Court", "EastWing", 0),
        (4, "Prints Cabinet", "NorthWing", 1),
        (5, "Vault Annex", "SouthWing", 1),  # gallery 5 gets zero exhibitions!
    ]
    nats = ["Italian", "Dutch", "French", "Japanese"]
    movs = ["Baroque", "Impressionism", "Modernism", None]
    artst_rows = []
    for aid in range(1, 9):
        mov = None if aid in (2, 7) else movs[(aid - 1) % 3]
        artst_rows.append((aid, f"Artist-{seed % 9}-{aid:02d}", nats[(aid - 1) % 4], mov))

    # Artworks 13, 14 get ZERO loans and ZERO treatments
    work_rows = []
    meds = ["oil_canvas", "bronze", "etching", "ceramic"]
    for wid in range(1, 15):
        gid = None if wid == 14 else ((wid - 1) % 4) + 1
        val = round(rng.uniform(45000.0, 950000.0), 2)
        work_rows.append((wid, ((wid - 1) % 8) + 1, gid, f"CAT-{seed % 7}{wid:04d}", meds[(wid - 1) % 4], val))

    exh_rows = []
    eid = 1
    for gid in range(1, 5):
        for j in range(3):
            odate = rand_date(rng, "2024-01-15", "2025-09-15")
            exh_rows.append((eid, gid, f"Show-{gid}-{j + 1}-S{seed % 5}", odate, add_days(odate, rng.randint(45, 110)), rng.randint(3500, 42000)))
            eid += 1

    loan_rows = []
    rep_rows = []
    trt_rows = []
    lnid = 1
    rpid = 1
    trid = 1
    tied_fee = round(6500.0 + (seed % 5) * 250.0, 2)
    for wid in range(1, 13):
        for j in range(rng.randint(2, 4)):
            sdate = rand_date(rng, "2024-01-20", "2025-11-15")
            st = "cancelled" if (j == 0 and wid % 3 == 0) else rng.choice(["returned", "returned", "on_loan"])
            rdate = add_days(sdate, rng.randint(25, 120)) if st == "returned" else None
            fee = tied_fee if (wid in (2, 3) and j == 0) else round(rng.uniform(2200.0, 18500.0), 2)
            loan_rows.append((lnid, wid, rng.choice(["Louvre", "Prado", "Met", "Tate", "Rijksmuseum"]), sdate, rdate, fee, st))
            lnid += 1

        for j in range(rng.randint(2, 4)):
            idate = rand_date(rng, "2024-01-15", "2025-11-25")
            grd = None if rpid % 4 == 0 else rng.randint(1, 5)
            hum = round(rng.uniform(42.0, 58.0), 1)
            rep_rows.append((rpid, wid, idate, grd, hum))
            rpid += 1

        # Multiple treatments per artwork (fan-out with loans on artwork_id!)
        for j in range(rng.randint(2, 3)):
            sdate = rand_date(rng, "2024-01-20", "2025-11-15")
            st = "cancelled" if (j == 0 and wid % 4 == 0) else rng.choice(["completed", "completed", "in_progress"])
            cdate = add_days(sdate, rng.randint(5, 35)) if st == "completed" else None
            trt_rows.append((trid, wid, sdate, cdate, rng.choice(["varnish_clean", "frame_repair", "pigment_stabilize"]), round(rng.uniform(450.0, 6200.0), 2), st))
            trid += 1

    return join_inserts([
        make_inserts("galleries", ["gallery_id", "gallery_name", "wing", "climate_controlled"], gal_rows),
        make_inserts("artists", ["artist_id", "artist_name", "nationality", "movement"], artst_rows),
        make_inserts("artworks", ["artwork_id", "artist_id", "gallery_id", "catalog_num", "medium", "insured_value_usd"], work_rows),
        make_inserts("exhibitions", ["exhibition_id", "gallery_id", "title", "open_date", "close_date", "visitor_count"], exh_rows),
        make_inserts("loans", ["loan_id", "artwork_id", "borrowing_inst", "ship_out_date", "return_date", "loan_fee_usd", "loan_status"], loan_rows),
        make_inserts("condition_reports", ["report_id", "artwork_id", "inspected_date", "condition_grade", "humidity_pct"], rep_rows),
        make_inserts("treatments", ["treatment_id", "artwork_id", "started_date", "completed_date", "treatment_type", "material_cost", "status"], trt_rows),
    ])


def _museum_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_l = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Report each artwork medium recording at least {min_l} non-cancelled loans shipped out spanning {w0}..{w1}. "
                f"Output fields: medium, loan_count, total_loan_fees (2 decimal places). "
                f"Order highest total_loan_fees first, ties by medium ascending."
            ),
            gold_sql=(
                f"SELECT aw.medium, COUNT(ln.loan_id) AS loan_count, ROUND(SUM(ln.loan_fee_usd), 2) AS total_loan_fees\n"
                f"FROM artworks aw\n"
                f"JOIN loans ln ON ln.artwork_id = aw.artwork_id\n"
                f"WHERE ln.loan_status != 'cancelled' AND ln.ship_out_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY aw.medium\n"
                f"HAVING COUNT(ln.loan_id) >= {min_l}\n"
                f"ORDER BY total_loan_fees DESC, aw.medium ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_l}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For completed conservation treatments starting during {w0}..{w1} where completed_date is populated, "
                f"compute mean treatment duration in days (julianday(completed_date) - julianday(started_date)) per treatment_type. "
                f"Output fields: treatment_type, completed_cnt, mean_days (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT treatment_type, COUNT(treatment_id) AS completed_cnt, "
                f"ROUND(AVG(julianday(completed_date) - julianday(started_date)), 2) AS mean_days\n"
                f"FROM treatments\n"
                f"WHERE status = 'completed' AND completed_date IS NOT NULL AND started_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY treatment_type;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For condition_reports dated from {w0} through {w1} on artworks by artists with a populated movement, "
                f"tally graded reports (non-null condition_grade) and average condition_grade (2 decimal places) per movement. "
                f"Output fields: movement, graded_reports, mean_grade."
            ),
            gold_sql=(
                f"SELECT ar.movement, COUNT(cr.condition_grade) AS graded_reports, ROUND(AVG(cr.condition_grade), 2) AS mean_grade\n"
                f"FROM artists ar\n"
                f"JOIN artworks aw ON aw.artist_id = ar.artist_id\n"
                f"JOIN condition_reports cr ON cr.artwork_id = aw.artwork_id\n"
                f"WHERE ar.movement IS NOT NULL AND cr.inspected_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ar.movement;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every artwork alongside its cumulative non-cancelled loan_fee_usd shipped out during {w0}..{w1}, "
                f"keeping unloaned artworks at 0.0. "
                f"Output fields: artwork_id, catalog_num, total_fees (2 decimal places). "
                f"Order highest total_fees first, ties by artwork_id ascending."
            ),
            gold_sql=(
                f"SELECT aw.artwork_id, aw.catalog_num, ROUND(COALESCE(SUM(ln.loan_fee_usd), 0.0), 2) AS total_fees\n"
                f"FROM artworks aw\n"
                f"LEFT JOIN loans ln ON ln.artwork_id = aw.artwork_id AND ln.loan_status != 'cancelled' "
                f"AND ln.ship_out_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY aw.artwork_id, aw.catalog_num\n"
                f"ORDER BY total_fees DESC, aw.artwork_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve artworks undergoing zero non-cancelled conservation treatments starting spanning {w0} to {w1}. "
                f"Output fields: artwork_id, catalog_num, medium."
            ),
            gold_sql=(
                f"SELECT aw.artwork_id, aw.catalog_num, aw.medium\n"
                f"FROM artworks aw\n"
                f"LEFT JOIN treatments tr ON tr.artwork_id = aw.artwork_id AND tr.status != 'cancelled' "
                f"AND tr.started_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE tr.treatment_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per artist nationality, tabulate all loans shipped out during {w0}..{w1}, cancelled loans, "
                f"and cancel proportion percentage (2 decimal places). Output fields: nationality, all_loans, cancelled_loans, cancel_pct."
            ),
            gold_sql=(
                f"SELECT ar.nationality, COUNT(ln.loan_id) AS all_loans, "
                f"SUM(CASE WHEN ln.loan_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_loans, "
                f"ROUND(100.0 * SUM(CASE WHEN ln.loan_status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(ln.loan_id), 0), 2) AS cancel_pct\n"
                f"FROM artists ar\n"
                f"JOIN artworks aw ON aw.artist_id = ar.artist_id\n"
                f"JOIN loans ln ON ln.artwork_id = aw.artwork_id\n"
                f"WHERE ln.ship_out_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ar.nationality;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every artwork, compute total non-cancelled loan_fee_usd (ship_out_date in {w0}..{w1}) and total "
                f"non-cancelled treatment material_cost (started_date in {w0}..{w1}) without multiplying loan and treatment rows. "
                f"Output fields: artwork_id, catalog_num, loan_revenue, treatment_cost (2 decimal places). Order by artwork_id ascending."
            ),
            gold_sql=(
                f"WITH ln_a AS (\n"
                f"    SELECT artwork_id, SUM(loan_fee_usd) AS lsum FROM loans "
                f"WHERE loan_status != 'cancelled' AND ship_out_date BETWEEN '{w0}' AND '{w1}' GROUP BY artwork_id\n"
                f"),\n"
                f"tr_a AS (\n"
                f"    SELECT artwork_id, SUM(material_cost) AS tsum FROM treatments "
                f"WHERE status != 'cancelled' AND started_date BETWEEN '{w0}' AND '{w1}' GROUP BY artwork_id\n"
                f")\n"
                f"SELECT aw.artwork_id, aw.catalog_num, ROUND(COALESCE(l.lsum, 0.0), 2) AS loan_revenue, "
                f"ROUND(COALESCE(t.tsum, 0.0), 2) AS treatment_cost\n"
                f"FROM artworks aw\n"
                f"LEFT JOIN ln_a l ON l.artwork_id = aw.artwork_id\n"
                f"LEFT JOIN tr_a t ON t.artwork_id = aw.artwork_id\n"
                f"ORDER BY aw.artwork_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to artworks inside every medium according to total non-cancelled loan_fee_usd "
                f"shipped out during {w0}..{w1}; retain rows with med_rank <= {top_k}. "
                f"Output fields: medium, artwork_id, fee_total (2 decimal places), med_rank. "
                f"Order by medium ascending, med_rank ascending, artwork_id ascending."
            ),
            gold_sql=(
                f"WITH af AS (\n"
                f"    SELECT aw.medium, aw.artwork_id, ROUND(SUM(ln.loan_fee_usd), 2) AS fee_total\n"
                f"    FROM artworks aw\n"
                f"    JOIN loans ln ON ln.artwork_id = aw.artwork_id\n"
                f"    WHERE ln.loan_status != 'cancelled' AND ln.ship_out_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY aw.medium, aw.artwork_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT medium, artwork_id, fee_total,\n"
                f"           DENSE_RANK() OVER (PARTITION BY medium ORDER BY fee_total DESC) AS med_rank\n"
                f"    FROM af\n"
                f")\n"
                f"SELECT medium, artwork_id, fee_total, med_rank\n"
                f"FROM rk\n"
                f"WHERE med_rank <= {top_k}\n"
                f"ORDER BY medium ASC, med_rank ASC, artwork_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly non-cancelled treatment material_cost starting spanning {w0}..{w1}, appending prior-month "
                f"cost via LAG and cumulative running cost. "
                f"Output fields: start_month, monthly_cost, prior_cost, running_cost (2 decimal places). Order chronologically by start_month ascending."
            ),
            gold_sql=(
                f"WITH mt AS (\n"
                f"    SELECT substr(started_date, 1, 7) AS start_month, ROUND(SUM(material_cost), 2) AS monthly_cost\n"
                f"    FROM treatments\n"
                f"    WHERE status != 'cancelled' AND started_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(started_date, 1, 7)\n"
                f")\n"
                f"SELECT start_month, monthly_cost,\n"
                f"       LAG(monthly_cost) OVER (ORDER BY start_month) AS prior_cost,\n"
                f"       ROUND(SUM(monthly_cost) OVER (ORDER BY start_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_cost\n"
                f"FROM mt\n"
                f"ORDER BY start_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each borrowing_inst's proportion of total non-cancelled loan_fee_usd shipped out during {w0}..{w1}. "
                f"Output fields: borrowing_inst, inst_fees (2 decimal places), fee_share_pct (2 decimal places). "
                f"Order highest inst_fees first, ties by borrowing_inst ascending."
            ),
            gold_sql=(
                f"WITH bi AS (\n"
                f"    SELECT borrowing_inst, SUM(loan_fee_usd) AS raw_fee\n"
                f"    FROM loans\n"
                f"    WHERE loan_status != 'cancelled' AND ship_out_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY borrowing_inst\n"
                f")\n"
                f"SELECT borrowing_inst, ROUND(raw_fee, 2) AS inst_fees,\n"
                f"       ROUND(100.0 * raw_fee / NULLIF(SUM(raw_fee) OVER (), 0), 2) AS fee_share_pct\n"
                f"FROM bi\n"
                f"ORDER BY inst_fees DESC, borrowing_inst ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT g.gallery_id, g.gallery_name, COUNT(ex.exhibition_id) AS show_cnt\n"
            f"FROM galleries g\n"
            f"LEFT JOIN exhibitions ex ON ex.gallery_id = g.gallery_id\n"
            f"WHERE ex.open_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY g.gallery_id, g.gallery_name\n"
            f"ORDER BY g.gallery_id ASC;"
        )
        gold = (
            f"SELECT g.gallery_id, g.gallery_name, COUNT(ex.exhibition_id) AS show_cnt\n"
            f"FROM galleries g\n"
            f"LEFT JOIN exhibitions ex ON ex.gallery_id = g.gallery_id AND ex.open_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY g.gallery_id, g.gallery_name\n"
            f"ORDER BY g.gallery_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so galleries hosting zero exhibitions opening during {w0}..{w1} "
                f"still appear with show_cnt = 0. Output fields: gallery_id, gallery_name, show_cnt. Order by gallery_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT aw.artwork_id, ROUND(SUM(ln.loan_fee_usd), 2) AS loan_fees, "
            f"ROUND(SUM(tr.material_cost), 2) AS trt_cost\n"
            f"FROM artworks aw\n"
            f"JOIN loans ln ON ln.artwork_id = aw.artwork_id\n"
            f"JOIN treatments tr ON tr.artwork_id = aw.artwork_id\n"
            f"WHERE ln.loan_status != 'cancelled' AND ln.ship_out_date BETWEEN '{w0}' AND '{w1}' "
            f"AND tr.status != 'cancelled' AND tr.started_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY aw.artwork_id\n"
            f"ORDER BY aw.artwork_id ASC;"
        )
        gold = (
            f"WITH ln_a AS (\n"
            f"    SELECT artwork_id, SUM(loan_fee_usd) AS lsum FROM loans "
            f"WHERE loan_status != 'cancelled' AND ship_out_date BETWEEN '{w0}' AND '{w1}' GROUP BY artwork_id\n"
            f"),\n"
            f"tr_a AS (\n"
            f"    SELECT artwork_id, SUM(material_cost) AS tsum FROM treatments "
            f"WHERE status != 'cancelled' AND started_date BETWEEN '{w0}' AND '{w1}' GROUP BY artwork_id\n"
            f")\n"
            f"SELECT ln_a.artwork_id, ROUND(ln_a.lsum, 2) AS loan_fees, ROUND(tr_a.tsum, 2) AS trt_cost\n"
            f"FROM ln_a\n"
            f"JOIN tr_a ON tr_a.artwork_id = ln_a.artwork_id\n"
            f"ORDER BY ln_a.artwork_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining loans with treatments per artwork spanning {w0}..{w1} "
                f"eliminates multiplicative overcounting in loan_fees and trt_cost. Output fields: artwork_id, loan_fees, trt_cost. Order by artwork_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT aw.medium, COUNT(*) AS graded_cnt\n"
            f"FROM artworks aw\n"
            f"JOIN condition_reports cr ON cr.artwork_id = aw.artwork_id\n"
            f"WHERE cr.inspected_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY aw.medium\n"
            f"ORDER BY aw.medium ASC;"
        )
        gold = (
            f"SELECT aw.medium, COUNT(cr.condition_grade) AS graded_cnt\n"
            f"FROM artworks aw\n"
            f"JOIN condition_reports cr ON cr.artwork_id = aw.artwork_id\n"
            f"WHERE cr.inspected_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY aw.medium\n"
            f"ORDER BY aw.medium ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so graded_cnt tallies only condition_reports dated spanning {w0}..{w1} "
                f"where condition_grade is populated. Output fields: medium, graded_cnt. Order by medium ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_medium_loan_fees", "moderate", "join_having", True, "Exclude cancelled loans before grouping by medium.", m1),
        TaskSpec("m2_treatment_days", "moderate", "date_arithmetic", False, "Filter completed_date IS NOT NULL and compute julianday difference.", m2),
        TaskSpec("m3_movement_condition", "moderate", "null_distinct_having", False, "Filter movement IS NOT NULL and use COUNT(cr.condition_grade).", m3),
        TaskSpec("h1_artwork_loans_left", "hard", "left_join_coalesce", True, "Retain unloaned artworks via LEFT JOIN with loan predicates in ON.", h1),
        TaskSpec("h2_untreated_artworks", "hard", "left_join_antijoin", False, "Anti-join artworks against non-cancelled treatments in window.", h2),
        TaskSpec("h3_nationality_cancel_pct", "hard", "conditional_agg", False, "Compute 100.0 * cancelled_loans / NULLIF(all_loans, 0).", h3),
        TaskSpec("h4_artwork_loan_vs_trt", "hard", "preagg_fanout", True, "Pre-aggregate loans and treatments per artwork_id in separate CTEs.", h4),
        TaskSpec("x1_medium_artwork_rank", "extra_hard", "window_cte", True, "Sum loan fees per artwork first, then DENSE_RANK by medium.", x1),
        TaskSpec("x2_monthly_trt_cost_lag", "extra_hard", "window_lag_running", True, "Aggregate monthly material_cost then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_borrower_fee_share", "extra_hard", "share_of_total", True, "Divide inst_fees by SUM(raw_fee) OVER () for share.", x3),
        TaskSpec("b1_gallery_left_where", "bug_repair", "bug_left_join_where", True, "Move exhibition open_date filter from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_loan_trt_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate loans and treatments per artwork_id before joining.", b2),
        TaskSpec("b3_grade_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(cr.condition_grade) instead of COUNT(*).", b3),
    ]


# =============================================================================
# 18. BREWERY BATCHES
# =============================================================================

_BREW_DDL = """CREATE TABLE suppliers_br (
    sup_br_id INTEGER PRIMARY KEY,
    sup_name TEXT NOT NULL,
    origin_country TEXT NOT NULL,
    organic_certified INTEGER NOT NULL
);

CREATE TABLE ingredients (
    ingredient_id INTEGER PRIMARY KEY,
    sup_br_id INTEGER NOT NULL REFERENCES suppliers_br(sup_br_id),
    ingredient_name TEXT NOT NULL,
    ingredient_type TEXT NOT NULL,
    cost_per_kg REAL NOT NULL
);

CREATE TABLE recipes (
    recipe_id INTEGER PRIMARY KEY,
    recipe_name TEXT NOT NULL,
    beer_style TEXT NOT NULL,
    target_abv REAL NOT NULL,
    primary_ingredient_id INTEGER NOT NULL REFERENCES ingredients(ingredient_id)
);

CREATE TABLE batches (
    batch_id INTEGER PRIMARY KEY,
    recipe_id INTEGER NOT NULL REFERENCES recipes(recipe_id),
    brew_date TEXT NOT NULL,
    packaged_date TEXT,
    volume_liters REAL NOT NULL,
    batch_status TEXT NOT NULL
);

CREATE TABLE fermentation_logs (
    log_id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES batches(batch_id),
    log_day INTEGER NOT NULL,
    temp_c REAL NOT NULL,
    gravity_sg REAL
);

CREATE TABLE quality_tests (
    test_id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES batches(batch_id),
    tested_date TEXT NOT NULL,
    measured_abv REAL,
    ibu_score REAL,
    passed_qc INTEGER NOT NULL
);

CREATE TABLE kegs (
    keg_id INTEGER PRIMARY KEY,
    batch_id INTEGER NOT NULL REFERENCES batches(batch_id),
    keg_serial TEXT NOT NULL,
    liters_filled REAL NOT NULL,
    wholesale_price REAL NOT NULL,
    keg_status TEXT NOT NULL
);"""


def _brew_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1818)
    sup_rows = [
        (1, f"BohemianMalt-{seed % 5}", "CZ", 1),
        (2, f"YakimaHops-{seed % 5}", "US", 0),
        (3, f"BavariaGrain-{seed % 5}", "DE", 1),
        (4, f"KentFarms-{seed % 5}", "UK", 0),
        (5, f"NordicYeast-{seed % 5}", "DK", 1),  # supplier 5 has ingredients unused by recipes!
    ]
    ing_rows = [
        (1, 1, "Pilsner Malt", "malt", round(1.8 + (seed % 4) * 0.1, 2)),
        (2, 2, "Citra Hops", "hops", round(28.0 + (seed % 5) * 1.0, 2)),
        (3, 3, "Munich Malt", "malt", round(2.1 + (seed % 4) * 0.1, 2)),
        (4, 4, "Maris Otter", "malt", round(2.3 + (seed % 4) * 0.1, 2)),
        (5, 2, "Mosaic Hops", "hops", round(31.0 + (seed % 5) * 1.0, 2)),
        (6, 5, "Kveik Strain", "yeast", round(45.0, 2)),
    ]
    rec_rows = [
        (1, f"Fjord Pils {seed % 7}", "Lager", 4.9, 1),
        (2, f"Nebula IPA {seed % 7}", "IPA", 6.6, 2),
        (3, f"Copper Bock {seed % 7}", "Lager", 6.2, 3),
        (4, f"Harbor Bitter {seed % 7}", "Ale", 4.5, 4),
        (5, f"Solstice Hazy {seed % 7}", "IPA", 6.8, 5),
        (6, f"Obsidian Stout {seed % 7}", "Stout", 7.4, 4),
        (7, f"Reserve Sour {seed % 7}", "Sour", 5.5, 1),  # recipe 7 gets ZERO batches!
    ]

    bat_rows = []
    fl_rows = []
    qt_rows = []
    keg_rows = []
    bid = 1
    flid = 1
    qtid = 1
    kgid = 1
    tied_vol = round(1400.0 + (seed % 5) * 100.0, 1)
    for rid in range(1, 7):
        for j in range(rng.randint(4, 6)):
            bdate = rand_date(rng, "2024-01-15", "2025-11-20")
            st = "dumped" if (j == 0 and rid % 3 == 0) else rng.choice(["packaged", "packaged", "packaged", "fermenting"])
            pdate = add_days(bdate, rng.randint(12, 32)) if st == "packaged" else None
            vol = tied_vol if (rid in (2, 3) and j == 1) else round(rng.uniform(800.0, 2600.0), 1)
            bat_rows.append((bid, rid, bdate, pdate, vol, st))

            for day in (1, 4, 8):
                grav = None if flid % 5 == 0 else round(1.060 - day * 0.005 + rng.uniform(-0.002, 0.002), 4)
                fl_rows.append((flid, bid, day, round(rng.uniform(11.0, 21.5), 1), grav))
                flid += 1

            # 1-2 quality tests per batch
            for k in range(rng.randint(1, 2)):
                abv = None if qtid % 4 == 0 else round(rec_rows[rid - 1][3] + rng.uniform(-0.3, 0.3), 2)
                ibu = round(rng.uniform(18.0, 72.0), 1)
                passed = 0 if (st == "dumped" or qtid % 5 == 0) else 1
                qt_rows.append((qtid, bid, add_days(bdate, 10 + k * 2), abv, ibu, passed))
                qtid += 1

            # 2-4 kegs per packaged batch (fan-out with fermentation_logs / quality_tests!)
            if st == "packaged":
                for k in range(rng.randint(2, 4)):
                    kst = "returned" if (kgid % 6 == 0) else "sold"
                    keg_rows.append((kgid, bid, f"KEG-{seed % 9}-{kgid:04d}", rng.choice([30.0, 50.0]), round(rng.uniform(115.0, 265.0), 2), kst))
                    kgid += 1
            bid += 1

    return join_inserts([
        make_inserts("suppliers_br", ["sup_br_id", "sup_name", "origin_country", "organic_certified"], sup_rows),
        make_inserts("ingredients", ["ingredient_id", "sup_br_id", "ingredient_name", "ingredient_type", "cost_per_kg"], ing_rows),
        make_inserts("recipes", ["recipe_id", "recipe_name", "beer_style", "target_abv", "primary_ingredient_id"], rec_rows),
        make_inserts("batches", ["batch_id", "recipe_id", "brew_date", "packaged_date", "volume_liters", "batch_status"], bat_rows),
        make_inserts("fermentation_logs", ["log_id", "batch_id", "log_day", "temp_c", "gravity_sg"], fl_rows),
        make_inserts("quality_tests", ["test_id", "batch_id", "tested_date", "measured_abv", "ibu_score", "passed_qc"], qt_rows),
        make_inserts("kegs", ["keg_id", "batch_id", "keg_serial", "liters_filled", "wholesale_price", "keg_status"], keg_rows),
    ])


def _brew_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        min_b = [2, 3, 2, 3, 2, 3, 2, 3][v % 8]
        return RenderedTask(
            question=(
                f"Report each beer_style producing at least {min_b} non-dumped batches brewed spanning {w0}..{w1}. "
                f"Output fields: beer_style, batch_count, total_liters (2 decimal places). "
                f"Order highest total_liters first, ties by beer_style ascending."
            ),
            gold_sql=(
                f"SELECT r.beer_style, COUNT(b.batch_id) AS batch_count, ROUND(SUM(b.volume_liters), 2) AS total_liters\n"
                f"FROM recipes r\n"
                f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"WHERE b.batch_status != 'dumped' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.beer_style\n"
                f"HAVING COUNT(b.batch_id) >= {min_b}\n"
                f"ORDER BY total_liters DESC, r.beer_style ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_b}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For packaged batches brewed during {w0}..{w1} where packaged_date is populated, calculate mean cellar days "
                f"(julianday(packaged_date) - julianday(brew_date)) per beer_style. "
                f"Output fields: beer_style, packaged_batches, mean_cellar_days (2 decimal places)."
            ),
            gold_sql=(
                f"SELECT r.beer_style, COUNT(b.batch_id) AS packaged_batches, "
                f"ROUND(AVG(julianday(b.packaged_date) - julianday(b.brew_date)), 2) AS mean_cellar_days\n"
                f"FROM recipes r\n"
                f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"WHERE b.batch_status = 'packaged' AND b.packaged_date IS NOT NULL "
                f"AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.beer_style;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For quality_tests on batches brewed from {w0} through {w1}, count tests with populated measured_abv "
                f"and compute average measured_abv (2 decimal places) per beer_style. "
                f"Output fields: beer_style, measured_tests, mean_abv."
            ),
            gold_sql=(
                f"SELECT r.beer_style, COUNT(qt.measured_abv) AS measured_tests, ROUND(AVG(qt.measured_abv), 2) AS mean_abv\n"
                f"FROM recipes r\n"
                f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"JOIN quality_tests qt ON qt.batch_id = b.batch_id\n"
                f"WHERE b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.beer_style;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Display every recipe alongside its cumulative sold keg wholesale_price from packaged batches brewed during {w0}..{w1}, "
                f"keeping unbrewed recipes at 0.0. "
                f"Output fields: recipe_id, recipe_name, keg_revenue (2 decimal places). "
                f"Order highest keg_revenue first, ties by recipe_id ascending."
            ),
            gold_sql=(
                f"SELECT r.recipe_id, r.recipe_name, ROUND(COALESCE(SUM(k.wholesale_price), 0.0), 2) AS keg_revenue\n"
                f"FROM recipes r\n"
                f"LEFT JOIN batches b ON b.recipe_id = r.recipe_id AND b.batch_status = 'packaged' "
                f"AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN kegs k ON k.batch_id = b.batch_id AND k.keg_status = 'sold'\n"
                f"GROUP BY r.recipe_id, r.recipe_name\n"
                f"ORDER BY keg_revenue DESC, r.recipe_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Retrieve recipes that had zero packaged batches brewed spanning {w0} to {w1}. "
                f"Output fields: recipe_id, recipe_name, beer_style."
            ),
            gold_sql=(
                f"SELECT r.recipe_id, r.recipe_name, r.beer_style\n"
                f"FROM recipes r\n"
                f"LEFT JOIN batches b ON b.recipe_id = r.recipe_id AND b.batch_status = 'packaged' "
                f"AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE b.batch_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Per beer_style, tabulate all batches brewed during {w0}..{w1}, dumped batches, "
                f"and dump proportion percentage (2 decimal places). Output fields: beer_style, all_batches, dumped_batches, dump_pct."
            ),
            gold_sql=(
                f"SELECT r.beer_style, COUNT(b.batch_id) AS all_batches, "
                f"SUM(CASE WHEN b.batch_status = 'dumped' THEN 1 ELSE 0 END) AS dumped_batches, "
                f"ROUND(100.0 * SUM(CASE WHEN b.batch_status = 'dumped' THEN 1 ELSE 0 END) / NULLIF(COUNT(b.batch_id), 0), 2) AS dump_pct\n"
                f"FROM recipes r\n"
                f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"WHERE b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.beer_style;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each recipe with packaged batches brewed spanning {w0}..{w1}, aggregate total sold keg wholesale_price "
                f"and total passed_qc quality_tests (= 1) across those batches without multiplying keg and test rows. "
                f"Output fields: recipe_id, recipe_name, sold_keg_rev (2 decimal places), passed_tests. Order by recipe_id ascending."
            ),
            gold_sql=(
                f"WITH kg_b AS (\n"
                f"    SELECT batch_id, SUM(wholesale_price) AS krev FROM kegs WHERE keg_status = 'sold' GROUP BY batch_id\n"
                f"),\n"
                f"qt_b AS (\n"
                f"    SELECT batch_id, SUM(CASE WHEN passed_qc = 1 THEN 1 ELSE 0 END) AS pcnt FROM quality_tests GROUP BY batch_id\n"
                f")\n"
                f"SELECT r.recipe_id, r.recipe_name, ROUND(COALESCE(SUM(k.krev), 0.0), 2) AS sold_keg_rev, "
                f"COALESCE(SUM(q.pcnt), 0) AS passed_tests\n"
                f"FROM recipes r\n"
                f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"LEFT JOIN kg_b k ON k.batch_id = b.batch_id\n"
                f"LEFT JOIN qt_b q ON q.batch_id = b.batch_id\n"
                f"WHERE b.batch_status = 'packaged' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.recipe_id, r.recipe_name\n"
                f"ORDER BY r.recipe_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        top_k = [2, 1, 2, 1, 2, 1, 2, 1][v % 8]
        return RenderedTask(
            question=(
                f"Assign dense ranks to recipes inside every beer_style by total sold keg wholesale_price from packaged batches "
                f"brewed during {w0}..{w1}; retain rows with style_rank <= {top_k}. "
                f"Output fields: beer_style, recipe_id, sold_rev (2 decimal places), style_rank. "
                f"Order by beer_style ascending, style_rank ascending, recipe_id ascending."
            ),
            gold_sql=(
                f"WITH rr AS (\n"
                f"    SELECT r.beer_style, r.recipe_id, ROUND(SUM(k.wholesale_price), 2) AS sold_rev\n"
                f"    FROM recipes r\n"
                f"    JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"    JOIN kegs k ON k.batch_id = b.batch_id\n"
                f"    WHERE b.batch_status = 'packaged' AND k.keg_status = 'sold' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY r.beer_style, r.recipe_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT beer_style, recipe_id, sold_rev,\n"
                f"           DENSE_RANK() OVER (PARTITION BY beer_style ORDER BY sold_rev DESC) AS style_rank\n"
                f"    FROM rr\n"
                f")\n"
                f"SELECT beer_style, recipe_id, sold_rev, style_rank\n"
                f"FROM rk\n"
                f"WHERE style_rank <= {top_k}\n"
                f"ORDER BY beer_style ASC, style_rank ASC, recipe_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Derive monthly non-dumped brew volume_liters spanning {w0}..{w1}, appending prior-month volume via LAG "
                f"and cumulative running volume. Output fields: brew_month, monthly_liters, prior_liters, running_liters (2 decimal places). "
                f"Order chronologically by brew_month ascending."
            ),
            gold_sql=(
                f"WITH mb AS (\n"
                f"    SELECT substr(brew_date, 1, 7) AS brew_month, ROUND(SUM(volume_liters), 2) AS monthly_liters\n"
                f"    FROM batches\n"
                f"    WHERE batch_status != 'dumped' AND brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(brew_date, 1, 7)\n"
                f")\n"
                f"SELECT brew_month, monthly_liters,\n"
                f"       LAG(monthly_liters) OVER (ORDER BY brew_month) AS prior_liters,\n"
                f"       ROUND(SUM(monthly_liters) OVER (ORDER BY brew_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_liters\n"
                f"FROM mb\n"
                f"ORDER BY brew_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Determine each primary ingredient origin_country's proportion of total non-dumped volume_liters brewed during {w0}..{w1}. "
                f"Output fields: origin_country, country_liters (2 decimal places), vol_share_pct (2 decimal places). "
                f"Order highest country_liters first, ties by origin_country ascending."
            ),
            gold_sql=(
                f"WITH cv AS (\n"
                f"    SELECT sb.origin_country, SUM(b.volume_liters) AS raw_vol\n"
                f"    FROM suppliers_br sb\n"
                f"    JOIN ingredients ig ON ig.sup_br_id = sb.sup_br_id\n"
                f"    JOIN recipes r ON r.primary_ingredient_id = ig.ingredient_id\n"
                f"    JOIN batches b ON b.recipe_id = r.recipe_id\n"
                f"    WHERE b.batch_status != 'dumped' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY sb.origin_country\n"
                f")\n"
                f"SELECT origin_country, ROUND(raw_vol, 2) AS country_liters,\n"
                f"       ROUND(100.0 * raw_vol / NULLIF(SUM(raw_vol) OVER (), 0), 2) AS vol_share_pct\n"
                f"FROM cv\n"
                f"ORDER BY country_liters DESC, origin_country ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT r.recipe_id, r.recipe_name, COUNT(b.batch_id) AS pkg_batches\n"
            f"FROM recipes r\n"
            f"LEFT JOIN batches b ON b.recipe_id = r.recipe_id\n"
            f"WHERE b.batch_status = 'packaged' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.recipe_id, r.recipe_name\n"
            f"ORDER BY r.recipe_id ASC;"
        )
        gold = (
            f"SELECT r.recipe_id, r.recipe_name, COUNT(b.batch_id) AS pkg_batches\n"
            f"FROM recipes r\n"
            f"LEFT JOIN batches b ON b.recipe_id = r.recipe_id AND b.batch_status = 'packaged' "
            f"AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.recipe_id, r.recipe_name\n"
            f"ORDER BY r.recipe_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so recipes having zero packaged batches brewed during {w0}..{w1} "
                f"still appear with pkg_batches = 0. Output fields: recipe_id, recipe_name, pkg_batches. Order by recipe_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT b.recipe_id, ROUND(SUM(k.wholesale_price), 2) AS keg_rev, COUNT(fl.log_id) AS ferm_logs\n"
            f"FROM batches b\n"
            f"JOIN kegs k ON k.batch_id = b.batch_id\n"
            f"JOIN fermentation_logs fl ON fl.batch_id = b.batch_id\n"
            f"WHERE b.batch_status = 'packaged' AND k.keg_status = 'sold' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.recipe_id\n"
            f"ORDER BY b.recipe_id ASC;"
        )
        gold = (
            f"WITH kg_b AS (\n"
            f"    SELECT batch_id, SUM(wholesale_price) AS krev FROM kegs WHERE keg_status = 'sold' GROUP BY batch_id\n"
            f"),\n"
            f"fl_b AS (\n"
            f"    SELECT batch_id, COUNT(log_id) AS lcnt FROM fermentation_logs GROUP BY batch_id\n"
            f")\n"
            f"SELECT b.recipe_id, ROUND(SUM(kg_b.krev), 2) AS keg_rev, SUM(fl_b.lcnt) AS ferm_logs\n"
            f"FROM batches b\n"
            f"JOIN kg_b ON kg_b.batch_id = b.batch_id\n"
            f"JOIN fl_b ON fl_b.batch_id = b.batch_id\n"
            f"WHERE b.batch_status = 'packaged' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.recipe_id\n"
            f"ORDER BY b.recipe_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so combining kegs with fermentation_logs per packaged batch brewed spanning {w0}..{w1} "
                f"eliminates multiplicative overcounting in keg_rev and ferm_logs. Output fields: recipe_id, keg_rev, ferm_logs. Order by recipe_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(EVAL_WINDOWS, v)
        buggy = (
            f"SELECT r.beer_style, COUNT(*) AS gravity_readings\n"
            f"FROM recipes r\n"
            f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
            f"JOIN fermentation_logs fl ON fl.batch_id = b.batch_id\n"
            f"WHERE b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.beer_style\n"
            f"ORDER BY r.beer_style ASC;"
        )
        gold = (
            f"SELECT r.beer_style, COUNT(fl.gravity_sg) AS gravity_readings\n"
            f"FROM recipes r\n"
            f"JOIN batches b ON b.recipe_id = r.recipe_id\n"
            f"JOIN fermentation_logs fl ON fl.batch_id = b.batch_id\n"
            f"WHERE b.batch_status != 'dumped' AND b.brew_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.beer_style\n"
            f"ORDER BY r.beer_style ASC;"
        )
        return RenderedTask(
            question=(
                f"Correct the faulty SQL statement so gravity_readings tallies only fermentation_logs on non-dumped batches brewed "
                f"spanning {w0}..{w1} where gravity_sg is populated. Output fields: beer_style, gravity_readings. Order by beer_style ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_style_liters", "moderate", "join_having", True, "Exclude dumped batches before grouping by beer_style.", m1),
        TaskSpec("m2_style_cellar_days", "moderate", "date_arithmetic", False, "Filter packaged_date IS NOT NULL and compute julianday difference.", m2),
        TaskSpec("m3_style_abv_tests", "moderate", "filter_agg", False, "Use COUNT(qt.measured_abv) so NULL ABV readings are omitted.", m3),
        TaskSpec("h1_recipe_keg_rev_left", "hard", "left_join_coalesce", True, "Retain unbrewed recipes via LEFT JOIN with batch/keg predicates in ON.", h1),
        TaskSpec("h2_unpackaged_recipes", "hard", "left_join_antijoin", False, "Anti-join recipes against packaged batches in window.", h2),
        TaskSpec("h3_style_dump_pct", "hard", "conditional_agg", False, "Compute 100.0 * dumped_batches / NULLIF(all_batches, 0).", h3),
        TaskSpec("h4_recipe_kegs_vs_qc", "hard", "preagg_fanout", True, "Pre-aggregate kegs and quality_tests per batch_id in separate CTEs.", h4),
        TaskSpec("x1_style_recipe_rank", "extra_hard", "window_cte", True, "Aggregate sold keg revenue per recipe first, then DENSE_RANK by beer_style.", x1),
        TaskSpec("x2_monthly_brew_lag", "extra_hard", "window_lag_running", True, "Group brew liters by YYYY-MM month, then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_origin_vol_share", "extra_hard", "share_of_total", True, "Divide country_liters by SUM(raw_vol) OVER () for share.", x3),
        TaskSpec("b1_recipe_left_where", "bug_repair", "bug_left_join_where", True, "Move batch filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_keg_ferm_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate kegs and fermentation_logs per batch_id before joining.", b2),
        TaskSpec("b3_gravity_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(fl.gravity_sg) and exclude dumped batches.", b3),
    ]


EVAL_DOMAINS_B = [
    DomainSchema(
        domain="municipal_transit",
        split="eval",
        description="City transit lines, stations, vehicles, scheduled runs, fare taps, passes, and service alerts.",
        tables=("transit_lines", "stations", "vehicles_tr", "passes", "trips_tr", "fare_taps", "service_alerts"),
        ddl=_TRANSIT_DDL,
        generate_inserts=_transit_inserts,
        tasks=tuple(_transit_tasks()),
    ),
    DomainSchema(
        domain="museum_conservation",
        split="eval",
        description="Museum galleries, artists, cataloged artworks, exhibitions, outgoing loans, condition reports, and conservation.",
        tables=("galleries", "artists", "artworks", "exhibitions", "loans", "condition_reports", "treatments"),
        ddl=_MUSEUM_DDL,
        generate_inserts=_museum_inserts,
        tasks=tuple(_museum_tasks()),
    ),
    DomainSchema(
        domain="brewery_batches",
        split="eval",
        description="Craft brewery ingredient suppliers, beer recipes, production batches, fermentation logs, QC tests, and kegs.",
        tables=("suppliers_br", "ingredients", "recipes", "batches", "fermentation_logs", "quality_tests", "kegs"),
        ddl=_BREW_DDL,
        generate_inserts=_brew_inserts,
        tasks=tuple(_brew_tasks()),
    ),
]
