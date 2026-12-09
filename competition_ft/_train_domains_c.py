"""Train domains 9-12: insurance_claims, university_registrar, property_rentals, airline_ops."""
from __future__ import annotations

from typing import List

from competition_ft._domain_utils import (
    DATE_WINDOWS,
    HALF_WINDOWS,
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


# =============================================================================
# 9. INSURANCE CLAIMS
# =============================================================================

_INS_DDL = """CREATE TABLE policyholders (
    holder_id INTEGER PRIMARY KEY,
    holder_name TEXT NOT NULL,
    state_code TEXT NOT NULL,
    risk_score INTEGER,
    joined_date TEXT NOT NULL
);

CREATE TABLE coverages (
    coverage_id INTEGER PRIMARY KEY,
    coverage_code TEXT NOT NULL,
    line_of_business TEXT NOT NULL,
    deductible_usd REAL NOT NULL
);

CREATE TABLE policies (
    policy_id INTEGER PRIMARY KEY,
    holder_id INTEGER NOT NULL REFERENCES policyholders(holder_id),
    coverage_id INTEGER NOT NULL REFERENCES coverages(coverage_id),
    effective_date TEXT NOT NULL,
    annual_premium REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE adjusters (
    adjuster_id INTEGER PRIMARY KEY,
    adjuster_name TEXT NOT NULL,
    region TEXT NOT NULL
);

CREATE TABLE claims (
    claim_id INTEGER PRIMARY KEY,
    policy_id INTEGER NOT NULL REFERENCES policies(policy_id),
    adjuster_id INTEGER NOT NULL REFERENCES adjusters(adjuster_id),
    filed_date TEXT NOT NULL,
    closed_date TEXT,
    claimed_amount REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE payouts (
    payout_id INTEGER PRIMARY KEY,
    claim_id INTEGER NOT NULL REFERENCES claims(claim_id),
    paid_date TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    payout_type TEXT NOT NULL
);

CREATE TABLE inspections (
    inspection_id INTEGER PRIMARY KEY,
    claim_id INTEGER NOT NULL REFERENCES claims(claim_id),
    inspected_date TEXT NOT NULL,
    estimated_damage REAL,
    inspector_code TEXT NOT NULL
);"""


def _ins_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 909)
    states = ["TX", "FL", "CA", "NY"]
    n_h = rng.randint(12, 15)
    holder_rows = []
    for hid in range(1, n_h + 1):
        rs = None if hid in (2, 7) else rng.randint(520, 840)
        holder_rows.append((hid, f"Holder-{seed % 11}-{hid:02d}", states[(hid - 1) % 4], rs, rand_date(rng, "2022-01-01", "2024-03-01")))

    cov_rows = [
        (1, "AUTO-COMP", "Auto", 500.0),
        (2, "AUTO-COLL", "Auto", 1000.0),
        (3, "HOME-STD", "Property", 1500.0),
        (4, "COMM-LIAB", "Commercial", 2500.0),
    ]
    adj_rows = [
        (1, f"Adj-North-{seed % 5}", "North"),
        (2, f"Adj-South-{seed % 5}", "South"),
        (3, f"Adj-West-{seed % 5}", "West"),
        (4, f"Adj-East-{seed % 5}", "East"),
        (5, f"Adj-Reserve-{seed % 5}", "Central"),
    ]

    # Last 2 holders get policies with ZERO claims
    pol_rows = []
    pid = 1
    for hid in range(1, n_h + 1):
        n_p = 2 if hid <= 4 else 1
        for k in range(n_p):
            cid = ((hid + k) % 4) + 1
            pol_rows.append((pid, hid, cid, rand_date(rng, "2023-06-01", "2024-04-01"), round(rng.uniform(850.0, 4600.0), 2), "lapsed" if pid == 14 else "active"))
            pid += 1

    claim_rows = []
    pay_rows = []
    insp_rows = []
    clid = 1
    pyid = 1
    inid = 1
    tied_clm = round(3800.0 + (seed % 7) * 150.0, 2)
    for p in pol_rows[:-3]:
        p_id = p[0]
        for j in range(rng.randint(2, 4)):
            fdate = rand_date(rng, "2024-01-10", "2025-11-25")
            st = "denied" if (j == 0 and p_id % 3 == 0) else rng.choice(["settled", "settled", "open", "withdrawn"])
            cdate = add_days(fdate, rng.randint(5, 35)) if st in ("settled", "denied") else None
            amt = tied_clm if (p_id in (2, 3) and j == 0) else round(rng.uniform(750.0, 14500.0), 2)
            adj = rng.randint(1, 4)  # adjuster 5 gets zero claims!
            claim_rows.append((clid, p_id, adj, fdate, cdate, amt, st))

            if st == "settled":
                n_py = 2 if clid % 3 == 0 else 1
                for k in range(n_py):
                    pamt = round((amt * 0.75) / n_py, 2)
                    pay_rows.append((pyid, clid, add_days(fdate, 6 + k * 9), pamt, "indemnity" if k == 0 else "supplemental"))
                    pyid += 1
            if st != "withdrawn":
                for k in range(rng.randint(1, 2)):
                    est = None if inid % 4 == 0 else round(amt * rng.uniform(0.65, 1.05), 2)
                    insp_rows.append((inid, clid, add_days(fdate, 3 + k * 4), est, f"INSP-{(inid % 6) + 1}"))
                    inid += 1
            clid += 1

    return join_inserts([
        make_inserts("policyholders", ["holder_id", "holder_name", "state_code", "risk_score", "joined_date"], holder_rows),
        make_inserts("coverages", ["coverage_id", "coverage_code", "line_of_business", "deductible_usd"], cov_rows),
        make_inserts("policies", ["policy_id", "holder_id", "coverage_id", "effective_date", "annual_premium", "status"], pol_rows),
        make_inserts("adjusters", ["adjuster_id", "adjuster_name", "region"], adj_rows),
        make_inserts("claims", ["claim_id", "policy_id", "adjuster_id", "filed_date", "closed_date", "claimed_amount", "status"], claim_rows),
        make_inserts("payouts", ["payout_id", "claim_id", "paid_date", "amount_usd", "payout_type"], pay_rows),
        make_inserts("inspections", ["inspection_id", "claim_id", "inspected_date", "estimated_damage", "inspector_code"], insp_rows),
    ])


def _ins_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_c = [2, 3, 2, 3, 2, 1, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"List each line_of_business with at least {min_c} settled claims filed between {w0} and {w1}. "
                f"Columns: line_of_business, settled_claims, total_claimed (rounded to 2 decimals). "
                f"Sorted by total_claimed descending, line_of_business ascending."
            ),
            gold_sql=(
                f"SELECT cv.line_of_business, COUNT(c.claim_id) AS settled_claims, "
                f"ROUND(SUM(c.claimed_amount), 2) AS total_claimed\n"
                f"FROM coverages cv\n"
                f"JOIN policies p ON p.coverage_id = cv.coverage_id\n"
                f"JOIN claims c ON c.policy_id = p.policy_id\n"
                f"WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY cv.line_of_business\n"
                f"HAVING COUNT(c.claim_id) >= {min_c}\n"
                f"ORDER BY total_claimed DESC, cv.line_of_business ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_c}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For closed claims (closed_date is not null) filed between {w0} and {w1}, compute average cycle days "
                f"(julianday(closed_date) - julianday(filed_date)) per adjuster region. "
                f"Columns: region, closed_claims, avg_cycle_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT a.region, COUNT(c.claim_id) AS closed_claims, "
                f"ROUND(AVG(julianday(c.closed_date) - julianday(c.filed_date)), 2) AS avg_cycle_days\n"
                f"FROM adjusters a\n"
                f"JOIN claims c ON c.adjuster_id = a.adjuster_id\n"
                f"WHERE c.closed_date IS NOT NULL AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY a.region;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For inspections on claims filed between {w0} and {w1}, count inspections with a non-null estimated_damage "
                f"and compute average estimated_damage (rounded to 2 decimals) by inspector_code. "
                f"Columns: inspector_code, priced_inspections, avg_estimate."
            ),
            gold_sql=(
                f"SELECT i.inspector_code, COUNT(i.estimated_damage) AS priced_inspections, "
                f"ROUND(AVG(i.estimated_damage), 2) AS avg_estimate\n"
                f"FROM inspections i\n"
                f"JOIN claims c ON c.claim_id = i.claim_id\n"
                f"WHERE c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY i.inspector_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every policyholder, report total payout amount_usd paid on settled claims filed between {w0} and {w1}, "
                f"keeping policyholders with no matching payouts at 0.0. "
                f"Columns: holder_id, holder_name, total_payout (rounded to 2 decimals). Sorted by total_payout descending, holder_id ascending."
            ),
            gold_sql=(
                f"SELECT ph.holder_id, ph.holder_name, ROUND(COALESCE(SUM(py.amount_usd), 0.0), 2) AS total_payout\n"
                f"FROM policyholders ph\n"
                f"LEFT JOIN policies p ON p.holder_id = ph.holder_id\n"
                f"LEFT JOIN claims c ON c.policy_id = p.policy_id AND c.status = 'settled' "
                f"AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN payouts py ON py.claim_id = c.claim_id\n"
                f"GROUP BY ph.holder_id, ph.holder_name\n"
                f"ORDER BY total_payout DESC, ph.holder_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find policyholders who filed ZERO non-withdrawn claims between {w0} and {w1}. "
                f"Columns: holder_id, holder_name, state_code."
            ),
            gold_sql=(
                f"SELECT ph.holder_id, ph.holder_name, ph.state_code\n"
                f"FROM policyholders ph\n"
                f"LEFT JOIN (\n"
                f"    SELECT DISTINCT p.holder_id\n"
                f"    FROM policies p JOIN claims c ON c.policy_id = p.policy_id\n"
                f"    WHERE c.status != 'withdrawn' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f") fc ON fc.holder_id = ph.holder_id\n"
                f"WHERE fc.holder_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By policyholder state_code, compute total claims, denied claims, and denial rate percentage (rounded to 2 decimals) "
                f"for claims filed between {w0} and {w1}. Columns: state_code, total_claims, denied_claims, denial_pct."
            ),
            gold_sql=(
                f"SELECT ph.state_code, COUNT(c.claim_id) AS total_claims, "
                f"SUM(CASE WHEN c.status = 'denied' THEN 1 ELSE 0 END) AS denied_claims, "
                f"ROUND(100.0 * SUM(CASE WHEN c.status = 'denied' THEN 1 ELSE 0 END) / NULLIF(COUNT(c.claim_id), 0), 2) AS denial_pct\n"
                f"FROM policyholders ph\n"
                f"JOIN policies p ON p.holder_id = ph.holder_id\n"
                f"JOIN claims c ON c.policy_id = p.policy_id\n"
                f"WHERE c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ph.state_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each adjuster with settled claims filed between {w0} and {w1}, compute total claimed_amount and total "
                f"payout amount_usd without double-counting claimed_amount when multiple payouts exist on one claim. "
                f"Columns: adjuster_id, adjuster_name, total_claimed, total_paid (both rounded to 2 decimals). Sorted by adjuster_id ascending."
            ),
            gold_sql=(
                f"WITH pay_c AS (\n"
                f"    SELECT claim_id, SUM(amount_usd) AS paid_sum FROM payouts GROUP BY claim_id\n"
                f")\n"
                f"SELECT a.adjuster_id, a.adjuster_name, "
                f"ROUND(SUM(c.claimed_amount), 2) AS total_claimed, "
                f"ROUND(COALESCE(SUM(pc.paid_sum), 0.0), 2) AS total_paid\n"
                f"FROM adjusters a\n"
                f"JOIN claims c ON c.adjuster_id = a.adjuster_id\n"
                f"LEFT JOIN pay_c pc ON pc.claim_id = c.claim_id\n"
                f"WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY a.adjuster_id, a.adjuster_name\n"
                f"ORDER BY a.adjuster_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank policyholders within each state_code by total claimed_amount on non-withdrawn claims filed between {w0} and {w1} "
                f"using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: state_code, holder_id, claimed_total (rounded to 2 decimals), state_rank. "
                f"Sorted by state_code ascending, state_rank ascending, holder_id ascending."
            ),
            gold_sql=(
                f"WITH hc AS (\n"
                f"    SELECT ph.state_code, ph.holder_id, ROUND(SUM(c.claimed_amount), 2) AS claimed_total\n"
                f"    FROM policyholders ph\n"
                f"    JOIN policies p ON p.holder_id = ph.holder_id\n"
                f"    JOIN claims c ON c.policy_id = p.policy_id\n"
                f"    WHERE c.status != 'withdrawn' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY ph.state_code, ph.holder_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT state_code, holder_id, claimed_total,\n"
                f"           DENSE_RANK() OVER (PARTITION BY state_code ORDER BY claimed_total DESC) AS state_rank\n"
                f"    FROM hc\n"
                f")\n"
                f"SELECT state_code, holder_id, claimed_total, state_rank\n"
                f"FROM rk\n"
                f"WHERE state_rank <= {top_k}\n"
                f"ORDER BY state_code ASC, state_rank ASC, holder_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly total payout amount_usd (by paid_date month) between {w0} and {w1}, along with previous month "
                f"payout (LAG) and cumulative payout across months. "
                f"Columns: paid_month, monthly_paid, prev_paid, cumulative_paid (all rounded to 2 decimals). Sorted by paid_month ascending."
            ),
            gold_sql=(
                f"WITH mp AS (\n"
                f"    SELECT substr(paid_date, 1, 7) AS paid_month, ROUND(SUM(amount_usd), 2) AS monthly_paid\n"
                f"    FROM payouts\n"
                f"    WHERE paid_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(paid_date, 1, 7)\n"
                f")\n"
                f"SELECT paid_month, monthly_paid,\n"
                f"       LAG(monthly_paid) OVER (ORDER BY paid_month) AS prev_paid,\n"
                f"       ROUND(SUM(monthly_paid) OVER (ORDER BY paid_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_paid\n"
                f"FROM mp\n"
                f"ORDER BY paid_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each coverage_code's percentage share of total payout amount_usd on settled claims filed between {w0} and {w1}. "
                f"Columns: coverage_code, cov_payout (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by cov_payout descending, coverage_code ascending."
            ),
            gold_sql=(
                f"WITH cp AS (\n"
                f"    SELECT cv.coverage_code, SUM(py.amount_usd) AS raw_pay\n"
                f"    FROM coverages cv\n"
                f"    JOIN policies p ON p.coverage_id = cv.coverage_id\n"
                f"    JOIN claims c ON c.policy_id = p.policy_id\n"
                f"    JOIN payouts py ON py.claim_id = c.claim_id\n"
                f"    WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY cv.coverage_id, cv.coverage_code\n"
                f")\n"
                f"SELECT coverage_code, ROUND(raw_pay, 2) AS cov_payout,\n"
                f"       ROUND(100.0 * raw_pay / NULLIF(SUM(raw_pay) OVER (), 0), 2) AS share_pct\n"
                f"FROM cp\n"
                f"ORDER BY cov_payout DESC, coverage_code ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT a.adjuster_id, a.adjuster_name, COUNT(c.claim_id) AS claim_count\n"
            f"FROM adjusters a\n"
            f"LEFT JOIN claims c ON c.adjuster_id = a.adjuster_id\n"
            f"WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.adjuster_id, a.adjuster_name\n"
            f"ORDER BY a.adjuster_id ASC;"
        )
        gold = (
            f"SELECT a.adjuster_id, a.adjuster_name, COUNT(c.claim_id) AS claim_count\n"
            f"FROM adjusters a\n"
            f"LEFT JOIN claims c ON c.adjuster_id = a.adjuster_id AND c.status = 'settled' "
            f"AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.adjuster_id, a.adjuster_name\n"
            f"ORDER BY a.adjuster_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so adjusters with zero settled claims filed between {w0} and {w1} stay in the output "
                f"with claim_count = 0. Columns: adjuster_id, adjuster_name, claim_count. Sorted by adjuster_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT c.adjuster_id, ROUND(SUM(c.claimed_amount), 2) AS claimed_sum, "
            f"ROUND(SUM(py.amount_usd), 2) AS paid_sum\n"
            f"FROM claims c\n"
            f"JOIN payouts py ON py.claim_id = c.claim_id\n"
            f"WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.adjuster_id\n"
            f"ORDER BY c.adjuster_id ASC;"
        )
        gold = (
            f"WITH pay_c AS (\n"
            f"    SELECT claim_id, SUM(amount_usd) AS psum FROM payouts GROUP BY claim_id\n"
            f")\n"
            f"SELECT c.adjuster_id, ROUND(SUM(c.claimed_amount), 2) AS claimed_sum, "
            f"ROUND(SUM(pc.psum), 2) AS paid_sum\n"
            f"FROM claims c\n"
            f"JOIN pay_c pc ON pc.claim_id = c.claim_id\n"
            f"WHERE c.status = 'settled' AND c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.adjuster_id\n"
            f"ORDER BY c.adjuster_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so multiple payouts on a settled claim filed between {w0} and {w1} do not double-count "
                f"c.claimed_amount. Columns: adjuster_id, claimed_sum, paid_sum. Sorted by adjuster_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT i.inspector_code, COUNT(*) AS estimated_cnt\n"
            f"FROM inspections i\n"
            f"JOIN claims c ON c.claim_id = i.claim_id\n"
            f"WHERE c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY i.inspector_code\n"
            f"ORDER BY i.inspector_code ASC;"
        )
        gold = (
            f"SELECT i.inspector_code, COUNT(i.estimated_damage) AS estimated_cnt\n"
            f"FROM inspections i\n"
            f"JOIN claims c ON c.claim_id = i.claim_id\n"
            f"WHERE c.filed_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY i.inspector_code\n"
            f"ORDER BY i.inspector_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so estimated_cnt counts only inspections on claims filed between {w0} and {w1} "
                f"where estimated_damage is not null. Columns: inspector_code, estimated_cnt. Sorted by inspector_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_lob_settled_claims", "moderate", "join_having", True, "Filter c.status='settled' and group by line_of_business.", m1),
        TaskSpec("m2_region_cycle_days", "moderate", "date_arithmetic", False, "Filter closed_date IS NOT NULL and use julianday difference.", m2),
        TaskSpec("m3_inspector_estimates", "moderate", "filter_agg", False, "Use COUNT(i.estimated_damage) so NULL estimates are excluded.", m3),
        TaskSpec("h1_holder_payout_left", "hard", "left_join_coalesce", True, "Keep all policyholders via LEFT JOINs with filters in ON.", h1),
        TaskSpec("h2_zero_claim_holders", "hard", "left_join_antijoin", False, "Pre-select distinct holder_ids with claims in window before LEFT JOIN anti-join.", h2),
        TaskSpec("h3_state_denial_rate", "hard", "conditional_agg", False, "Compute 100.0 * denied_claims / NULLIF(total_claims, 0).", h3),
        TaskSpec("h4_adjuster_claimed_vs_paid", "hard", "preagg_fanout", True, "Aggregate payouts per claim_id before joining to claims.", h4),
        TaskSpec("x1_state_holder_rank", "extra_hard", "window_cte", True, "Sum claimed_amount per holder first, then DENSE_RANK by state_code.", x1),
        TaskSpec("x2_monthly_payout_lag", "extra_hard", "window_lag_running", True, "Group payouts by YYYY-MM paid_date, then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_coverage_payout_share", "extra_hard", "share_of_total", True, "Divide cov_payout by SUM(raw_pay) OVER () for share_pct.", x3),
        TaskSpec("b1_adjuster_left_where", "bug_repair", "bug_left_join_where", True, "Move claim filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_claim_payout_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate payouts by claim_id before joining to claims.", b2),
        TaskSpec("b3_estimate_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(i.estimated_damage) instead of COUNT(*).", b3),
    ]


# =============================================================================
# 10. UNIVERSITY REGISTRAR
# =============================================================================

_UNI_DDL = """CREATE TABLE instructors (
    instructor_id INTEGER PRIMARY KEY,
    instructor_name TEXT NOT NULL,
    faculty TEXT NOT NULL,
    rank_title TEXT NOT NULL
);

CREATE TABLE courses (
    course_id INTEGER PRIMARY KEY,
    course_code TEXT NOT NULL,
    faculty TEXT NOT NULL,
    credits INTEGER NOT NULL
);

CREATE TABLE sections (
    section_id INTEGER PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(course_id),
    instructor_id INTEGER NOT NULL REFERENCES instructors(instructor_id),
    term_code TEXT NOT NULL,
    term_start_date TEXT NOT NULL,
    capacity INTEGER NOT NULL
);

CREATE TABLE students (
    student_id INTEGER PRIMARY KEY,
    student_name TEXT NOT NULL,
    major TEXT NOT NULL,
    advisor_id INTEGER REFERENCES instructors(instructor_id),
    matric_year INTEGER NOT NULL
);

CREATE TABLE enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(student_id),
    section_id INTEGER NOT NULL REFERENCES sections(section_id),
    enrolled_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE grades (
    grade_id INTEGER PRIMARY KEY,
    enrollment_id INTEGER NOT NULL REFERENCES enrollments(enrollment_id),
    numeric_score REAL,
    grade_points REAL,
    recorded_date TEXT NOT NULL
);

CREATE TABLE scholarships (
    award_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(student_id),
    award_date TEXT NOT NULL,
    fund_name TEXT NOT NULL,
    amount_usd REAL NOT NULL
);"""


def _uni_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1010)
    facs = ["CS", "Math", "Economics", "Biology"]
    inst_rows = []
    for iid in range(1, 9):
        inst_rows.append((iid, f"Prof-{seed % 9}-{iid:02d}", facs[(iid - 1) % 4], rng.choice(["Assistant", "Associate", "Full"])))

    course_rows = []
    for cid in range(1, 11):
        f = facs[(cid - 1) % 4]
        course_rows.append((cid, f"{f[:3].upper()}{100 + cid * 10}", f, rng.choice([3, 4])))

    terms = [
        ("2024-SP", "2024-01-15"),
        ("2024-SU", "2024-05-20"),
        ("2024-FA", "2024-09-02"),
        ("2025-SP", "2025-01-13"),
        ("2025-SU", "2025-05-19"),
        ("2025-FA", "2025-09-01"),
    ]
    sec_rows = []
    sid = 1
    for tcode, tstart in terms:
        for cid in range(1, 9):  # courses 9, 10 rarely/never offered!
            if (cid + sid) % 2 == 0 or cid <= 4:
                inst = ((cid - 1) % 7) + 1  # instructor 8 teaches zero sections!
                sec_rows.append((sid, cid, inst, tcode, tstart, rng.choice([25, 40, 60])))
                sid += 1

    n_stu = rng.randint(14, 17)
    stu_rows = []
    for stid in range(1, n_stu + 1):
        adv = None if stid in (2, 8) else ((stid - 1) % 7) + 1
        stu_rows.append((stid, f"Student-{seed % 11}-{stid:02d}", facs[(stid - 1) % 4], adv, rng.choice([2022, 2023, 2024])))

    # Leave last 2 students with ZERO enrollments
    enr_rows = []
    grd_rows = []
    eid = 1
    gid = 1
    tied_score = round(88.5 + (seed % 5), 1)
    for stid in range(1, n_stu - 1):
        chosen_secs = rng.sample([s[0] for s in sec_rows], k=min(6, len(sec_rows)))
        for idx, sec_id in enumerate(chosen_secs):
            tstart = sec_rows[sec_id - 1][4]
            st = "dropped" if (idx == 0 and stid % 3 == 0) else "completed"
            enr_rows.append((eid, stid, sec_id, add_days(tstart, -rng.randint(1, 10)), st))
            if st == "completed":
                sc = None if gid % 5 == 0 else (tied_score if (stid in (3, 4) and idx == 1) else round(rng.uniform(62.0, 99.0), 1))
                gp = None if sc is None else (4.0 if sc >= 90 else (3.0 if sc >= 80 else (2.0 if sc >= 70 else 1.0)))
                grd_rows.append((gid, eid, sc, gp, add_days(tstart, 95)))
                gid += 1
            eid += 1

    # Scholarships: leave last 3 students with ZERO scholarships; multiple awards per student (fan-out with enrollments!)
    sch_rows = []
    awid = 1
    for stid in range(1, n_stu - 2):
        for j in range(rng.randint(2, 3)):
            adate = rand_date(rng, "2024-01-15", "2025-11-20")
            sch_rows.append((awid, stid, adate, rng.choice(["Merit", "STEM", "NeedBased"]), round(rng.choice([1500.0, 2500.0, 4000.0, 5500.0]) + (seed % 7) * 50.0, 2)))
            awid += 1

    return join_inserts([
        make_inserts("instructors", ["instructor_id", "instructor_name", "faculty", "rank_title"], inst_rows),
        make_inserts("courses", ["course_id", "course_code", "faculty", "credits"], course_rows),
        make_inserts("sections", ["section_id", "course_id", "instructor_id", "term_code", "term_start_date", "capacity"], sec_rows),
        make_inserts("students", ["student_id", "student_name", "major", "advisor_id", "matric_year"], stu_rows),
        make_inserts("enrollments", ["enrollment_id", "student_id", "section_id", "enrolled_date", "status"], enr_rows),
        make_inserts("grades", ["grade_id", "enrollment_id", "numeric_score", "grade_points", "recorded_date"], grd_rows),
        make_inserts("scholarships", ["award_id", "student_id", "award_date", "fund_name", "amount_usd"], sch_rows),
    ])


def _uni_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_e = [3, 4, 3, 5, 3, 2, 3, 4, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"List each course faculty with at least {min_e} completed enrollments in sections whose term_start_date is between {w0} and {w1}. "
                f"Columns: faculty, completed_enrollments, avg_score (rounded to 2 decimals, ignoring NULL numeric_score). "
                f"Sorted by avg_score descending, faculty ascending."
            ),
            gold_sql=(
                f"SELECT c.faculty, COUNT(e.enrollment_id) AS completed_enrollments, "
                f"ROUND(AVG(g.numeric_score), 2) AS avg_score\n"
                f"FROM courses c\n"
                f"JOIN sections s ON s.course_id = c.course_id\n"
                f"JOIN enrollments e ON e.section_id = s.section_id\n"
                f"JOIN grades g ON g.enrollment_id = e.enrollment_id\n"
                f"WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.faculty\n"
                f"HAVING COUNT(e.enrollment_id) >= {min_e}\n"
                f"ORDER BY avg_score DESC, c.faculty ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_e}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For scholarships awarded between {w0} and {w1}, count distinct recipients and total amount_usd per fund_name. "
                f"Columns: fund_name, recipient_count, total_awarded (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT fund_name, COUNT(DISTINCT student_id) AS recipient_count, ROUND(SUM(amount_usd), 2) AS total_awarded\n"
                f"FROM scholarships\n"
                f"WHERE award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY fund_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For students with a non-null advisor_id, compute total completed credits earned in sections starting between {w0} and {w1} "
                f"grouped by student major. Columns: major, distinct_students, total_credits."
            ),
            gold_sql=(
                f"SELECT st.major, COUNT(DISTINCT st.student_id) AS distinct_students, SUM(c.credits) AS total_credits\n"
                f"FROM students st\n"
                f"JOIN enrollments e ON e.student_id = st.student_id\n"
                f"JOIN sections s ON s.section_id = e.section_id\n"
                f"JOIN courses c ON c.course_id = s.course_id\n"
                f"WHERE st.advisor_id IS NOT NULL AND e.status = 'completed' "
                f"AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY st.major;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every student, compute total scholarship amount_usd awarded between {w0} and {w1}, keeping students "
                f"with no scholarships at 0.0. Columns: student_id, student_name, total_aid (rounded to 2 decimals). "
                f"Sorted by total_aid descending, student_id ascending."
            ),
            gold_sql=(
                f"SELECT st.student_id, st.student_name, ROUND(COALESCE(SUM(sc.amount_usd), 0.0), 2) AS total_aid\n"
                f"FROM students st\n"
                f"LEFT JOIN scholarships sc ON sc.student_id = st.student_id "
                f"AND sc.award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY st.student_id, st.student_name\n"
                f"ORDER BY total_aid DESC, st.student_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find students who had ZERO completed enrollments in sections starting between {w0} and {w1}. "
                f"Columns: student_id, student_name, major."
            ),
            gold_sql=(
                f"SELECT st.student_id, st.student_name, st.major\n"
                f"FROM students st\n"
                f"LEFT JOIN (\n"
                f"    SELECT DISTINCT e.student_id\n"
                f"    FROM enrollments e JOIN sections s ON s.section_id = e.section_id\n"
                f"    WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f") ce ON ce.student_id = st.student_id\n"
                f"WHERE ce.student_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By course faculty, compute total enrollments, dropped enrollments, and drop rate percentage (rounded to 2 decimals) "
                f"for sections with term_start_date between {w0} and {w1}. Columns: faculty, total_enr, dropped_enr, drop_pct."
            ),
            gold_sql=(
                f"SELECT c.faculty, COUNT(e.enrollment_id) AS total_enr, "
                f"SUM(CASE WHEN e.status = 'dropped' THEN 1 ELSE 0 END) AS dropped_enr, "
                f"ROUND(100.0 * SUM(CASE WHEN e.status = 'dropped' THEN 1 ELSE 0 END) / NULLIF(COUNT(e.enrollment_id), 0), 2) AS drop_pct\n"
                f"FROM courses c\n"
                f"JOIN sections s ON s.course_id = c.course_id\n"
                f"JOIN enrollments e ON e.section_id = s.section_id\n"
                f"WHERE s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.faculty;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every student, compute total completed credits (from sections starting in {w0}..{w1}) and total "
                f"scholarship amount_usd (award_date in {w0}..{w1}) without fan-out between enrollments and scholarships. "
                f"Columns: student_id, student_name, completed_credits, scholarship_usd (rounded to 2 decimals). Sorted by student_id ascending."
            ),
            gold_sql=(
                f"WITH cr_s AS (\n"
                f"    SELECT e.student_id, SUM(c.credits) AS cred\n"
                f"    FROM enrollments e JOIN sections s ON s.section_id = e.section_id JOIN courses c ON c.course_id = s.course_id\n"
                f"    WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY e.student_id\n"
                f"),\n"
                f"sc_s AS (\n"
                f"    SELECT student_id, SUM(amount_usd) AS aid FROM scholarships WHERE award_date BETWEEN '{w0}' AND '{w1}' GROUP BY student_id\n"
                f")\n"
                f"SELECT st.student_id, st.student_name, COALESCE(cr.cred, 0) AS completed_credits, "
                f"ROUND(COALESCE(sc.aid, 0.0), 2) AS scholarship_usd\n"
                f"FROM students st\n"
                f"LEFT JOIN cr_s cr ON cr.student_id = st.student_id\n"
                f"LEFT JOIN sc_s sc ON sc.student_id = st.student_id\n"
                f"ORDER BY st.student_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank students within each major by their credit-weighted GPA "
                f"ROUND(SUM(g.grade_points * c.credits) / NULLIF(SUM(c.credits), 0), 3) on graded completed enrollments "
                f"(g.grade_points IS NOT NULL) in sections starting between {w0} and {w1} using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: major, student_id, weighted_gpa, major_rank. Sorted by major ascending, major_rank ascending, student_id ascending."
            ),
            gold_sql=(
                f"WITH sg AS (\n"
                f"    SELECT st.major, st.student_id, "
                f"ROUND(SUM(g.grade_points * c.credits) / NULLIF(SUM(c.credits), 0), 3) AS weighted_gpa\n"
                f"    FROM students st\n"
                f"    JOIN enrollments e ON e.student_id = st.student_id\n"
                f"    JOIN sections s ON s.section_id = e.section_id\n"
                f"    JOIN courses c ON c.course_id = s.course_id\n"
                f"    JOIN grades g ON g.enrollment_id = e.enrollment_id\n"
                f"    WHERE e.status = 'completed' AND g.grade_points IS NOT NULL "
                f"AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY st.major, st.student_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT major, student_id, weighted_gpa,\n"
                f"           DENSE_RANK() OVER (PARTITION BY major ORDER BY weighted_gpa DESC) AS major_rank\n"
                f"    FROM sg\n"
                f")\n"
                f"SELECT major, student_id, weighted_gpa, major_rank\n"
                f"FROM rk\n"
                f"WHERE major_rank <= {top_k}\n"
                f"ORDER BY major ASC, major_rank ASC, student_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute total completed enrollments per term_code (ordered chronologically by term_start_date) for terms starting "
                f"between {w0} and {w1}, along with previous term enrollment count (LAG) and cumulative completed enrollments. "
                f"Columns: term_code, term_enr, prev_term_enr, cumulative_enr. Sorted by term_start_date ascending."
            ),
            gold_sql=(
                f"WITH te AS (\n"
                f"    SELECT s.term_code, MIN(s.term_start_date) AS tstart, COUNT(e.enrollment_id) AS term_enr\n"
                f"    FROM sections s\n"
                f"    JOIN enrollments e ON e.section_id = s.section_id\n"
                f"    WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY s.term_code\n"
                f")\n"
                f"SELECT term_code, term_enr,\n"
                f"       LAG(term_enr) OVER (ORDER BY tstart) AS prev_term_enr,\n"
                f"       SUM(term_enr) OVER (ORDER BY tstart ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_enr\n"
                f"FROM te\n"
                f"ORDER BY tstart ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each major's percentage share of total scholarship amount_usd awarded between {w0} and {w1}. "
                f"Columns: major, major_aid (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by major_aid descending, major ascending."
            ),
            gold_sql=(
                f"WITH ma AS (\n"
                f"    SELECT st.major, SUM(sc.amount_usd) AS raw_aid\n"
                f"    FROM students st\n"
                f"    JOIN scholarships sc ON sc.student_id = st.student_id\n"
                f"    WHERE sc.award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY st.major\n"
                f")\n"
                f"SELECT major, ROUND(raw_aid, 2) AS major_aid,\n"
                f"       ROUND(100.0 * raw_aid / NULLIF(SUM(raw_aid) OVER (), 0), 2) AS share_pct\n"
                f"FROM ma\n"
                f"ORDER BY major_aid DESC, major ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT i.instructor_id, i.instructor_name, COUNT(s.section_id) AS section_count\n"
            f"FROM instructors i\n"
            f"LEFT JOIN sections s ON s.instructor_id = i.instructor_id\n"
            f"WHERE s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY i.instructor_id, i.instructor_name\n"
            f"ORDER BY i.instructor_id ASC;"
        )
        gold = (
            f"SELECT i.instructor_id, i.instructor_name, COUNT(s.section_id) AS section_count\n"
            f"FROM instructors i\n"
            f"LEFT JOIN sections s ON s.instructor_id = i.instructor_id AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY i.instructor_id, i.instructor_name\n"
            f"ORDER BY i.instructor_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so instructors who taught zero sections starting between {w0} and {w1} stay in the output "
                f"with section_count = 0. Columns: instructor_id, instructor_name, section_count. Sorted by instructor_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT st.student_id, COUNT(e.enrollment_id) AS comp_enr, ROUND(SUM(sc.amount_usd), 2) AS total_aid\n"
            f"FROM students st\n"
            f"JOIN enrollments e ON e.student_id = st.student_id\n"
            f"JOIN sections s ON s.section_id = e.section_id\n"
            f"JOIN scholarships sc ON sc.student_id = st.student_id\n"
            f"WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}' "
            f"AND sc.award_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY st.student_id\n"
            f"ORDER BY st.student_id ASC;"
        )
        gold = (
            f"WITH enr_s AS (\n"
            f"    SELECT e.student_id, COUNT(e.enrollment_id) AS ecnt\n"
            f"    FROM enrollments e JOIN sections s ON s.section_id = e.section_id\n"
            f"    WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY e.student_id\n"
            f"),\n"
            f"sc_s AS (\n"
            f"    SELECT student_id, SUM(amount_usd) AS aid FROM scholarships WHERE award_date BETWEEN '{w0}' AND '{w1}' GROUP BY student_id\n"
            f")\n"
            f"SELECT enr_s.student_id, enr_s.ecnt AS comp_enr, ROUND(sc_s.aid, 2) AS total_aid\n"
            f"FROM enr_s\n"
            f"JOIN sc_s ON sc_s.student_id = enr_s.student_id\n"
            f"ORDER BY enr_s.student_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining enrollments and scholarships per student in {w0}..{w1} does not create "
                f"Cartesian fan-out inflating comp_enr and total_aid. Columns: student_id, comp_enr, total_aid. Sorted by student_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT c.faculty, COUNT(*) AS graded_rows\n"
            f"FROM courses c\n"
            f"JOIN sections s ON s.course_id = c.course_id\n"
            f"JOIN enrollments e ON e.section_id = s.section_id\n"
            f"JOIN grades g ON g.enrollment_id = e.enrollment_id\n"
            f"WHERE s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.faculty\n"
            f"ORDER BY c.faculty ASC;"
        )
        gold = (
            f"SELECT c.faculty, COUNT(g.numeric_score) AS graded_rows\n"
            f"FROM courses c\n"
            f"JOIN sections s ON s.course_id = c.course_id\n"
            f"JOIN enrollments e ON e.section_id = s.section_id\n"
            f"JOIN grades g ON g.enrollment_id = e.enrollment_id\n"
            f"WHERE e.status = 'completed' AND s.term_start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.faculty\n"
            f"ORDER BY c.faculty ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so graded_rows counts only completed enrollments in sections starting between {w0} and {w1} "
                f"that have a non-null numeric_score. Columns: faculty, graded_rows. Sorted by faculty ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_faculty_scores", "moderate", "join_having", True, "Filter completed enrollments and group by course faculty.", m1),
        TaskSpec("m2_fund_recipients", "moderate", "null_distinct_having", False, "Use COUNT(DISTINCT student_id) for repeated awards from the same fund.", m2),
        TaskSpec("m3_advised_credits", "moderate", "filter_agg", False, "Filter advisor_id IS NOT NULL and e.status = 'completed'.", m3),
        TaskSpec("h1_student_aid_left", "hard", "left_join_coalesce", True, "Keep all students via LEFT JOIN with award_date filter in ON.", h1),
        TaskSpec("h2_unenrolled_students", "hard", "left_join_antijoin", False, "Anti-join students against completed enrollments in window.", h2),
        TaskSpec("h3_faculty_drop_rate", "hard", "conditional_agg", False, "Compute 100.0 * dropped_enr / NULLIF(total_enr, 0).", h3),
        TaskSpec("h4_student_credits_vs_aid", "hard", "preagg_fanout", True, "Aggregate credits and scholarships per student_id in separate CTEs.", h4),
        TaskSpec("x1_major_gpa_rank", "extra_hard", "window_cte", True, "Compute credit-weighted GPA per student first, then DENSE_RANK by major.", x1),
        TaskSpec("x2_term_enr_lag", "extra_hard", "window_lag_running", True, "Order terms chronologically by term_start_date for LAG and cumulative SUM.", x2),
        TaskSpec("x3_major_aid_share", "extra_hard", "share_of_total", True, "Divide major_aid by SUM(raw_aid) OVER () for share_pct.", x3),
        TaskSpec("b1_instructor_left_where", "bug_repair", "bug_left_join_where", True, "Move term_start_date filter from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_enr_scholarship_fanout", "bug_repair", "bug_fanout", True, "Aggregate enrollments and scholarships separately before joining on student_id.", b2),
        TaskSpec("b3_grade_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(g.numeric_score) and filter e.status = 'completed'.", b3),
    ]


# =============================================================================
# 11. PROPERTY RENTALS
# =============================================================================

_PROP_DDL = """CREATE TABLE landlords (
    landlord_id INTEGER PRIMARY KEY,
    landlord_name TEXT NOT NULL,
    portfolio_tier TEXT NOT NULL
);

CREATE TABLE properties (
    property_id INTEGER PRIMARY KEY,
    landlord_id INTEGER NOT NULL REFERENCES landlords(landlord_id),
    property_name TEXT NOT NULL,
    city TEXT NOT NULL,
    year_built INTEGER NOT NULL
);

CREATE TABLE units (
    unit_id INTEGER PRIMARY KEY,
    property_id INTEGER NOT NULL REFERENCES properties(property_id),
    unit_number TEXT NOT NULL,
    bedrooms INTEGER NOT NULL,
    sqft INTEGER NOT NULL
);

CREATE TABLE tenants (
    tenant_id INTEGER PRIMARY KEY,
    tenant_name TEXT NOT NULL,
    credit_band TEXT,
    move_in_year INTEGER NOT NULL
);

CREATE TABLE leases (
    lease_id INTEGER PRIMARY KEY,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    tenant_id INTEGER NOT NULL REFERENCES tenants(tenant_id),
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    monthly_rent REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE rent_charges (
    charge_id INTEGER PRIMARY KEY,
    lease_id INTEGER NOT NULL REFERENCES leases(lease_id),
    due_date TEXT NOT NULL,
    amount_due REAL NOT NULL,
    amount_paid REAL,
    status TEXT NOT NULL
);

CREATE TABLE maintenance_tickets (
    ticket_id INTEGER PRIMARY KEY,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    opened_date TEXT NOT NULL,
    closed_date TEXT,
    category TEXT NOT NULL,
    repair_cost REAL,
    status TEXT NOT NULL
);"""


def _prop_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1111)
    ll_rows = [
        (1, f"Oakridge Holdings {seed % 7}", "institutional"),
        (2, f"Harborview Group {seed % 7}", "regional"),
        (3, f"Crestline Partners {seed % 7}", "institutional"),
        (4, f"Bayside Trust {seed % 7}", "boutique"),
    ]
    cities = ["Austin", "Denver", "Seattle", "Boston"]
    prop_rows = []
    for pid in range(1, 9):
        prop_rows.append((pid, ((pid - 1) % 4) + 1, f"Residences-{pid}-{seed % 5}", cities[(pid - 1) % 4], rng.randint(1995, 2022)))

    unit_rows = []
    uid = 1
    for pid in range(1, 9):
        for k in range(2):
            unit_rows.append((uid, pid, f"{pid}0{k + 1}", rng.choice([1, 2, 3]), rng.choice([650, 920, 1250])))
            uid += 1

    ten_rows = []
    for tid in range(1, 16):
        cb = None if tid in (2, 9) else rng.choice(["prime", "near_prime", "subprime"])
        ten_rows.append((tid, f"Tenant-{seed % 11}-{tid:02d}", cb, rng.choice([2022, 2023, 2024])))

    # Units 15, 16 get ZERO leases; tenants 14, 15 get ZERO leases
    lease_rows = []
    chg_rows = []
    tkt_rows = []
    lid = 1
    cid = 1
    tkid = 1
    tied_rent = round(2150.0 + (seed % 7) * 50.0, 2)
    for u_idx in range(1, 15):
        sdate = rand_date(rng, "2023-10-01", "2024-04-01")
        edate = add_days(sdate, 365 * 2)
        mrent = tied_rent if u_idx in (2, 3) else round(rng.uniform(1350.0, 3600.0), 2)
        lst = "terminated" if u_idx == 13 else "active"
        lease_rows.append((lid, u_idx, u_idx, sdate, edate, mrent, lst))

        for j in range(rng.randint(4, 7)):
            ddate = rand_date(rng, "2024-01-05", "2025-12-05")
            st = "waived" if (j == 0 and u_idx % 4 == 0) else rng.choice(["paid", "paid", "paid", "late", "unpaid"])
            apaid = None if st in ("unpaid", "waived") else (mrent if st == "paid" else round(mrent * 0.7, 2))
            chg_rows.append((cid, lid, ddate, mrent, apaid, st))
            cid += 1

        # Maintenance tickets: multiple per unit (fan-out with rent_charges via unit_id!)
        for j in range(rng.randint(2, 4)):
            odate = rand_date(rng, "2024-01-12", "2025-11-28")
            st = "cancelled" if (j == 0 and u_idx % 5 == 0) else rng.choice(["closed", "closed", "open"])
            cdate = add_days(odate, rng.randint(1, 14)) if st == "closed" else None
            rcost = None if tkid % 4 == 0 else round(rng.uniform(85.0, 1250.0), 2)
            tkt_rows.append((tkid, u_idx, odate, cdate, rng.choice(["plumbing", "hvac", "electrical", "appliance"]), rcost, st))
            tkid += 1
        lid += 1

    return join_inserts([
        make_inserts("landlords", ["landlord_id", "landlord_name", "portfolio_tier"], ll_rows),
        make_inserts("properties", ["property_id", "landlord_id", "property_name", "city", "year_built"], prop_rows),
        make_inserts("units", ["unit_id", "property_id", "unit_number", "bedrooms", "sqft"], unit_rows),
        make_inserts("tenants", ["tenant_id", "tenant_name", "credit_band", "move_in_year"], ten_rows),
        make_inserts("leases", ["lease_id", "unit_id", "tenant_id", "start_date", "end_date", "monthly_rent", "status"], lease_rows),
        make_inserts("rent_charges", ["charge_id", "lease_id", "due_date", "amount_due", "amount_paid", "status"], chg_rows),
        make_inserts("maintenance_tickets", ["ticket_id", "unit_id", "opened_date", "closed_date", "category", "repair_cost", "status"], tkt_rows),
    ])


def _prop_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_c = [3, 4, 3, 5, 3, 2, 3, 4, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"List each city with at least {min_c} non-waived rent charges due between {w0} and {w1}. "
                f"Columns: city, charge_count, total_collected (SUM(COALESCE(amount_paid, 0)), rounded to 2 decimals). "
                f"Sorted by total_collected descending, city ascending."
            ),
            gold_sql=(
                f"SELECT pr.city, COUNT(rc.charge_id) AS charge_count, "
                f"ROUND(SUM(COALESCE(rc.amount_paid, 0.0)), 2) AS total_collected\n"
                f"FROM properties pr\n"
                f"JOIN units u ON u.property_id = pr.property_id\n"
                f"JOIN leases l ON l.unit_id = u.unit_id\n"
                f"JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
                f"WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY pr.city\n"
                f"HAVING COUNT(rc.charge_id) >= {min_c}\n"
                f"ORDER BY total_collected DESC, pr.city ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_c}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For closed maintenance tickets opened between {w0} and {w1} (closed_date is not null), compute average "
                f"resolution days (julianday(closed_date) - julianday(opened_date)) by category. "
                f"Columns: category, closed_tickets, avg_resolve_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT category, COUNT(ticket_id) AS closed_tickets, "
                f"ROUND(AVG(julianday(closed_date) - julianday(opened_date)), 2) AS avg_resolve_days\n"
                f"FROM maintenance_tickets\n"
                f"WHERE status = 'closed' AND closed_date IS NOT NULL AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY category;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For tenants with a non-null credit_band, count distinct active leases and sum amount_paid "
                f"(treating NULL as 0) on non-waived rent charges due between {w0} and {w1}. "
                f"Columns: credit_band, active_leases, total_paid (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT t.credit_band, COUNT(DISTINCT l.lease_id) AS active_leases, "
                f"ROUND(SUM(COALESCE(rc.amount_paid, 0.0)), 2) AS total_paid\n"
                f"FROM tenants t\n"
                f"JOIN leases l ON l.tenant_id = t.tenant_id\n"
                f"JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
                f"WHERE t.credit_band IS NOT NULL AND l.status = 'active' AND rc.status != 'waived' "
                f"AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY t.credit_band;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every unit, report total collected rent (COALESCE(amount_paid, 0)) on non-waived charges due between {w0} and {w1}, "
                f"preserving vacant units with 0.0. Columns: unit_id, unit_number, collected_rent (rounded to 2 decimals). "
                f"Sorted by collected_rent descending, unit_id ascending."
            ),
            gold_sql=(
                f"SELECT u.unit_id, u.unit_number, ROUND(COALESCE(SUM(rc.amount_paid), 0.0), 2) AS collected_rent\n"
                f"FROM units u\n"
                f"LEFT JOIN leases l ON l.unit_id = u.unit_id\n"
                f"LEFT JOIN rent_charges rc ON rc.lease_id = l.lease_id AND rc.status != 'waived' "
                f"AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY u.unit_id, u.unit_number\n"
                f"ORDER BY collected_rent DESC, u.unit_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find units that had ZERO non-cancelled maintenance tickets opened between {w0} and {w1}. "
                f"Columns: unit_id, unit_number, property_id."
            ),
            gold_sql=(
                f"SELECT u.unit_id, u.unit_number, u.property_id\n"
                f"FROM units u\n"
                f"LEFT JOIN maintenance_tickets mt ON mt.unit_id = u.unit_id AND mt.status != 'cancelled' "
                f"AND mt.opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE mt.ticket_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By landlord_name, compute total non-waived rent charges, unpaid-or-late charges (status IN ('late', 'unpaid')), "
                f"and delinquency percentage (rounded to 2 decimals) for due_date between {w0} and {w1}. "
                f"Columns: landlord_name, total_charges, delinquent_charges, delinquency_pct."
            ),
            gold_sql=(
                f"SELECT ll.landlord_name, COUNT(rc.charge_id) AS total_charges, "
                f"SUM(CASE WHEN rc.status IN ('late', 'unpaid') THEN 1 ELSE 0 END) AS delinquent_charges, "
                f"ROUND(100.0 * SUM(CASE WHEN rc.status IN ('late', 'unpaid') THEN 1 ELSE 0 END) / NULLIF(COUNT(rc.charge_id), 0), 2) AS delinquency_pct\n"
                f"FROM landlords ll\n"
                f"JOIN properties pr ON pr.landlord_id = ll.landlord_id\n"
                f"JOIN units u ON u.property_id = pr.property_id\n"
                f"JOIN leases l ON l.unit_id = u.unit_id\n"
                f"JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
                f"WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ll.landlord_id, ll.landlord_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every property, compute net operating income as total rent amount_paid (due_date in {w0}..{w1}, non-waived) "
                f"minus total maintenance repair_cost (opened_date in {w0}..{w1}, non-cancelled) without fan-out between charges and tickets. "
                f"Columns: property_id, property_name, rent_collected, repair_spend, net_income (all rounded to 2 decimals). Sorted by property_id ascending."
            ),
            gold_sql=(
                f"WITH rent_p AS (\n"
                f"    SELECT u.property_id, SUM(COALESCE(rc.amount_paid, 0.0)) AS rcol\n"
                f"    FROM units u JOIN leases l ON l.unit_id = u.unit_id JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
                f"    WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY u.property_id\n"
                f"),\n"
                f"maint_p AS (\n"
                f"    SELECT u.property_id, SUM(COALESCE(mt.repair_cost, 0.0)) AS mcost\n"
                f"    FROM units u JOIN maintenance_tickets mt ON mt.unit_id = u.unit_id\n"
                f"    WHERE mt.status != 'cancelled' AND mt.opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY u.property_id\n"
                f")\n"
                f"SELECT pr.property_id, pr.property_name, "
                f"ROUND(COALESCE(r.rcol, 0.0), 2) AS rent_collected, "
                f"ROUND(COALESCE(m.mcost, 0.0), 2) AS repair_spend, "
                f"ROUND(COALESCE(r.rcol, 0.0) - COALESCE(m.mcost, 0.0), 2) AS net_income\n"
                f"FROM properties pr\n"
                f"LEFT JOIN rent_p r ON r.property_id = pr.property_id\n"
                f"LEFT JOIN maint_p m ON m.property_id = pr.property_id\n"
                f"ORDER BY pr.property_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1][v % 10]
        return RenderedTask(
            question=(
                f"Rank properties within each city by total collected rent (non-waived charges due between {w0} and {w1}) "
                f"using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: city, property_id, collected_rent (rounded to 2 decimals), city_rank. "
                f"Sorted by city ascending, city_rank ascending, property_id ascending."
            ),
            gold_sql=(
                f"WITH pr_rev AS (\n"
                f"    SELECT pr.city, pr.property_id, ROUND(SUM(COALESCE(rc.amount_paid, 0.0)), 2) AS collected_rent\n"
                f"    FROM properties pr\n"
                f"    JOIN units u ON u.property_id = pr.property_id\n"
                f"    JOIN leases l ON l.unit_id = u.unit_id\n"
                f"    JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
                f"    WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY pr.city, pr.property_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT city, property_id, collected_rent,\n"
                f"           DENSE_RANK() OVER (PARTITION BY city ORDER BY collected_rent DESC) AS city_rank\n"
                f"    FROM pr_rev\n"
                f")\n"
                f"SELECT city, property_id, collected_rent, city_rank\n"
                f"FROM rk\n"
                f"WHERE city_rank <= {top_k}\n"
                f"ORDER BY city ASC, city_rank ASC, property_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly total non-waived rent collected between {w0} and {w1}, along with prior month total (LAG) "
                f"and cumulative total across months. "
                f"Columns: due_month, monthly_collected, prev_collected, cumulative_collected (all rounded to 2 decimals). Sorted by due_month ascending."
            ),
            gold_sql=(
                f"WITH mr AS (\n"
                f"    SELECT substr(due_date, 1, 7) AS due_month, ROUND(SUM(COALESCE(amount_paid, 0.0)), 2) AS monthly_collected\n"
                f"    FROM rent_charges\n"
                f"    WHERE status != 'waived' AND due_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(due_date, 1, 7)\n"
                f")\n"
                f"SELECT due_month, monthly_collected,\n"
                f"       LAG(monthly_collected) OVER (ORDER BY due_month) AS prev_collected,\n"
                f"       ROUND(SUM(monthly_collected) OVER (ORDER BY due_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_collected\n"
                f"FROM mr\n"
                f"ORDER BY due_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each maintenance category's share of total non-cancelled repair_cost for tickets opened between {w0} and {w1}. "
                f"Columns: category, cat_cost (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by cat_cost descending, category ascending."
            ),
            gold_sql=(
                f"WITH mc AS (\n"
                f"    SELECT category, SUM(COALESCE(repair_cost, 0.0)) AS raw_cost\n"
                f"    FROM maintenance_tickets\n"
                f"    WHERE status != 'cancelled' AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY category\n"
                f")\n"
                f"SELECT category, ROUND(raw_cost, 2) AS cat_cost,\n"
                f"       ROUND(100.0 * raw_cost / NULLIF(SUM(raw_cost) OVER (), 0), 2) AS share_pct\n"
                f"FROM mc\n"
                f"ORDER BY cat_cost DESC, category ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT t.tenant_id, t.tenant_name, COUNT(rc.charge_id) AS paid_charges\n"
            f"FROM tenants t\n"
            f"LEFT JOIN leases l ON l.tenant_id = t.tenant_id\n"
            f"LEFT JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
            f"WHERE rc.status = 'paid' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY t.tenant_id, t.tenant_name\n"
            f"ORDER BY t.tenant_id ASC;"
        )
        gold = (
            f"SELECT t.tenant_id, t.tenant_name, COUNT(rc.charge_id) AS paid_charges\n"
            f"FROM tenants t\n"
            f"LEFT JOIN leases l ON l.tenant_id = t.tenant_id\n"
            f"LEFT JOIN rent_charges rc ON rc.lease_id = l.lease_id AND rc.status = 'paid' "
            f"AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY t.tenant_id, t.tenant_name\n"
            f"ORDER BY t.tenant_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so tenants with zero paid rent charges due between {w0} and {w1} stay in the output "
                f"with paid_charges = 0. Columns: tenant_id, tenant_name, paid_charges. Sorted by tenant_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT u.unit_id, ROUND(SUM(COALESCE(rc.amount_paid, 0.0)), 2) AS rent_paid, "
            f"ROUND(SUM(COALESCE(mt.repair_cost, 0.0)), 2) AS repair_total\n"
            f"FROM units u\n"
            f"JOIN leases l ON l.unit_id = u.unit_id\n"
            f"JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
            f"JOIN maintenance_tickets mt ON mt.unit_id = u.unit_id\n"
            f"WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}' "
            f"AND mt.status != 'cancelled' AND mt.opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY u.unit_id\n"
            f"ORDER BY u.unit_id ASC;"
        )
        gold = (
            f"WITH r_u AS (\n"
            f"    SELECT l.unit_id, SUM(COALESCE(rc.amount_paid, 0.0)) AS rpaid\n"
            f"    FROM leases l JOIN rent_charges rc ON rc.lease_id = l.lease_id\n"
            f"    WHERE rc.status != 'waived' AND rc.due_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY l.unit_id\n"
            f"),\n"
            f"m_u AS (\n"
            f"    SELECT unit_id, SUM(COALESCE(repair_cost, 0.0)) AS mcost\n"
            f"    FROM maintenance_tickets\n"
            f"    WHERE status != 'cancelled' AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY unit_id\n"
            f")\n"
            f"SELECT r_u.unit_id, ROUND(r_u.rpaid, 2) AS rent_paid, ROUND(m_u.mcost, 2) AS repair_total\n"
            f"FROM r_u\n"
            f"JOIN m_u ON m_u.unit_id = r_u.unit_id\n"
            f"ORDER BY r_u.unit_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining rent_charges and maintenance_tickets per unit in {w0}..{w1} does not create "
                f"Cartesian fan-out inflating rent_paid and repair_total. Columns: unit_id, rent_paid, repair_total. Sorted by unit_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT category, COUNT(*) AS priced_tickets\n"
            f"FROM maintenance_tickets\n"
            f"WHERE opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY category\n"
            f"ORDER BY category ASC;"
        )
        gold = (
            f"SELECT category, COUNT(repair_cost) AS priced_tickets\n"
            f"FROM maintenance_tickets\n"
            f"WHERE status != 'cancelled' AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY category\n"
            f"ORDER BY category ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so priced_tickets counts only non-cancelled maintenance tickets opened between {w0} and {w1} "
                f"that have a non-null repair_cost. Columns: category, priced_tickets. Sorted by category ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_city_collected", "moderate", "join_having", True, "Exclude waived charges and COALESCE NULL amount_paid.", m1),
        TaskSpec("m2_ticket_resolve_days", "moderate", "date_arithmetic", False, "Filter closed_date IS NOT NULL and use julianday difference.", m2),
        TaskSpec("m3_credit_active_leases", "moderate", "null_distinct_having", False, "Filter credit_band IS NOT NULL and use COUNT(DISTINCT lease_id).", m3),
        TaskSpec("h1_unit_rent_left", "hard", "left_join_coalesce", True, "Keep vacant units via LEFT JOIN with charge filters in ON.", h1),
        TaskSpec("h2_zero_ticket_units", "hard", "left_join_antijoin", False, "LEFT JOIN non-cancelled tickets in window and check ticket_id IS NULL.", h2),
        TaskSpec("h3_landlord_delinquency", "hard", "conditional_agg", False, "Compute 100.0 * delinquent / NULLIF(total_charges, 0).", h3),
        TaskSpec("h4_property_noi", "hard", "preagg_fanout", True, "Pre-aggregate rent_charges and maintenance_tickets per property_id in separate CTEs.", h4),
        TaskSpec("x1_city_property_rank", "extra_hard", "window_cte", True, "Sum collected rent per property first, then DENSE_RANK by city.", x1),
        TaskSpec("x2_monthly_rent_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM due_date, then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_maint_category_share", "extra_hard", "share_of_total", True, "Divide cat_cost by SUM(raw_cost) OVER () for share_pct.", x3),
        TaskSpec("b1_tenant_left_where", "bug_repair", "bug_left_join_where", True, "Move charge filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_rent_maint_fanout", "bug_repair", "bug_fanout", True, "Aggregate rent_charges and maintenance_tickets per unit_id before joining.", b2),
        TaskSpec("b3_repair_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(repair_cost) and exclude cancelled tickets.", b3),
    ]


# =============================================================================
# 12. AIRLINE OPS
# =============================================================================

_AIRLINE_DDL = """CREATE TABLE airports (
    airport_id INTEGER PRIMARY KEY,
    iata_code TEXT NOT NULL,
    city TEXT NOT NULL,
    country TEXT NOT NULL
);

CREATE TABLE aircraft (
    aircraft_id INTEGER PRIMARY KEY,
    tail_num TEXT NOT NULL,
    model TEXT NOT NULL,
    seat_capacity INTEGER NOT NULL
);

CREATE TABLE routes (
    route_id INTEGER PRIMARY KEY,
    origin_airport_id INTEGER NOT NULL REFERENCES airports(airport_id),
    dest_airport_id INTEGER NOT NULL REFERENCES airports(airport_id),
    distance_km INTEGER NOT NULL
);

CREATE TABLE flights (
    flight_id INTEGER PRIMARY KEY,
    route_id INTEGER NOT NULL REFERENCES routes(route_id),
    aircraft_id INTEGER NOT NULL REFERENCES aircraft(aircraft_id),
    flight_date TEXT NOT NULL,
    status TEXT NOT NULL,
    block_minutes INTEGER
);

CREATE TABLE bookings (
    booking_id INTEGER PRIMARY KEY,
    flight_id INTEGER NOT NULL REFERENCES flights(flight_id),
    cabin_class TEXT NOT NULL,
    fare_usd REAL NOT NULL,
    booked_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE crew_assignments (
    assignment_id INTEGER PRIMARY KEY,
    flight_id INTEGER NOT NULL REFERENCES flights(flight_id),
    crew_code TEXT NOT NULL,
    role TEXT NOT NULL
);

CREATE TABLE delays (
    delay_id INTEGER PRIMARY KEY,
    flight_id INTEGER NOT NULL REFERENCES flights(flight_id),
    reason_code TEXT NOT NULL,
    delay_minutes INTEGER NOT NULL
);"""


def _airline_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 1212)
    ap_rows = [
        (1, "JFK", "New York", "US"),
        (2, "ORD", "Chicago", "US"),
        (3, "LHR", "London", "UK"),
        (4, "FRA", "Frankfurt", "DE"),
        (5, "CPH", "Copenhagen", "DK"),
        (6, "KEF", "Reykjavik", "IS"),
    ]
    ac_rows = [
        (1, f"N{seed % 9 + 1}01A", "A320neo", 180),
        (2, f"N{seed % 9 + 1}02A", "A320neo", 180),
        (3, f"N{seed % 9 + 1}03B", "B737-8", 172),
        (4, f"N{seed % 9 + 1}04W", "A350-900", 300),
        (5, f"N{seed % 9 + 1}05W", "B787-9", 290),
        (6, f"N{seed % 9 + 1}06S", "A321LR", 206),
    ]
    rt_rows = [
        (1, 1, 3, 5540),
        (2, 1, 2, 1190),
        (3, 2, 4, 6970),
        (4, 3, 5, 980),
        (5, 4, 5, 680),
        (6, 5, 6, 2100),  # route 6 gets zero flights!
    ]

    # Aircraft 6 gets ZERO flights; route 6 gets ZERO flights
    fl_rows = []
    bk_rows = []
    cr_rows = []
    dl_rows = []
    fid = 1
    bid = 1
    cid = 1
    did = 1
    tied_fare = round(420.0 + (seed % 7) * 20.0, 2)
    for rid in range(1, 6):
        for j in range(rng.randint(6, 9)):
            ac_id = rng.randint(1, 5)
            fdate = rand_date(rng, "2024-01-10", "2025-12-10")
            st = "cancelled" if (j == 0 and rid % 2 == 0) else "operated"
            bmin = None if (st == "cancelled" or fid % 6 == 0) else rng.randint(95, 520)
            fl_rows.append((fid, rid, ac_id, fdate, st, bmin))

            # Bookings: 3-5 per flight
            for k in range(rng.randint(3, 5)):
                cab = rng.choice(["economy", "economy", "premium", "business"])
                fare = tied_fare if (rid in (2, 3) and j == 1 and k == 0) else round(rng.uniform(140.0, 1850.0), 2)
                bst = "refunded" if (st == "cancelled" or k == 0 and fid % 4 == 0) else "confirmed"
                bk_rows.append((bid, fid, cab, fare, add_days(fdate, -rng.randint(3, 45)), bst))
                bid += 1

            if st == "operated":
                # 2-3 crew assignments (fan-out with bookings!)
                for role in ["captain", "first_officer", "purser"]:
                    cr_rows.append((cid, fid, f"CRW-{(fid + cid) % 18 + 1:02d}", role))
                    cid += 1
                # Delays: some flights get 2 delay reasons (fan-out with bookings!)
                if fid % 2 == 0:
                    n_dl = 2 if fid % 4 == 0 else 1
                    for _ in range(n_dl):
                        dl_rows.append((did, fid, rng.choice(["weather", "atc", "maintenance", "late_inbound"]), rng.randint(10, 145)))
                        did += 1
            fid += 1

    return join_inserts([
        make_inserts("airports", ["airport_id", "iata_code", "city", "country"], ap_rows),
        make_inserts("aircraft", ["aircraft_id", "tail_num", "model", "seat_capacity"], ac_rows),
        make_inserts("routes", ["route_id", "origin_airport_id", "dest_airport_id", "distance_km"], rt_rows),
        make_inserts("flights", ["flight_id", "route_id", "aircraft_id", "flight_date", "status", "block_minutes"], fl_rows),
        make_inserts("bookings", ["booking_id", "flight_id", "cabin_class", "fare_usd", "booked_date", "status"], bk_rows),
        make_inserts("crew_assignments", ["assignment_id", "flight_id", "crew_code", "role"], cr_rows),
        make_inserts("delays", ["delay_id", "flight_id", "reason_code", "delay_minutes"], dl_rows),
    ])


def _airline_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_b = [3, 4, 3, 5, 3, 2, 3, 4, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"List each origin airport iata_code with at least {min_b} confirmed bookings on operated flights "
                f"dated between {w0} and {w1}. Columns: origin_iata, confirmed_bookings, fare_revenue (rounded to 2 decimals). "
                f"Sorted by fare_revenue descending, origin_iata ascending."
            ),
            gold_sql=(
                f"SELECT ap.iata_code AS origin_iata, COUNT(b.booking_id) AS confirmed_bookings, "
                f"ROUND(SUM(b.fare_usd), 2) AS fare_revenue\n"
                f"FROM airports ap\n"
                f"JOIN routes r ON r.origin_airport_id = ap.airport_id\n"
                f"JOIN flights f ON f.route_id = r.route_id\n"
                f"JOIN bookings b ON b.flight_id = f.flight_id\n"
                f"WHERE f.status = 'operated' AND b.status = 'confirmed' "
                f"AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ap.airport_id, ap.iata_code\n"
                f"HAVING COUNT(b.booking_id) >= {min_b}\n"
                f"ORDER BY fare_revenue DESC, origin_iata ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_b}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For operated flights dated between {w0} and {w1}, compute average booking lead time in days "
                f"(julianday(flight_date) - julianday(booked_date)) for confirmed bookings by cabin_class. "
                f"Columns: cabin_class, booking_count, avg_lead_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT b.cabin_class, COUNT(b.booking_id) AS booking_count, "
                f"ROUND(AVG(julianday(f.flight_date) - julianday(b.booked_date)), 2) AS avg_lead_days\n"
                f"FROM flights f\n"
                f"JOIN bookings b ON b.flight_id = f.flight_id\n"
                f"WHERE f.status = 'operated' AND b.status = 'confirmed' "
                f"AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY b.cabin_class;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For delays on operated flights dated between {w0} and {w1}, report distinct delayed flights and total "
                f"delay_minutes by reason_code. Columns: reason_code, delayed_flights, total_delay_min."
            ),
            gold_sql=(
                f"SELECT d.reason_code, COUNT(DISTINCT d.flight_id) AS delayed_flights, SUM(d.delay_minutes) AS total_delay_min\n"
                f"FROM delays d\n"
                f"JOIN flights f ON f.flight_id = d.flight_id\n"
                f"WHERE f.status = 'operated' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.reason_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every aircraft, report total operated flights and total delay_minutes on operated flights dated "
                f"between {w0} and {w1}, keeping idle aircraft at 0 and 0 without double-counting flights when multiple delays occur. "
                f"Columns: aircraft_id, tail_num, operated_flights, total_delay_min. "
                f"Sorted by total_delay_min descending, aircraft_id ascending."
            ),
            gold_sql=(
                f"WITH dl_f AS (\n"
                f"    SELECT flight_id, SUM(delay_minutes) AS dmin FROM delays GROUP BY flight_id\n"
                f")\n"
                f"SELECT ac.aircraft_id, ac.tail_num, COUNT(f.flight_id) AS operated_flights, "
                f"COALESCE(SUM(df.dmin), 0) AS total_delay_min\n"
                f"FROM aircraft ac\n"
                f"LEFT JOIN flights f ON f.aircraft_id = ac.aircraft_id AND f.status = 'operated' "
                f"AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN dl_f df ON df.flight_id = f.flight_id\n"
                f"GROUP BY ac.aircraft_id, ac.tail_num\n"
                f"ORDER BY total_delay_min DESC, ac.aircraft_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find routes that had ZERO operated flights dated between {w0} and {w1}. "
                f"Columns: route_id, origin_iata, dest_iata."
            ),
            gold_sql=(
                f"SELECT r.route_id, orig.iata_code AS origin_iata, dest.iata_code AS dest_iata\n"
                f"FROM routes r\n"
                f"JOIN airports orig ON orig.airport_id = r.origin_airport_id\n"
                f"JOIN airports dest ON dest.airport_id = r.dest_airport_id\n"
                f"LEFT JOIN flights f ON f.route_id = r.route_id AND f.status = 'operated' "
                f"AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE f.flight_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By aircraft model, compute total scheduled flights, cancelled flights, and cancellation percentage "
                f"(rounded to 2 decimals) for flight_date between {w0} and {w1}. "
                f"Columns: model, total_flights, cancelled_flights, cancel_pct."
            ),
            gold_sql=(
                f"SELECT ac.model, COUNT(f.flight_id) AS total_flights, "
                f"SUM(CASE WHEN f.status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_flights, "
                f"ROUND(100.0 * SUM(CASE WHEN f.status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(f.flight_id), 0), 2) AS cancel_pct\n"
                f"FROM aircraft ac\n"
                f"JOIN flights f ON f.aircraft_id = ac.aircraft_id\n"
                f"WHERE f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY ac.model;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each route with operated flights between {w0} and {w1}, compute total confirmed fare revenue and "
                f"total delay_minutes without fan-out between bookings and delays. "
                f"Columns: route_id, fare_revenue (rounded to 2 decimals), total_delay_min. Sorted by route_id ascending."
            ),
            gold_sql=(
                f"WITH bk_f AS (\n"
                f"    SELECT flight_id, SUM(fare_usd) AS rev FROM bookings WHERE status = 'confirmed' GROUP BY flight_id\n"
                f"),\n"
                f"dl_f AS (\n"
                f"    SELECT flight_id, SUM(delay_minutes) AS dmin FROM delays GROUP BY flight_id\n"
                f")\n"
                f"SELECT f.route_id, ROUND(COALESCE(SUM(b.rev), 0.0), 2) AS fare_revenue, "
                f"COALESCE(SUM(d.dmin), 0) AS total_delay_min\n"
                f"FROM flights f\n"
                f"LEFT JOIN bk_f b ON b.flight_id = f.flight_id\n"
                f"LEFT JOIN dl_f d ON d.flight_id = f.flight_id\n"
                f"WHERE f.status = 'operated' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY f.route_id\n"
                f"ORDER BY f.route_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank routes within each origin airport country by total confirmed fare revenue on operated flights "
                f"between {w0} and {w1} using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: origin_country, route_id, fare_revenue (rounded to 2 decimals), country_rank. "
                f"Sorted by origin_country ascending, country_rank ascending, route_id ascending."
            ),
            gold_sql=(
                f"WITH rr AS (\n"
                f"    SELECT ap.country AS origin_country, r.route_id, ROUND(SUM(b.fare_usd), 2) AS fare_revenue\n"
                f"    FROM airports ap\n"
                f"    JOIN routes r ON r.origin_airport_id = ap.airport_id\n"
                f"    JOIN flights f ON f.route_id = r.route_id\n"
                f"    JOIN bookings b ON b.flight_id = f.flight_id\n"
                f"    WHERE f.status = 'operated' AND b.status = 'confirmed' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY ap.country, r.route_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT origin_country, route_id, fare_revenue,\n"
                f"           DENSE_RANK() OVER (PARTITION BY origin_country ORDER BY fare_revenue DESC) AS country_rank\n"
                f"    FROM rr\n"
                f")\n"
                f"SELECT origin_country, route_id, fare_revenue, country_rank\n"
                f"FROM rk\n"
                f"WHERE country_rank <= {top_k}\n"
                f"ORDER BY origin_country ASC, country_rank ASC, route_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly confirmed fare revenue on operated flights dated between {w0} and {w1}, along with previous "
                f"month revenue (LAG) and cumulative revenue across months. "
                f"Columns: flight_month, monthly_rev, prev_rev, cumulative_rev (all rounded to 2 decimals). Sorted by flight_month ascending."
            ),
            gold_sql=(
                f"WITH mf AS (\n"
                f"    SELECT substr(f.flight_date, 1, 7) AS flight_month, ROUND(SUM(b.fare_usd), 2) AS monthly_rev\n"
                f"    FROM flights f\n"
                f"    JOIN bookings b ON b.flight_id = f.flight_id\n"
                f"    WHERE f.status = 'operated' AND b.status = 'confirmed' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(f.flight_date, 1, 7)\n"
                f")\n"
                f"SELECT flight_month, monthly_rev,\n"
                f"       LAG(monthly_rev) OVER (ORDER BY flight_month) AS prev_rev,\n"
                f"       ROUND(SUM(monthly_rev) OVER (ORDER BY flight_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_rev\n"
                f"FROM mf\n"
                f"ORDER BY flight_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each cabin_class's percentage share of confirmed fare revenue on operated flights dated between {w0} and {w1}. "
                f"Columns: cabin_class, cabin_rev (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by cabin_rev descending, cabin_class ascending."
            ),
            gold_sql=(
                f"WITH cr AS (\n"
                f"    SELECT b.cabin_class, SUM(b.fare_usd) AS raw_rev\n"
                f"    FROM flights f\n"
                f"    JOIN bookings b ON b.flight_id = f.flight_id\n"
                f"    WHERE f.status = 'operated' AND b.status = 'confirmed' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY b.cabin_class\n"
                f")\n"
                f"SELECT cabin_class, ROUND(raw_rev, 2) AS cabin_rev,\n"
                f"       ROUND(100.0 * raw_rev / NULLIF(SUM(raw_rev) OVER (), 0), 2) AS share_pct\n"
                f"FROM cr\n"
                f"ORDER BY cabin_rev DESC, cabin_class ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT ac.aircraft_id, ac.tail_num, COUNT(f.flight_id) AS op_flights\n"
            f"FROM aircraft ac\n"
            f"LEFT JOIN flights f ON f.aircraft_id = ac.aircraft_id\n"
            f"WHERE f.status = 'operated' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ac.aircraft_id, ac.tail_num\n"
            f"ORDER BY ac.aircraft_id ASC;"
        )
        gold = (
            f"SELECT ac.aircraft_id, ac.tail_num, COUNT(f.flight_id) AS op_flights\n"
            f"FROM aircraft ac\n"
            f"LEFT JOIN flights f ON f.aircraft_id = ac.aircraft_id AND f.status = 'operated' "
            f"AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ac.aircraft_id, ac.tail_num\n"
            f"ORDER BY ac.aircraft_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so aircraft with zero operated flights between {w0} and {w1} stay in the result "
                f"with op_flights = 0. Columns: aircraft_id, tail_num, op_flights. Sorted by aircraft_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT f.route_id, ROUND(SUM(b.fare_usd), 2) AS fare_rev, COUNT(ca.assignment_id) AS crew_slots\n"
            f"FROM flights f\n"
            f"JOIN bookings b ON b.flight_id = f.flight_id\n"
            f"JOIN crew_assignments ca ON ca.flight_id = f.flight_id\n"
            f"WHERE f.status = 'operated' AND b.status = 'confirmed' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY f.route_id\n"
            f"ORDER BY f.route_id ASC;"
        )
        gold = (
            f"WITH bk_f AS (\n"
            f"    SELECT flight_id, SUM(fare_usd) AS rev FROM bookings WHERE status = 'confirmed' GROUP BY flight_id\n"
            f"),\n"
            f"cr_f AS (\n"
            f"    SELECT flight_id, COUNT(assignment_id) AS ccnt FROM crew_assignments GROUP BY flight_id\n"
            f")\n"
            f"SELECT f.route_id, ROUND(SUM(bk_f.rev), 2) AS fare_rev, SUM(cr_f.ccnt) AS crew_slots\n"
            f"FROM flights f\n"
            f"JOIN bk_f ON bk_f.flight_id = f.flight_id\n"
            f"JOIN cr_f ON cr_f.flight_id = f.flight_id\n"
            f"WHERE f.status = 'operated' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY f.route_id\n"
            f"ORDER BY f.route_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining bookings and crew_assignments on operated flights between {w0} and {w1} "
                f"does not create fan-out inflating fare_rev and crew_slots. Columns: route_id, fare_rev, crew_slots. Sorted by route_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT ac.model, COUNT(*) AS timed_flights\n"
            f"FROM aircraft ac\n"
            f"JOIN flights f ON f.aircraft_id = ac.aircraft_id\n"
            f"WHERE f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ac.model\n"
            f"ORDER BY ac.model ASC;"
        )
        gold = (
            f"SELECT ac.model, COUNT(f.block_minutes) AS timed_flights\n"
            f"FROM aircraft ac\n"
            f"JOIN flights f ON f.aircraft_id = ac.aircraft_id\n"
            f"WHERE f.status = 'operated' AND f.flight_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY ac.model\n"
            f"ORDER BY ac.model ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so timed_flights counts only operated flights between {w0} and {w1} "
                f"that have a non-null block_minutes value. Columns: model, timed_flights. Sorted by model ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_origin_fare_rev", "moderate", "join_having", True, "Filter operated flights and confirmed bookings before grouping by origin airport.", m1),
        TaskSpec("m2_cabin_booking_lead", "moderate", "date_arithmetic", False, "Use julianday(flight_date) - julianday(booked_date) for lead days.", m2),
        TaskSpec("m3_delay_reasons", "moderate", "null_distinct_having", False, "Use COUNT(DISTINCT d.flight_id) when flights have multiple delay rows.", m3),
        TaskSpec("h1_aircraft_delay_left", "hard", "left_join_coalesce", True, "Pre-aggregate delays per flight_id before LEFT JOIN from aircraft.", h1),
        TaskSpec("h2_unflown_routes", "hard", "left_join_antijoin", False, "LEFT JOIN operated flights in window and check flight_id IS NULL.", h2),
        TaskSpec("h3_model_cancel_rate", "hard", "conditional_agg", False, "Compute 100.0 * cancelled_flights / NULLIF(total_flights, 0).", h3),
        TaskSpec("h4_route_rev_vs_delay", "hard", "preagg_fanout", True, "Pre-aggregate confirmed bookings and delays per flight_id in separate CTEs.", h4),
        TaskSpec("x1_country_route_rank", "extra_hard", "window_cte", True, "Sum confirmed revenue per route first, then DENSE_RANK by origin country.", x1),
        TaskSpec("x2_monthly_rev_lag", "extra_hard", "window_lag_running", True, "Aggregate monthly confirmed revenue, then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_cabin_rev_share", "extra_hard", "share_of_total", True, "Divide cabin_rev by SUM(raw_rev) OVER () for share_pct.", x3),
        TaskSpec("b1_aircraft_left_where", "bug_repair", "bug_left_join_where", True, "Move flight filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_booking_crew_fanout", "bug_repair", "bug_fanout", True, "Aggregate bookings and crew_assignments per flight_id before joining.", b2),
        TaskSpec("b3_block_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(f.block_minutes) and filter f.status = 'operated'.", b3),
    ]


TRAIN_DOMAINS_C = [
    DomainSchema(
        domain="insurance_claims",
        split="train",
        description="Policyholders, coverages, policies, claims, adjusters, multi-tranche payouts, and inspections.",
        tables=("policyholders", "coverages", "policies", "adjusters", "claims", "payouts", "inspections"),
        ddl=_INS_DDL,
        generate_inserts=_ins_inserts,
        tasks=tuple(_ins_tasks()),
    ),
    DomainSchema(
        domain="university_registrar",
        split="train",
        description="University faculties, courses, term sections, student enrollments, grades, and scholarships.",
        tables=("instructors", "courses", "sections", "students", "enrollments", "grades", "scholarships"),
        ddl=_UNI_DDL,
        generate_inserts=_uni_inserts,
        tasks=tuple(_uni_tasks()),
    ),
    DomainSchema(
        domain="property_rentals",
        split="train",
        description="Residential landlords, properties, rental units, tenants, leases, rent charges, and maintenance.",
        tables=("landlords", "properties", "units", "tenants", "leases", "rent_charges", "maintenance_tickets"),
        ddl=_PROP_DDL,
        generate_inserts=_prop_inserts,
        tasks=tuple(_prop_tasks()),
    ),
    DomainSchema(
        domain="airline_ops",
        split="train",
        description="Airports, aircraft fleet, routes, flights, cabin bookings, crew rosters, and operational delays.",
        tables=("airports", "aircraft", "routes", "flights", "bookings", "crew_assignments", "delays"),
        ddl=_AIRLINE_DDL,
        generate_inserts=_airline_inserts,
        tasks=tuple(_airline_tasks()),
    ),
]
