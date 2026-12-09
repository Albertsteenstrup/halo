"""Train domains 5-8: fintech_ledger, hr_payroll, ci_telemetry, fleet_maintenance."""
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
# 5. FINTECH LEDGER
# =============================================================================

_FINTECH_DDL = """CREATE TABLE fee_tiers (
    tier_id INTEGER PRIMARY KEY,
    tier_name TEXT NOT NULL,
    bps_fee INTEGER NOT NULL,
    monthly_min_volume REAL NOT NULL
);

CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    handle TEXT NOT NULL,
    country TEXT NOT NULL,
    kyc_level TEXT,
    tier_id INTEGER NOT NULL REFERENCES fee_tiers(tier_id),
    joined_date TEXT NOT NULL
);

CREATE TABLE wallets (
    wallet_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(user_id),
    currency TEXT NOT NULL,
    opened_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE fx_rates (
    rate_id INTEGER PRIMARY KEY,
    currency TEXT NOT NULL,
    rate_month TEXT NOT NULL,
    usd_rate REAL NOT NULL
);

CREATE TABLE merchants (
    merchant_id INTEGER PRIMARY KEY,
    merchant_name TEXT NOT NULL,
    mcc_category TEXT NOT NULL,
    risk_band TEXT NOT NULL
);

CREATE TABLE transactions (
    tx_id INTEGER PRIMARY KEY,
    wallet_id INTEGER NOT NULL REFERENCES wallets(wallet_id),
    merchant_id INTEGER REFERENCES merchants(merchant_id),
    tx_date TEXT NOT NULL,
    tx_type TEXT NOT NULL,
    amount_orig REAL NOT NULL,
    fee_orig REAL,
    status TEXT NOT NULL
);

CREATE TABLE disputes (
    dispute_id INTEGER PRIMARY KEY,
    tx_id INTEGER NOT NULL REFERENCES transactions(tx_id),
    opened_date TEXT NOT NULL,
    resolved_date TEXT,
    outcome TEXT,
    refunded_orig REAL
);"""


def _fintech_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 505)
    tier_rows = [
        (1, "Standard", 150, 0.0),
        (2, "Plus", 95, 5000.0),
        (3, "Pro", 50, 25000.0),
    ]
    n_users = rng.randint(12, 15)
    countries = ["US", "GB", "SG", "CA"]
    user_rows = []
    for uid in range(1, n_users + 1):
        kyc = None if uid in (2, 7) else rng.choice(["basic", "verified", "enhanced"])
        user_rows.append((uid, f"usr_{seed % 11}_{uid:02d}", countries[(uid - 1) % 4], kyc, ((uid - 1) % 3) + 1, rand_date(rng, "2023-03-01", "2024-05-01")))

    # FX rates for every month 2024-01..2025-12 for USD, EUR, GBP
    fx_rows = []
    rid = 1
    base_fx = {"USD": 1.0, "EUR": round(1.06 + (seed % 5) * 0.01, 3), "GBP": round(1.24 + (seed % 5) * 0.01, 3)}
    for yr in (2024, 2025):
        for mo in range(1, 13):
            rm = f"{yr}-{mo:02d}"
            for cur, br in base_fx.items():
                jitter = 0.0 if cur == "USD" else round(((mo % 4) - 1.5) * 0.01, 3)
                fx_rows.append((rid, cur, rm, round(br + jitter, 3)))
                rid += 1

    merch_rows = [
        (1, f"CloudHost-{seed % 7}", "SaaS", "low"),
        (2, f"AeroTickets-{seed % 7}", "Travel", "medium"),
        (3, f"ByteMarket-{seed % 7}", "Retail", "low"),
        (4, f"NovaGaming-{seed % 7}", "Digital", "high"),
        (5, f"FreshGrocer-{seed % 7}", "Retail", "low"),
        (6, f"LuxWatches-{seed % 7}", "Retail", "high"),
    ]

    # Last 2 users have wallets with ZERO transactions (or user n_users has zero wallets)
    wal_rows = []
    wid = 1
    currencies = ["USD", "EUR", "GBP"]
    for uid in range(1, n_users):
        n_w = 2 if uid <= 4 else 1
        for k in range(n_w):
            cur = currencies[(uid + k) % 3]
            wal_rows.append((wid, uid, cur, rand_date(rng, "2023-06-01", "2024-06-01"), "frozen" if wid == 13 else "active"))
            wid += 1

    tx_rows = []
    disp_rows = []
    txid = 1
    did = 1
    tied_amt = round(220.0 + (seed % 9) * 15.0, 2)
    for w in wal_rows[:-2]:
        w_id = w[0]
        n_tx = rng.randint(4, 7)
        for j in range(n_tx):
            tdate = rand_date(rng, "2024-01-10", "2025-12-10")
            ttype = rng.choice(["card_spend", "card_spend", "transfer", "topup"])
            mid = None if ttype == "topup" else rng.randint(1, 5)  # merchant 6 gets zero tx!
            amt = tied_amt if (w_id in (2, 3) and j == 0) else round(rng.uniform(25.0, 1400.0), 2)
            fee = None if txid % 4 == 0 else round(amt * 0.015, 2)
            st = "reversed" if (j == 0 and w_id % 3 == 0) else rng.choice(["posted", "posted", "posted", "pending"])
            tx_rows.append((txid, w_id, mid, tdate, ttype, amt, fee, st))

            if st == "posted" and ttype == "card_spend" and txid % 4 == 0:
                odate = add_days(tdate, rng.randint(2, 10))
                resolved = None if did % 3 == 0 else add_days(odate, rng.randint(5, 20))
                outc = None if resolved is None else rng.choice(["won_user", "won_merchant"])
                ref = round(amt * 0.5, 2) if outc == "won_user" else (0.0 if outc == "won_merchant" else None)
                disp_rows.append((did, txid, odate, resolved, outc, ref))
                did += 1
                # Second dispute record on occasional tx to create fan-out!
                if txid % 8 == 0:
                    disp_rows.append((did, txid, add_days(odate, 12), add_days(odate, 22), "won_merchant", 0.0))
                    did += 1
            txid += 1

    return join_inserts([
        make_inserts("fee_tiers", ["tier_id", "tier_name", "bps_fee", "monthly_min_volume"], tier_rows),
        make_inserts("users", ["user_id", "handle", "country", "kyc_level", "tier_id", "joined_date"], user_rows),
        make_inserts("wallets", ["wallet_id", "user_id", "currency", "opened_date", "status"], wal_rows),
        make_inserts("fx_rates", ["rate_id", "currency", "rate_month", "usd_rate"], fx_rows),
        make_inserts("merchants", ["merchant_id", "merchant_name", "mcc_category", "risk_band"], merch_rows),
        make_inserts("transactions", ["tx_id", "wallet_id", "merchant_id", "tx_date", "tx_type", "amount_orig", "fee_orig", "status"], tx_rows),
        make_inserts("disputes", ["dispute_id", "tx_id", "opened_date", "resolved_date", "outcome", "refunded_orig"], disp_rows),
    ])


def _fintech_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_tx = [2, 3, 2, 3, 2, 1, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"List each mcc_category with at least {min_tx} posted card_spend transactions between {w0} and {w1}. "
                f"Convert amount_orig to USD by joining fx_rates on wallet currency and substr(tx_date, 1, 7) = rate_month. "
                f"Columns: mcc_category, tx_count, volume_usd (rounded to 2 decimals). Sorted by volume_usd descending, mcc_category ascending."
            ),
            gold_sql=(
                f"SELECT m.mcc_category, COUNT(t.tx_id) AS tx_count, "
                f"ROUND(SUM(t.amount_orig * fx.usd_rate), 2) AS volume_usd\n"
                f"FROM merchants m\n"
                f"JOIN transactions t ON t.merchant_id = m.merchant_id\n"
                f"JOIN wallets w ON w.wallet_id = t.wallet_id\n"
                f"JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"WHERE t.status = 'posted' AND t.tx_type = 'card_spend' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY m.mcc_category\n"
                f"HAVING COUNT(t.tx_id) >= {min_tx}\n"
                f"ORDER BY volume_usd DESC, m.mcc_category ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_tx}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For users with non-null kyc_level, compute distinct wallets used and total posted fee_orig "
                f"(treating NULL fee_orig as 0) across transactions between {w0} and {w1}. "
                f"Columns: kyc_level, active_wallets, total_fees (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT u.kyc_level, COUNT(DISTINCT w.wallet_id) AS active_wallets, "
                f"ROUND(SUM(COALESCE(t.fee_orig, 0.0)), 2) AS total_fees\n"
                f"FROM users u\n"
                f"JOIN wallets w ON w.user_id = u.user_id\n"
                f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
                f"WHERE u.kyc_level IS NOT NULL AND t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY u.kyc_level;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For resolved disputes (resolved_date is not null) opened between {w0} and {w1}, compute average days to resolve "
                f"(julianday(resolved_date) - julianday(opened_date)) by outcome. "
                f"Columns: outcome, dispute_count, avg_resolve_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT outcome, COUNT(dispute_id) AS dispute_count, "
                f"ROUND(AVG(julianday(resolved_date) - julianday(opened_date)), 2) AS avg_resolve_days\n"
                f"FROM disputes\n"
                f"WHERE resolved_date IS NOT NULL AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY outcome;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every user, report total posted transaction volume in USD between {w0} and {w1} "
                f"(join fx_rates on wallet currency and tx month), preserving users without posted activity at 0.0. "
                f"Columns: user_id, handle, volume_usd (rounded to 2 decimals). Sorted by volume_usd descending, user_id ascending."
            ),
            gold_sql=(
                f"SELECT u.user_id, u.handle, "
                f"ROUND(COALESCE(SUM(t.amount_orig * fx.usd_rate), 0.0), 2) AS volume_usd\n"
                f"FROM users u\n"
                f"LEFT JOIN wallets w ON w.user_id = u.user_id\n"
                f"LEFT JOIN transactions t ON t.wallet_id = w.wallet_id AND t.status = 'posted' "
                f"AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"GROUP BY u.user_id, u.handle\n"
                f"ORDER BY volume_usd DESC, u.user_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Identify merchants that received ZERO posted transactions between {w0} and {w1}. "
                f"Columns: merchant_id, merchant_name, risk_band."
            ),
            gold_sql=(
                f"SELECT m.merchant_id, m.merchant_name, m.risk_band\n"
                f"FROM merchants m\n"
                f"LEFT JOIN transactions t ON t.merchant_id = m.merchant_id AND t.status = 'posted' "
                f"AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE t.tx_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By wallet currency, calculate total transactions, reversed transactions, and reversal rate percentage "
                f"(rounded to 2 decimals) for tx_date between {w0} and {w1}. "
                f"Columns: currency, total_tx, reversed_tx, reversal_pct."
            ),
            gold_sql=(
                f"SELECT w.currency, COUNT(t.tx_id) AS total_tx, "
                f"SUM(CASE WHEN t.status = 'reversed' THEN 1 ELSE 0 END) AS reversed_tx, "
                f"ROUND(100.0 * SUM(CASE WHEN t.status = 'reversed' THEN 1 ELSE 0 END) / NULLIF(COUNT(t.tx_id), 0), 2) AS reversal_pct\n"
                f"FROM wallets w\n"
                f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
                f"WHERE t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY w.currency;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each user with posted transactions between {w0} and {w1}, compute total posted USD volume and "
                f"total disputed refund amount in USD (using transaction month fx_rate) without fan-out when a transaction has multiple disputes. "
                f"Columns: user_id, handle, posted_usd, disputed_refund_usd (rounded to 2 decimals). Sorted by user_id ascending."
            ),
            gold_sql=(
                f"WITH disp_tx AS (\n"
                f"    SELECT tx_id, SUM(COALESCE(refunded_orig, 0.0)) AS ref_orig\n"
                f"    FROM disputes\n"
                f"    GROUP BY tx_id\n"
                f")\n"
                f"SELECT u.user_id, u.handle, "
                f"ROUND(SUM(t.amount_orig * fx.usd_rate), 2) AS posted_usd, "
                f"ROUND(COALESCE(SUM(d.ref_orig * fx.usd_rate), 0.0), 2) AS disputed_refund_usd\n"
                f"FROM users u\n"
                f"JOIN wallets w ON w.user_id = u.user_id\n"
                f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
                f"JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"LEFT JOIN disp_tx d ON d.tx_id = t.tx_id\n"
                f"WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY u.user_id, u.handle\n"
                f"ORDER BY u.user_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank users within each country by posted USD transaction volume between {w0} and {w1} using DENSE_RANK "
                f"(keep ranks <= {top_k}). Columns: country, user_id, volume_usd (rounded to 2 decimals), country_rank. "
                f"Sorted by country ascending, country_rank ascending, user_id ascending."
            ),
            gold_sql=(
                f"WITH uvol AS (\n"
                f"    SELECT u.country, u.user_id, ROUND(SUM(t.amount_orig * fx.usd_rate), 2) AS volume_usd\n"
                f"    FROM users u\n"
                f"    JOIN wallets w ON w.user_id = u.user_id\n"
                f"    JOIN transactions t ON t.wallet_id = w.wallet_id\n"
                f"    JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"    WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY u.country, u.user_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT country, user_id, volume_usd,\n"
                f"           DENSE_RANK() OVER (PARTITION BY country ORDER BY volume_usd DESC) AS country_rank\n"
                f"    FROM uvol\n"
                f")\n"
                f"SELECT country, user_id, volume_usd, country_rank\n"
                f"FROM rk\n"
                f"WHERE country_rank <= {top_k}\n"
                f"ORDER BY country ASC, country_rank ASC, user_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly posted USD volume between {w0} and {w1}, along with previous month USD volume (LAG) "
                f"and cumulative running USD volume. "
                f"Columns: tx_month, monthly_usd, prev_usd, running_usd (all rounded to 2 decimals). Sorted by tx_month ascending."
            ),
            gold_sql=(
                f"WITH mv AS (\n"
                f"    SELECT substr(t.tx_date, 1, 7) AS tx_month, ROUND(SUM(t.amount_orig * fx.usd_rate), 2) AS monthly_usd\n"
                f"    FROM transactions t\n"
                f"    JOIN wallets w ON w.wallet_id = t.wallet_id\n"
                f"    JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"    WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(t.tx_date, 1, 7)\n"
                f")\n"
                f"SELECT tx_month, monthly_usd,\n"
                f"       LAG(monthly_usd) OVER (ORDER BY tx_month) AS prev_usd,\n"
                f"       ROUND(SUM(monthly_usd) OVER (ORDER BY tx_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running_usd\n"
                f"FROM mv\n"
                f"ORDER BY tx_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each fee_tier's percentage share of total posted USD transaction volume between {w0} and {w1}. "
                f"Columns: tier_name, tier_usd (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by tier_usd descending, tier_name ascending."
            ),
            gold_sql=(
                f"WITH tv AS (\n"
                f"    SELECT ft.tier_name, SUM(t.amount_orig * fx.usd_rate) AS raw_usd\n"
                f"    FROM fee_tiers ft\n"
                f"    JOIN users u ON u.tier_id = ft.tier_id\n"
                f"    JOIN wallets w ON w.user_id = u.user_id\n"
                f"    JOIN transactions t ON t.wallet_id = w.wallet_id\n"
                f"    JOIN fx_rates fx ON fx.currency = w.currency AND fx.rate_month = substr(t.tx_date, 1, 7)\n"
                f"    WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY ft.tier_id, ft.tier_name\n"
                f")\n"
                f"SELECT tier_name, ROUND(raw_usd, 2) AS tier_usd,\n"
                f"       ROUND(100.0 * raw_usd / NULLIF(SUM(raw_usd) OVER (), 0), 2) AS share_pct\n"
                f"FROM tv\n"
                f"ORDER BY tier_usd DESC, tier_name ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT m.merchant_id, m.merchant_name, COUNT(t.tx_id) AS posted_tx\n"
            f"FROM merchants m\n"
            f"LEFT JOIN transactions t ON t.merchant_id = m.merchant_id\n"
            f"WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY m.merchant_id, m.merchant_name\n"
            f"ORDER BY m.merchant_id ASC;"
        )
        gold = (
            f"SELECT m.merchant_id, m.merchant_name, COUNT(t.tx_id) AS posted_tx\n"
            f"FROM merchants m\n"
            f"LEFT JOIN transactions t ON t.merchant_id = m.merchant_id AND t.status = 'posted' "
            f"AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY m.merchant_id, m.merchant_name\n"
            f"ORDER BY m.merchant_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so merchants with zero posted transactions between {w0} and {w1} remain in the output "
                f"with posted_tx = 0. Columns: merchant_id, merchant_name, posted_tx. Sorted by merchant_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT w.wallet_id, ROUND(SUM(t.amount_orig), 2) AS total_orig, COUNT(d.dispute_id) AS dispute_cnt\n"
            f"FROM wallets w\n"
            f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
            f"LEFT JOIN disputes d ON d.tx_id = t.tx_id\n"
            f"WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.wallet_id\n"
            f"ORDER BY w.wallet_id ASC;"
        )
        gold = (
            f"WITH disp_c AS (\n"
            f"    SELECT tx_id, COUNT(dispute_id) AS dcnt FROM disputes GROUP BY tx_id\n"
            f")\n"
            f"SELECT w.wallet_id, ROUND(SUM(t.amount_orig), 2) AS total_orig, "
            f"COALESCE(SUM(dc.dcnt), 0) AS dispute_cnt\n"
            f"FROM wallets w\n"
            f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
            f"LEFT JOIN disp_c dc ON dc.tx_id = t.tx_id\n"
            f"WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.wallet_id\n"
            f"ORDER BY w.wallet_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so multiple disputes on one posted transaction between {w0} and {w1} do not double-count "
                f"t.amount_orig. Columns: wallet_id, total_orig, dispute_cnt. Sorted by wallet_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT w.currency, COUNT(*) AS fee_charged_tx\n"
            f"FROM wallets w\n"
            f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
            f"WHERE t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.currency\n"
            f"ORDER BY w.currency ASC;"
        )
        gold = (
            f"SELECT w.currency, COUNT(t.fee_orig) AS fee_charged_tx\n"
            f"FROM wallets w\n"
            f"JOIN transactions t ON t.wallet_id = w.wallet_id\n"
            f"WHERE t.status = 'posted' AND t.tx_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.currency\n"
            f"ORDER BY w.currency ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so fee_charged_tx counts only posted transactions between {w0} and {w1} "
                f"that have a non-null fee_orig. Columns: currency, fee_charged_tx. Sorted by currency ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_mcc_volume_usd", "moderate", "join_having", True, "Join fx_rates on currency and YYYY-MM month, filter posted card_spend.", m1),
        TaskSpec("m2_kyc_fees", "moderate", "null_distinct_having", False, "Filter kyc_level IS NOT NULL and COALESCE NULL fee_orig.", m2),
        TaskSpec("m3_dispute_resolve_days", "moderate", "date_arithmetic", False, "Filter resolved_date IS NOT NULL and use julianday difference.", m3),
        TaskSpec("h1_user_usd_left", "hard", "left_join_coalesce", True, "Keep all users via LEFT JOINs with posted/date filters in ON.", h1),
        TaskSpec("h2_quiet_merchants", "hard", "left_join_antijoin", False, "LEFT JOIN filtered posted transactions and test tx_id IS NULL.", h2),
        TaskSpec("h3_currency_reversal_rate", "hard", "conditional_agg", False, "Use floating-point 100.0 * reversed_tx / NULLIF(total_tx, 0).", h3),
        TaskSpec("h4_user_posted_vs_disputed", "hard", "preagg_fanout", True, "Aggregate disputes by tx_id before joining to transactions.", h4),
        TaskSpec("x1_country_user_rank", "extra_hard", "window_cte", True, "Aggregate user USD volume first, then DENSE_RANK by country.", x1),
        TaskSpec("x2_monthly_usd_lag_run", "extra_hard", "window_lag_running", True, "Aggregate monthly USD volume then apply LAG and cumulative SUM.", x2),
        TaskSpec("x3_tier_usd_share", "extra_hard", "share_of_total", True, "Divide tier_usd by SUM(raw_usd) OVER () for share_pct.", x3),
        TaskSpec("b1_merchant_left_where", "bug_repair", "bug_left_join_where", True, "Move transaction filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_dispute_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate dispute count per tx_id before joining to transactions.", b2),
        TaskSpec("b3_fee_null_and_status", "bug_repair", "bug_null_count", True, "Use COUNT(t.fee_orig) and filter t.status = 'posted'.", b3),
    ]


# =============================================================================
# 6. HR PAYROLL
# =============================================================================

_HR_DDL = """CREATE TABLE departments_hr (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL,
    cost_center TEXT NOT NULL
);

CREATE TABLE salary_bands (
    band_id INTEGER PRIMARY KEY,
    band_code TEXT NOT NULL,
    min_salary REAL NOT NULL,
    max_salary REAL NOT NULL
);

CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    emp_name TEXT NOT NULL,
    dept_id INTEGER NOT NULL REFERENCES departments_hr(dept_id),
    band_id INTEGER NOT NULL REFERENCES salary_bands(band_id),
    manager_id INTEGER REFERENCES employees(emp_id),
    base_salary REAL NOT NULL,
    hire_date TEXT NOT NULL,
    termination_date TEXT
);

CREATE TABLE timecards (
    timecard_id INTEGER PRIMARY KEY,
    emp_id INTEGER NOT NULL REFERENCES employees(emp_id),
    work_date TEXT NOT NULL,
    regular_hours REAL NOT NULL,
    overtime_hours REAL,
    status TEXT NOT NULL
);

CREATE TABLE leave_requests (
    leave_id INTEGER PRIMARY KEY,
    emp_id INTEGER NOT NULL REFERENCES employees(emp_id),
    leave_type TEXT NOT NULL,
    start_date TEXT NOT NULL,
    days_taken REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE bonuses (
    bonus_id INTEGER PRIMARY KEY,
    emp_id INTEGER NOT NULL REFERENCES employees(emp_id),
    award_date TEXT NOT NULL,
    bonus_type TEXT NOT NULL,
    amount REAL NOT NULL
);

CREATE TABLE performance_reviews (
    review_id INTEGER PRIMARY KEY,
    emp_id INTEGER NOT NULL REFERENCES employees(emp_id),
    review_date TEXT NOT NULL,
    rating INTEGER,
    reviewer_id INTEGER REFERENCES employees(emp_id)
);"""


def _hr_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 606)
    dept_rows = [
        (1, "Engineering", "CC-100"),
        (2, "Product", "CC-200"),
        (3, "Sales", "CC-300"),
        (4, "Operations", "CC-400"),
    ]
    band_rows = [
        (1, "L3", 70000.0, 95000.0),
        (2, "L4", 95000.0, 130000.0),
        (3, "L5", 130000.0, 175000.0),
        (4, "L6", 175000.0, 230000.0),
    ]
    n_emp = rng.randint(13, 16)
    emp_rows = []
    tied_sal = round(112000.0 + (seed % 7) * 2000.0, 2)
    for eid in range(1, n_emp + 1):
        did = ((eid - 1) % 4) + 1
        bid = ((eid - 1) % 4) + 1
        mgr = None if eid <= 4 else ((eid - 1) % 4) + 1
        bmin, bmax = band_rows[bid - 1][2], band_rows[bid - 1][3]
        sal = tied_sal if eid in (5, 6) else round(rng.uniform(bmin, bmax), 2)
        hdate = rand_date(rng, "2020-01-01", "2024-04-01")
        tdate = rand_date(rng, "2025-05-01", "2025-11-01") if eid in (n_emp - 1,) else None
        emp_rows.append((eid, f"Emp-{seed % 17}-{eid:02d}", did, bid, mgr, sal, hdate, tdate))

    # Timecards: last 2 employees get ZERO timecards; some rejected, some NULL overtime
    tc_rows = []
    tcid = 1
    for eid in range(1, n_emp - 1):
        for j in range(rng.randint(4, 7)):
            wdate = rand_date(rng, "2024-01-10", "2025-12-10")
            reg = round(rng.choice([32.0, 36.0, 40.0]), 1)
            ot = None if tcid % 3 == 0 else round(rng.choice([0.0, 2.5, 5.0, 8.0]), 1)
            st = "rejected" if (j == 0 and eid % 3 == 0) else "approved"
            tc_rows.append((tcid, eid, wdate, reg, ot, st))
            tcid += 1

    # Leave requests: fan-out with bonuses on emp_id!
    lv_rows = []
    lid = 1
    for eid in range(1, n_emp - 2):
        for j in range(rng.randint(2, 4)):
            sdate = rand_date(rng, "2024-01-15", "2025-12-01")
            st = "denied" if (j == 0 and eid % 4 == 0) else "approved"
            lv_rows.append((lid, eid, rng.choice(["vacation", "sick", "parental"]), sdate, rng.choice([1.0, 2.0, 3.0, 5.0]), st))
            lid += 1

    # Bonuses: leave last 3 employees with ZERO bonuses
    bon_rows = []
    bid = 1
    tied_bonus = round(4500.0 + (seed % 5) * 500.0, 2)
    for eid in range(1, n_emp - 2):
        for j in range(rng.randint(2, 3)):
            adate = rand_date(rng, "2024-02-01", "2025-12-05")
            amt = tied_bonus if (eid in (2, 3) and j == 0) else round(rng.uniform(1500.0, 12000.0), 2)
            bon_rows.append((bid, eid, adate, rng.choice(["annual", "spot", "retention"]), amt))
            bid += 1

    # Performance reviews: some rating NULL
    rev_rows = []
    rid = 1
    for eid in range(1, n_emp):
        for j in range(rng.randint(1, 3)):
            rdate = rand_date(rng, "2024-02-01", "2025-12-01")
            rat = None if rid % 4 == 0 else rng.randint(2, 5)
            rev_rows.append((rid, eid, rdate, rat, ((eid) % 4) + 1))
            rid += 1

    return join_inserts([
        make_inserts("departments_hr", ["dept_id", "dept_name", "cost_center"], dept_rows),
        make_inserts("salary_bands", ["band_id", "band_code", "min_salary", "max_salary"], band_rows),
        make_inserts("employees", ["emp_id", "emp_name", "dept_id", "band_id", "manager_id", "base_salary", "hire_date", "termination_date"], emp_rows),
        make_inserts("timecards", ["timecard_id", "emp_id", "work_date", "regular_hours", "overtime_hours", "status"], tc_rows),
        make_inserts("leave_requests", ["leave_id", "emp_id", "leave_type", "start_date", "days_taken", "status"], lv_rows),
        make_inserts("bonuses", ["bonus_id", "emp_id", "award_date", "bonus_type", "amount"], bon_rows),
        make_inserts("performance_reviews", ["review_id", "emp_id", "review_date", "rating", "reviewer_id"], rev_rows),
    ])


def _hr_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_b = [2, 3, 2, 3, 2, 1, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"List each dept_name with at least {min_b} bonus awards dated between {w0} and {w1}. "
                f"Columns: dept_name, bonus_count, total_bonus (rounded to 2 decimals). "
                f"Sorted by total_bonus descending, dept_name ascending."
            ),
            gold_sql=(
                f"SELECT d.dept_name, COUNT(b.bonus_id) AS bonus_count, ROUND(SUM(b.amount), 2) AS total_bonus\n"
                f"FROM departments_hr d\n"
                f"JOIN employees e ON e.dept_id = d.dept_id\n"
                f"JOIN bonuses b ON b.emp_id = e.emp_id\n"
                f"WHERE b.award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.dept_id, d.dept_name\n"
                f"HAVING COUNT(b.bonus_id) >= {min_b}\n"
                f"ORDER BY total_bonus DESC, d.dept_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_b}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For approved timecards worked between {w0} and {w1}, report distinct employees and total overtime_hours "
                f"(treating NULL overtime_hours as 0) per department. "
                f"Columns: dept_name, active_employees, total_overtime (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT d.dept_name, COUNT(DISTINCT t.emp_id) AS active_employees, "
                f"ROUND(SUM(COALESCE(t.overtime_hours, 0.0)), 2) AS total_overtime\n"
                f"FROM departments_hr d\n"
                f"JOIN employees e ON e.dept_id = d.dept_id\n"
                f"JOIN timecards t ON t.emp_id = e.emp_id\n"
                f"WHERE t.status = 'approved' AND t.work_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.dept_id, d.dept_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For performance reviews dated between {w0} and {w1}, count reviews with a non-null rating and compute "
                f"average rating (rounded to 2 decimals) by salary band_code. "
                f"Columns: band_code, rated_reviews, avg_rating."
            ),
            gold_sql=(
                f"SELECT sb.band_code, COUNT(pr.rating) AS rated_reviews, ROUND(AVG(pr.rating), 2) AS avg_rating\n"
                f"FROM salary_bands sb\n"
                f"JOIN employees e ON e.band_id = sb.band_id\n"
                f"JOIN performance_reviews pr ON pr.emp_id = e.emp_id\n"
                f"WHERE pr.review_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY sb.band_id, sb.band_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every employee, return their total approved leave days starting between {w0} and {w1}, "
                f"preserving employees with zero approved leave at 0.0. "
                f"Columns: emp_id, emp_name, leave_days (rounded to 2 decimals). Sorted by leave_days descending, emp_id ascending."
            ),
            gold_sql=(
                f"SELECT e.emp_id, e.emp_name, ROUND(COALESCE(SUM(l.days_taken), 0.0), 2) AS leave_days\n"
                f"FROM employees e\n"
                f"LEFT JOIN leave_requests l ON l.emp_id = e.emp_id AND l.status = 'approved' "
                f"AND l.start_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY e.emp_id, e.emp_name\n"
                f"ORDER BY leave_days DESC, e.emp_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find employees who received ZERO bonus awards dated between {w0} and {w1}. "
                f"Columns: emp_id, emp_name, dept_id."
            ),
            gold_sql=(
                f"SELECT e.emp_id, e.emp_name, e.dept_id\n"
                f"FROM employees e\n"
                f"LEFT JOIN bonuses b ON b.emp_id = e.emp_id AND b.award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE b.bonus_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By department, compute total timecards, rejected timecards, and rejection percentage (rounded to 2 decimals) "
                f"for work_date between {w0} and {w1}. Columns: dept_name, total_cards, rejected_cards, reject_pct."
            ),
            gold_sql=(
                f"SELECT d.dept_name, COUNT(t.timecard_id) AS total_cards, "
                f"SUM(CASE WHEN t.status = 'rejected' THEN 1 ELSE 0 END) AS rejected_cards, "
                f"ROUND(100.0 * SUM(CASE WHEN t.status = 'rejected' THEN 1 ELSE 0 END) / NULLIF(COUNT(t.timecard_id), 0), 2) AS reject_pct\n"
                f"FROM departments_hr d\n"
                f"JOIN employees e ON e.dept_id = d.dept_id\n"
                f"JOIN timecards t ON t.emp_id = e.emp_id\n"
                f"WHERE t.work_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.dept_id, d.dept_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every employee, compute total bonus amount (award_date in {w0}..{w1}) and total approved leave days "
                f"(start_date in {w0}..{w1}) without fan-out between bonuses and leave_requests. "
                f"Columns: emp_id, emp_name, bonus_total, approved_leave_days (both rounded to 2 decimals). Sorted by emp_id ascending."
            ),
            gold_sql=(
                f"WITH bon_e AS (\n"
                f"    SELECT emp_id, SUM(amount) AS bon_sum FROM bonuses WHERE award_date BETWEEN '{w0}' AND '{w1}' GROUP BY emp_id\n"
                f"),\n"
                f"lv_e AS (\n"
                f"    SELECT emp_id, SUM(days_taken) AS lv_sum FROM leave_requests "
                f"WHERE status = 'approved' AND start_date BETWEEN '{w0}' AND '{w1}' GROUP BY emp_id\n"
                f")\n"
                f"SELECT e.emp_id, e.emp_name, "
                f"ROUND(COALESCE(b.bon_sum, 0.0), 2) AS bonus_total, "
                f"ROUND(COALESCE(l.lv_sum, 0.0), 2) AS approved_leave_days\n"
                f"FROM employees e\n"
                f"LEFT JOIN bon_e b ON b.emp_id = e.emp_id\n"
                f"LEFT JOIN lv_e l ON l.emp_id = e.emp_id\n"
                f"ORDER BY e.emp_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank employees within each department by total bonus awards between {w0} and {w1} using DENSE_RANK "
                f"(keep ranks <= {top_k}). Columns: dept_name, emp_id, bonus_total (rounded to 2 decimals), dept_rank. "
                f"Sorted by dept_name ascending, dept_rank ascending, emp_id ascending."
            ),
            gold_sql=(
                f"WITH eb AS (\n"
                f"    SELECT d.dept_name, e.emp_id, ROUND(SUM(b.amount), 2) AS bonus_total\n"
                f"    FROM departments_hr d\n"
                f"    JOIN employees e ON e.dept_id = d.dept_id\n"
                f"    JOIN bonuses b ON b.emp_id = e.emp_id\n"
                f"    WHERE b.award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY d.dept_name, e.emp_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT dept_name, emp_id, bonus_total,\n"
                f"           DENSE_RANK() OVER (PARTITION BY dept_name ORDER BY bonus_total DESC) AS dept_rank\n"
                f"    FROM eb\n"
                f")\n"
                f"SELECT dept_name, emp_id, bonus_total, dept_rank\n"
                f"FROM rk\n"
                f"WHERE dept_rank <= {top_k}\n"
                f"ORDER BY dept_name ASC, dept_rank ASC, emp_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly total bonus payout between {w0} and {w1}, along with previous month bonus payout (LAG) "
                f"and cumulative payout across months. "
                f"Columns: award_month, monthly_bonus, prev_bonus, cumulative_bonus (all rounded to 2 decimals). Sorted by award_month ascending."
            ),
            gold_sql=(
                f"WITH mb AS (\n"
                f"    SELECT substr(award_date, 1, 7) AS award_month, ROUND(SUM(amount), 2) AS monthly_bonus\n"
                f"    FROM bonuses\n"
                f"    WHERE award_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(award_date, 1, 7)\n"
                f")\n"
                f"SELECT award_month, monthly_bonus,\n"
                f"       LAG(monthly_bonus) OVER (ORDER BY award_month) AS prev_bonus,\n"
                f"       ROUND(SUM(monthly_bonus) OVER (ORDER BY award_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_bonus\n"
                f"FROM mb\n"
                f"ORDER BY award_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each department's percentage share of total approved regular_hours worked between {w0} and {w1}. "
                f"Columns: dept_name, total_reg_hours (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by total_reg_hours descending, dept_name ascending."
            ),
            gold_sql=(
                f"WITH dh AS (\n"
                f"    SELECT d.dept_name, SUM(t.regular_hours) AS raw_hrs\n"
                f"    FROM departments_hr d\n"
                f"    JOIN employees e ON e.dept_id = d.dept_id\n"
                f"    JOIN timecards t ON t.emp_id = e.emp_id\n"
                f"    WHERE t.status = 'approved' AND t.work_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY d.dept_id, d.dept_name\n"
                f")\n"
                f"SELECT dept_name, ROUND(raw_hrs, 2) AS total_reg_hours,\n"
                f"       ROUND(100.0 * raw_hrs / NULLIF(SUM(raw_hrs) OVER (), 0), 2) AS share_pct\n"
                f"FROM dh\n"
                f"ORDER BY total_reg_hours DESC, dept_name ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT e.emp_id, e.emp_name, COUNT(t.timecard_id) AS approved_cards\n"
            f"FROM employees e\n"
            f"LEFT JOIN timecards t ON t.emp_id = e.emp_id\n"
            f"WHERE t.status = 'approved' AND t.work_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY e.emp_id, e.emp_name\n"
            f"ORDER BY e.emp_id ASC;"
        )
        gold = (
            f"SELECT e.emp_id, e.emp_name, COUNT(t.timecard_id) AS approved_cards\n"
            f"FROM employees e\n"
            f"LEFT JOIN timecards t ON t.emp_id = e.emp_id AND t.status = 'approved' "
            f"AND t.work_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY e.emp_id, e.emp_name\n"
            f"ORDER BY e.emp_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so employees with zero approved timecards between {w0} and {w1} remain in the output "
                f"with approved_cards = 0. Columns: emp_id, emp_name, approved_cards. Sorted by emp_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT e.emp_id, ROUND(SUM(b.amount), 2) AS bonus_total, ROUND(SUM(l.days_taken), 2) AS leave_days\n"
            f"FROM employees e\n"
            f"JOIN bonuses b ON b.emp_id = e.emp_id\n"
            f"JOIN leave_requests l ON l.emp_id = e.emp_id\n"
            f"WHERE b.award_date BETWEEN '{w0}' AND '{w1}' AND l.status = 'approved' "
            f"AND l.start_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY e.emp_id\n"
            f"ORDER BY e.emp_id ASC;"
        )
        gold = (
            f"WITH bon AS (\n"
            f"    SELECT emp_id, SUM(amount) AS bsum FROM bonuses WHERE award_date BETWEEN '{w0}' AND '{w1}' GROUP BY emp_id\n"
            f"),\n"
            f"lv AS (\n"
            f"    SELECT emp_id, SUM(days_taken) AS lsum FROM leave_requests "
            f"WHERE status = 'approved' AND start_date BETWEEN '{w0}' AND '{w1}' GROUP BY emp_id\n"
            f")\n"
            f"SELECT bon.emp_id, ROUND(bon.bsum, 2) AS bonus_total, ROUND(lv.lsum, 2) AS leave_days\n"
            f"FROM bon\n"
            f"JOIN lv ON lv.emp_id = bon.emp_id\n"
            f"ORDER BY bon.emp_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining bonuses and leave_requests per employee in {w0}..{w1} does not multiply "
                f"bonus_total and leave_days via Cartesian fan-out. Columns: emp_id, bonus_total, leave_days. Sorted by emp_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT d.dept_name, COUNT(*) AS rated_reviews\n"
            f"FROM departments_hr d\n"
            f"JOIN employees e ON e.dept_id = d.dept_id\n"
            f"JOIN performance_reviews pr ON pr.emp_id = e.emp_id\n"
            f"WHERE pr.review_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY d.dept_name\n"
            f"ORDER BY d.dept_name ASC;"
        )
        gold = (
            f"SELECT d.dept_name, COUNT(pr.rating) AS rated_reviews\n"
            f"FROM departments_hr d\n"
            f"JOIN employees e ON e.dept_id = d.dept_id\n"
            f"JOIN performance_reviews pr ON pr.emp_id = e.emp_id\n"
            f"WHERE pr.review_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY d.dept_name\n"
            f"ORDER BY d.dept_name ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so rated_reviews counts only reviews between {w0} and {w1} with a non-null rating. "
                f"Columns: dept_name, rated_reviews. Sorted by dept_name ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_dept_bonuses", "moderate", "join_having", True, "Group bonuses by department and filter with HAVING.", m1),
        TaskSpec("m2_dept_overtime", "moderate", "null_distinct_having", False, "Filter approved timecards and COALESCE NULL overtime_hours.", m2),
        TaskSpec("m3_band_reviews", "moderate", "filter_agg", False, "Use COUNT(pr.rating) to exclude NULL ratings.", m3),
        TaskSpec("h1_emp_leave_left", "hard", "left_join_coalesce", True, "Keep all employees via LEFT JOIN with approved/date filter in ON.", h1),
        TaskSpec("h2_no_bonus_emps", "hard", "left_join_antijoin", False, "LEFT JOIN date-filtered bonuses and test bonus_id IS NULL.", h2),
        TaskSpec("h3_dept_reject_rate", "hard", "conditional_agg", False, "Compute 100.0 * rejected_cards / NULLIF(total_cards, 0).", h3),
        TaskSpec("h4_emp_bonus_and_leave", "hard", "preagg_fanout", True, "Aggregate bonuses and leave_requests per emp_id in separate CTEs.", h4),
        TaskSpec("x1_dept_bonus_rank", "extra_hard", "window_cte", True, "Aggregate bonuses per employee first, then DENSE_RANK by department.", x1),
        TaskSpec("x2_monthly_bonus_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM month, then compute LAG and running total.", x2),
        TaskSpec("x3_dept_hours_share", "extra_hard", "share_of_total", True, "Divide department hours by SUM(raw_hrs) OVER ().", x3),
        TaskSpec("b1_timecard_left_where", "bug_repair", "bug_left_join_where", True, "Move timecard filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_bonus_leave_fanout", "bug_repair", "bug_fanout", True, "Aggregate bonuses and leave_requests in separate CTEs before joining.", b2),
        TaskSpec("b3_rating_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(pr.rating) instead of COUNT(*).", b3),
    ]


# =============================================================================
# 7. CI TELEMETRY
# =============================================================================

_CI_DDL = """CREATE TABLE repositories (
    repo_id INTEGER PRIMARY KEY,
    repo_name TEXT NOT NULL,
    owner_team TEXT NOT NULL,
    primary_lang TEXT NOT NULL
);

CREATE TABLE runners (
    runner_id INTEGER PRIMARY KEY,
    runner_label TEXT NOT NULL,
    arch TEXT NOT NULL,
    hourly_cost_usd REAL NOT NULL
);

CREATE TABLE pipelines (
    pipeline_id INTEGER PRIMARY KEY,
    repo_id INTEGER NOT NULL REFERENCES repositories(repo_id),
    branch_name TEXT NOT NULL,
    triggered_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE jobs (
    job_id INTEGER PRIMARY KEY,
    pipeline_id INTEGER NOT NULL REFERENCES pipelines(pipeline_id),
    runner_id INTEGER NOT NULL REFERENCES runners(runner_id),
    stage_name TEXT NOT NULL,
    duration_sec INTEGER,
    status TEXT NOT NULL
);

CREATE TABLE artifacts (
    artifact_id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(job_id),
    artifact_type TEXT NOT NULL,
    size_mb REAL NOT NULL
);

CREATE TABLE deploys (
    deploy_id INTEGER PRIMARY KEY,
    repo_id INTEGER NOT NULL REFERENCES repositories(repo_id),
    pipeline_id INTEGER NOT NULL REFERENCES pipelines(pipeline_id),
    env_name TEXT NOT NULL,
    deploy_date TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE incidents (
    incident_id INTEGER PRIMARY KEY,
    repo_id INTEGER NOT NULL REFERENCES repositories(repo_id),
    deploy_id INTEGER REFERENCES deploys(deploy_id),
    opened_date TEXT NOT NULL,
    resolved_date TEXT,
    severity TEXT NOT NULL
);"""


def _ci_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 707)
    teams = ["Platform", "CoreAPI", "Payments", "DataEng"]
    langs = ["Python", "Go", "Rust", "TypeScript"]
    repo_rows = []
    for rid in range(1, 11):
        repo_rows.append((rid, f"svc-{rid:02d}-{seed % 9}", teams[(rid - 1) % 4], langs[(rid - 1) % 4]))

    runner_rows = [
        (1, "linux-x86-m", "x86_64", round(0.18 + (seed % 4) * 0.02, 2)),
        (2, "linux-arm-m", "arm64", round(0.14 + (seed % 4) * 0.02, 2)),
        (3, "gpu-a10-l", "x86_64", round(1.20 + (seed % 5) * 0.05, 2)),
        (4, "macos-m2", "arm64", round(0.65 + (seed % 4) * 0.03, 2)),
    ]

    # Leave repo 10 with ZERO pipelines; repo 9 with ZERO deploys
    pipe_rows = []
    job_rows = []
    art_rows = []
    dep_rows = []
    inc_rows = []
    pid = 1
    jid = 1
    aid = 1
    dpid = 1
    inid = 1
    tied_dur = 240 + (seed % 7) * 15
    for rid in range(1, 10):
        for j in range(rng.randint(4, 6)):
            tdate = rand_date(rng, "2024-01-10", "2025-12-08")
            pst = "cancelled" if (j == 0 and rid % 3 == 0) else rng.choice(["passed", "passed", "passed", "failed"])
            branch = rng.choice(["main", "main", "release", "feat-x"])
            pipe_rows.append((pid, rid, branch, tdate, pst))

            for stg in ["lint", "unit_test", "build"]:
                if pst == "cancelled" and stg == "build":
                    continue
                rn = rng.randint(1, 4)
                dur = None if (jid % 5 == 0) else (tied_dur if (rid in (2, 3) and stg == "build") else rng.randint(40, 720))
                jst = "failed" if (pst == "failed" and stg == "unit_test") else "passed"
                job_rows.append((jid, pid, rn, stg, dur, jst))
                if stg == "build" and jst == "passed":
                    for _ in range(rng.randint(1, 2)):
                        art_rows.append((aid, jid, rng.choice(["docker", "wheel", "sbom"]), round(rng.uniform(12.0, 480.0), 2)))
                        aid += 1
                jid += 1

            if pst == "passed" and rid <= 8:
                n_dep = 2 if pid % 3 == 0 else 1
                for k in range(n_dep):
                    env = "staging" if k == 0 and n_dep == 2 else "prod"
                    ddate = add_days(tdate, k)
                    dst = "rolled_back" if (dpid % 5 == 0) else "succeeded"
                    dep_rows.append((dpid, rid, pid, env, ddate, dst))
                    if env == "prod" and (dst == "rolled_back" or dpid % 4 == 0):
                        res = None if inid % 3 == 0 else add_days(ddate, rng.randint(1, 6))
                        inc_rows.append((inid, rid, dpid, ddate, res, rng.choice(["sev1", "sev2", "sev3"])))
                        inid += 1
                    dpid += 1
            pid += 1

    return join_inserts([
        make_inserts("repositories", ["repo_id", "repo_name", "owner_team", "primary_lang"], repo_rows),
        make_inserts("runners", ["runner_id", "runner_label", "arch", "hourly_cost_usd"], runner_rows),
        make_inserts("pipelines", ["pipeline_id", "repo_id", "branch_name", "triggered_date", "status"], pipe_rows),
        make_inserts("jobs", ["job_id", "pipeline_id", "runner_id", "stage_name", "duration_sec", "status"], job_rows),
        make_inserts("artifacts", ["artifact_id", "job_id", "artifact_type", "size_mb"], art_rows),
        make_inserts("deploys", ["deploy_id", "repo_id", "pipeline_id", "env_name", "deploy_date", "status"], dep_rows),
        make_inserts("incidents", ["incident_id", "repo_id", "deploy_id", "opened_date", "resolved_date", "severity"], inc_rows),
    ])


def _ci_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_j = [3, 4, 3, 5, 3, 2, 3, 4, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"List each runner_label with at least {min_j} jobs whose pipeline was triggered between {w0} and {w1} "
                f"and duration_sec is not null. Compute total compute cost SUM((duration_sec / 3600.0) * hourly_cost_usd). "
                f"Columns: runner_label, job_count, compute_cost_usd (rounded to 4 decimals). Sorted by compute_cost_usd descending, runner_label ascending."
            ),
            gold_sql=(
                f"SELECT rn.runner_label, COUNT(j.job_id) AS job_count, "
                f"ROUND(SUM((j.duration_sec / 3600.0) * rn.hourly_cost_usd), 4) AS compute_cost_usd\n"
                f"FROM runners rn\n"
                f"JOIN jobs j ON j.runner_id = rn.runner_id\n"
                f"JOIN pipelines p ON p.pipeline_id = j.pipeline_id\n"
                f"WHERE j.duration_sec IS NOT NULL AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY rn.runner_id, rn.runner_label\n"
                f"HAVING COUNT(j.job_id) >= {min_j}\n"
                f"ORDER BY compute_cost_usd DESC, rn.runner_label ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_j}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For resolved incidents (resolved_date is not null) opened between {w0} and {w1}, compute average days to resolve "
                f"and distinct affected repositories per severity. "
                f"Columns: severity, distinct_repos, avg_mttr_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT severity, COUNT(DISTINCT repo_id) AS distinct_repos, "
                f"ROUND(AVG(julianday(resolved_date) - julianday(opened_date)), 2) AS avg_mttr_days\n"
                f"FROM incidents\n"
                f"WHERE resolved_date IS NOT NULL AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY severity;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By owner_team, count distinct artifacts and sum artifact size_mb produced by non-cancelled pipelines "
                f"triggered between {w0} and {w1}. Columns: owner_team, artifact_count, total_mb (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT r.owner_team, COUNT(a.artifact_id) AS artifact_count, ROUND(SUM(a.size_mb), 2) AS total_mb\n"
                f"FROM repositories r\n"
                f"JOIN pipelines p ON p.repo_id = r.repo_id\n"
                f"JOIN jobs j ON j.pipeline_id = p.pipeline_id\n"
                f"JOIN artifacts a ON a.job_id = j.job_id\n"
                f"WHERE p.status != 'cancelled' AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.owner_team;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every repository, count succeeded prod deploys dated between {w0} and {w1}, keeping repositories "
                f"with zero matching deploys at 0. Columns: repo_id, repo_name, prod_deploys. "
                f"Sorted by prod_deploys descending, repo_id ascending."
            ),
            gold_sql=(
                f"SELECT r.repo_id, r.repo_name, COUNT(d.deploy_id) AS prod_deploys\n"
                f"FROM repositories r\n"
                f"LEFT JOIN deploys d ON d.repo_id = r.repo_id AND d.env_name = 'prod' "
                f"AND d.status = 'succeeded' AND d.deploy_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.repo_id, r.repo_name\n"
                f"ORDER BY prod_deploys DESC, r.repo_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"List repositories that had ZERO prod deploys dated between {w0} and {w1}. "
                f"Columns: repo_id, repo_name, owner_team."
            ),
            gold_sql=(
                f"SELECT r.repo_id, r.repo_name, r.owner_team\n"
                f"FROM repositories r\n"
                f"LEFT JOIN deploys d ON d.repo_id = r.repo_id AND d.env_name = 'prod' "
                f"AND d.deploy_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE d.deploy_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By owner_team, calculate total non-cancelled pipelines, failed pipelines, and failure rate percentage "
                f"(rounded to 2 decimals) for triggered_date between {w0} and {w1}. "
                f"Columns: owner_team, total_pipelines, failed_pipelines, fail_rate_pct."
            ),
            gold_sql=(
                f"SELECT r.owner_team, COUNT(p.pipeline_id) AS total_pipelines, "
                f"SUM(CASE WHEN p.status = 'failed' THEN 1 ELSE 0 END) AS failed_pipelines, "
                f"ROUND(100.0 * SUM(CASE WHEN p.status = 'failed' THEN 1 ELSE 0 END) / NULLIF(COUNT(p.pipeline_id), 0), 2) AS fail_rate_pct\n"
                f"FROM repositories r\n"
                f"JOIN pipelines p ON p.repo_id = r.repo_id\n"
                f"WHERE p.status != 'cancelled' AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.owner_team;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every repository, compute total non-null job duration_sec (from pipelines triggered in {w0}..{w1}) "
                f"and total deploys (deploy_date in {w0}..{w1}) without join fan-out between jobs and deploys. "
                f"Columns: repo_id, repo_name, total_job_sec, deploy_count. Sorted by repo_id ascending."
            ),
            gold_sql=(
                f"WITH job_r AS (\n"
                f"    SELECT p.repo_id, SUM(COALESCE(j.duration_sec, 0)) AS jsec\n"
                f"    FROM pipelines p JOIN jobs j ON j.pipeline_id = p.pipeline_id\n"
                f"    WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY p.repo_id\n"
                f"),\n"
                f"dep_r AS (\n"
                f"    SELECT repo_id, COUNT(deploy_id) AS dcnt\n"
                f"    FROM deploys WHERE deploy_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY repo_id\n"
                f")\n"
                f"SELECT r.repo_id, r.repo_name, COALESCE(j.jsec, 0) AS total_job_sec, COALESCE(d.dcnt, 0) AS deploy_count\n"
                f"FROM repositories r\n"
                f"LEFT JOIN job_r j ON j.repo_id = r.repo_id\n"
                f"LEFT JOIN dep_r d ON d.repo_id = r.repo_id\n"
                f"ORDER BY r.repo_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1][v % 10]
        return RenderedTask(
            question=(
                f"Rank repositories inside each owner_team by total artifact size_mb produced by pipelines triggered between {w0} and {w1} "
                f"using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: owner_team, repo_id, total_mb (rounded to 2 decimals), team_rank. "
                f"Sorted by owner_team ascending, team_rank ascending, repo_id ascending."
            ),
            gold_sql=(
                f"WITH ra AS (\n"
                f"    SELECT r.owner_team, r.repo_id, ROUND(SUM(a.size_mb), 2) AS total_mb\n"
                f"    FROM repositories r\n"
                f"    JOIN pipelines p ON p.repo_id = r.repo_id\n"
                f"    JOIN jobs j ON j.pipeline_id = p.pipeline_id\n"
                f"    JOIN artifacts a ON a.job_id = j.job_id\n"
                f"    WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY r.owner_team, r.repo_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT owner_team, repo_id, total_mb,\n"
                f"           DENSE_RANK() OVER (PARTITION BY owner_team ORDER BY total_mb DESC) AS team_rank\n"
                f"    FROM ra\n"
                f")\n"
                f"SELECT owner_team, repo_id, total_mb, team_rank\n"
                f"FROM rk\n"
                f"WHERE team_rank <= {top_k}\n"
                f"ORDER BY owner_team ASC, team_rank ASC, repo_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly total job duration_sec for pipelines triggered between {w0} and {w1}, along with previous month "
                f"duration (LAG) and cumulative duration across months. "
                f"Columns: trig_month, monthly_sec, prev_sec, cumulative_sec. Sorted by trig_month ascending."
            ),
            gold_sql=(
                f"WITH mj AS (\n"
                f"    SELECT substr(p.triggered_date, 1, 7) AS trig_month, SUM(COALESCE(j.duration_sec, 0)) AS monthly_sec\n"
                f"    FROM pipelines p\n"
                f"    JOIN jobs j ON j.pipeline_id = p.pipeline_id\n"
                f"    WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(p.triggered_date, 1, 7)\n"
                f")\n"
                f"SELECT trig_month, monthly_sec,\n"
                f"       LAG(monthly_sec) OVER (ORDER BY trig_month) AS prev_sec,\n"
                f"       SUM(monthly_sec) OVER (ORDER BY trig_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_sec\n"
                f"FROM mj\n"
                f"ORDER BY trig_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each primary_lang's percentage share of total non-cancelled pipelines triggered between {w0} and {w1}. "
                f"Columns: primary_lang, pipe_count, share_pct (rounded to 2 decimals). Sorted by pipe_count descending, primary_lang ascending."
            ),
            gold_sql=(
                f"WITH lp AS (\n"
                f"    SELECT r.primary_lang, COUNT(p.pipeline_id) AS pipe_count\n"
                f"    FROM repositories r\n"
                f"    JOIN pipelines p ON p.repo_id = r.repo_id\n"
                f"    WHERE p.status != 'cancelled' AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY r.primary_lang\n"
                f")\n"
                f"SELECT primary_lang, pipe_count,\n"
                f"       ROUND(100.0 * pipe_count / NULLIF(SUM(pipe_count) OVER (), 0), 2) AS share_pct\n"
                f"FROM lp\n"
                f"ORDER BY pipe_count DESC, primary_lang ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT r.repo_id, r.repo_name, COUNT(p.pipeline_id) AS passed_pipes\n"
            f"FROM repositories r\n"
            f"LEFT JOIN pipelines p ON p.repo_id = r.repo_id\n"
            f"WHERE p.status = 'passed' AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.repo_id, r.repo_name\n"
            f"ORDER BY r.repo_id ASC;"
        )
        gold = (
            f"SELECT r.repo_id, r.repo_name, COUNT(p.pipeline_id) AS passed_pipes\n"
            f"FROM repositories r\n"
            f"LEFT JOIN pipelines p ON p.repo_id = r.repo_id AND p.status = 'passed' "
            f"AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.repo_id, r.repo_name\n"
            f"ORDER BY r.repo_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so repositories with zero passed pipelines between {w0} and {w1} stay in the result "
                f"with passed_pipes = 0. Columns: repo_id, repo_name, passed_pipes. Sorted by repo_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT p.repo_id, SUM(COALESCE(j.duration_sec, 0)) AS job_sec, COUNT(d.deploy_id) AS dep_cnt\n"
            f"FROM pipelines p\n"
            f"JOIN jobs j ON j.pipeline_id = p.pipeline_id\n"
            f"JOIN deploys d ON d.pipeline_id = p.pipeline_id\n"
            f"WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY p.repo_id\n"
            f"ORDER BY p.repo_id ASC;"
        )
        gold = (
            f"WITH j_p AS (\n"
            f"    SELECT pipeline_id, SUM(COALESCE(duration_sec, 0)) AS jsec FROM jobs GROUP BY pipeline_id\n"
            f"),\n"
            f"d_p AS (\n"
            f"    SELECT pipeline_id, COUNT(deploy_id) AS dcnt FROM deploys GROUP BY pipeline_id\n"
            f")\n"
            f"SELECT p.repo_id, SUM(j_p.jsec) AS job_sec, SUM(d_p.dcnt) AS dep_cnt\n"
            f"FROM pipelines p\n"
            f"JOIN j_p ON j_p.pipeline_id = p.pipeline_id\n"
            f"JOIN d_p ON d_p.pipeline_id = p.pipeline_id\n"
            f"WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY p.repo_id\n"
            f"ORDER BY p.repo_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining jobs and deploys on the same pipeline triggered between {w0} and {w1} "
                f"does not multiply job_sec and dep_cnt. Columns: repo_id, job_sec, dep_cnt. Sorted by repo_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT j.stage_name, COUNT(*) AS timed_jobs\n"
            f"FROM jobs j\n"
            f"JOIN pipelines p ON p.pipeline_id = j.pipeline_id\n"
            f"WHERE p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY j.stage_name\n"
            f"ORDER BY j.stage_name ASC;"
        )
        gold = (
            f"SELECT j.stage_name, COUNT(j.duration_sec) AS timed_jobs\n"
            f"FROM jobs j\n"
            f"JOIN pipelines p ON p.pipeline_id = j.pipeline_id\n"
            f"WHERE p.status != 'cancelled' AND p.triggered_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY j.stage_name\n"
            f"ORDER BY j.stage_name ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so timed_jobs counts only non-null duration_sec jobs on non-cancelled pipelines "
                f"triggered between {w0} and {w1}. Columns: stage_name, timed_jobs. Sorted by stage_name ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_runner_cost", "moderate", "join_having", True, "Use floating-point (duration_sec / 3600.0) * hourly_cost_usd.", m1),
        TaskSpec("m2_incident_mttr", "moderate", "date_arithmetic", False, "Filter resolved_date IS NOT NULL and use julianday difference.", m2),
        TaskSpec("m3_team_artifacts", "moderate", "filter_agg", False, "Exclude cancelled pipelines before summing artifact size_mb.", m3),
        TaskSpec("h1_repo_prod_deploys", "hard", "left_join_coalesce", True, "Put env_name, status, and date filters in LEFT JOIN ON.", h1),
        TaskSpec("h2_no_prod_deploy_repos", "hard", "left_join_antijoin", False, "LEFT JOIN prod deploys in window and check deploy_id IS NULL.", h2),
        TaskSpec("h3_team_fail_rate", "hard", "conditional_agg", False, "Exclude cancelled pipelines and use 100.0 * failed / NULLIF(total, 0).", h3),
        TaskSpec("h4_repo_jobs_vs_deploys", "hard", "preagg_fanout", True, "Aggregate jobs and deploys per repo_id in separate CTEs.", h4),
        TaskSpec("x1_team_artifact_rank", "extra_hard", "window_cte", True, "Sum size_mb per repo first, then DENSE_RANK by owner_team.", x1),
        TaskSpec("x2_monthly_job_sec_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM month, then compute LAG and cumulative SUM.", x2),
        TaskSpec("x3_lang_pipeline_share", "extra_hard", "share_of_total", True, "Divide pipe_count by SUM(pipe_count) OVER () for share_pct.", x3),
        TaskSpec("b1_repo_left_where", "bug_repair", "bug_left_join_where", True, "Move pipeline filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_job_deploy_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate jobs and deploys per pipeline_id before joining.", b2),
        TaskSpec("b3_duration_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(j.duration_sec) and exclude cancelled pipelines.", b3),
    ]


# =============================================================================
# 8. FLEET MAINTENANCE
# =============================================================================

_FLEET_DDL = """CREATE TABLE depots (
    depot_id INTEGER PRIMARY KEY,
    depot_name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE vehicles (
    vehicle_id INTEGER PRIMARY KEY,
    depot_id INTEGER NOT NULL REFERENCES depots(depot_id),
    plate_num TEXT NOT NULL,
    vehicle_class TEXT NOT NULL,
    model_year INTEGER NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE drivers (
    driver_id INTEGER PRIMARY KEY,
    driver_name TEXT NOT NULL,
    depot_id INTEGER NOT NULL REFERENCES depots(depot_id),
    license_class TEXT,
    hire_date TEXT NOT NULL
);

CREATE TABLE trips (
    trip_id INTEGER PRIMARY KEY,
    vehicle_id INTEGER NOT NULL REFERENCES vehicles(vehicle_id),
    driver_id INTEGER NOT NULL REFERENCES drivers(driver_id),
    trip_date TEXT NOT NULL,
    distance_km REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE fuel_logs (
    fuel_id INTEGER PRIMARY KEY,
    vehicle_id INTEGER NOT NULL REFERENCES vehicles(vehicle_id),
    fill_date TEXT NOT NULL,
    liters REAL NOT NULL,
    cost_usd REAL,
    odometer_km INTEGER NOT NULL
);

CREATE TABLE work_orders (
    wo_id INTEGER PRIMARY KEY,
    vehicle_id INTEGER NOT NULL REFERENCES vehicles(vehicle_id),
    opened_date TEXT NOT NULL,
    closed_date TEXT,
    labor_cost REAL NOT NULL,
    wo_type TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE parts_used (
    part_usage_id INTEGER PRIMARY KEY,
    wo_id INTEGER NOT NULL REFERENCES work_orders(wo_id),
    part_code TEXT NOT NULL,
    qty INTEGER NOT NULL,
    unit_cost REAL NOT NULL
);"""


def _fleet_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 808)
    depot_rows = [
        (1, "North Hub", "Chicago"),
        (2, "South Yard", "Dallas"),
        (3, "West Terminal", "Phoenix"),
        (4, "East Bay", "Newark"),
    ]
    vclasses = ["van", "box_truck", "tractor"]
    veh_rows = []
    for vid in range(1, 13):
        veh_rows.append((vid, ((vid - 1) % 4) + 1, f"FLT-{seed % 9}{vid:03d}", vclasses[(vid - 1) % 3], rng.randint(2019, 2024), "retired" if vid == 12 else "active"))

    drv_rows = []
    for did in range(1, 11):
        lic = None if did in (2, 8) else rng.choice(["CDL-A", "CDL-B", "Standard"])
        drv_rows.append((did, f"Driver-{seed % 13}-{did:02d}", ((did - 1) % 4) + 1, lic, rand_date(rng, "2020-01-01", "2024-03-01")))

    # Leave vehicles 11, 12 with ZERO trips & ZERO work orders
    trip_rows = []
    fuel_rows = []
    wo_rows = []
    part_rows = []
    tid = 1
    fid = 1
    woid = 1
    pid = 1
    tied_dist = round(310.0 + (seed % 7) * 10.0, 1)
    for vid in range(1, 11):
        odo = 15000 + vid * 2500
        for j in range(rng.randint(4, 6)):
            tdate = rand_date(rng, "2024-01-10", "2025-12-08")
            dist = tied_dist if (vid in (2, 3) and j == 0) else round(rng.uniform(45.0, 580.0), 1)
            st = "cancelled" if (j == 0 and vid % 3 == 0) else "completed"
            trip_rows.append((tid, vid, rng.randint(1, 9), tdate, dist, st))  # driver 10 gets zero trips!
            tid += 1

        for j in range(rng.randint(3, 5)):
            fdate = rand_date(rng, "2024-01-15", "2025-12-10")
            lit = round(rng.uniform(35.0, 190.0), 2)
            cost = None if fid % 4 == 0 else round(lit * rng.uniform(0.95, 1.35), 2)
            odo += rng.randint(300, 1200)
            fuel_rows.append((fid, vid, fdate, lit, cost, odo))
            fid += 1

        for j in range(rng.randint(2, 4)):
            odate = rand_date(rng, "2024-01-12", "2025-11-25")
            st = "cancelled" if (j == 0 and vid % 4 == 0) else rng.choice(["closed", "closed", "open"])
            cdate = add_days(odate, rng.randint(1, 12)) if st == "closed" else None
            labor = round(rng.uniform(120.0, 950.0), 2)
            wo_rows.append((woid, vid, odate, cdate, labor, rng.choice(["preventive", "repair", "inspection"]), st))
            if st != "cancelled":
                for _ in range(rng.randint(1, 3)):
                    part_rows.append((pid, woid, rng.choice(["BRK-01", "FLT-09", "TIR-22", "BAT-05", "ALT-14"]), rng.randint(1, 4), round(rng.uniform(18.0, 240.0), 2)))
                    pid += 1
            woid += 1

    return join_inserts([
        make_inserts("depots", ["depot_id", "depot_name", "city"], depot_rows),
        make_inserts("vehicles", ["vehicle_id", "depot_id", "plate_num", "vehicle_class", "model_year", "status"], veh_rows),
        make_inserts("drivers", ["driver_id", "driver_name", "depot_id", "license_class", "hire_date"], drv_rows),
        make_inserts("trips", ["trip_id", "vehicle_id", "driver_id", "trip_date", "distance_km", "status"], trip_rows),
        make_inserts("fuel_logs", ["fuel_id", "vehicle_id", "fill_date", "liters", "cost_usd", "odometer_km"], fuel_rows),
        make_inserts("work_orders", ["wo_id", "vehicle_id", "opened_date", "closed_date", "labor_cost", "wo_type", "status"], wo_rows),
        make_inserts("parts_used", ["part_usage_id", "wo_id", "part_code", "qty", "unit_cost"], part_rows),
    ])


def _fleet_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_t = [3, 4, 3, 5, 3, 2, 3, 4, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"List each depot_name with at least {min_t} completed trips dated between {w0} and {w1}. "
                f"Columns: depot_name, trip_count, total_km (rounded to 2 decimals). "
                f"Sorted by total_km descending, depot_name ascending."
            ),
            gold_sql=(
                f"SELECT d.depot_name, COUNT(t.trip_id) AS trip_count, ROUND(SUM(t.distance_km), 2) AS total_km\n"
                f"FROM depots d\n"
                f"JOIN vehicles v ON v.depot_id = d.depot_id\n"
                f"JOIN trips t ON t.vehicle_id = v.vehicle_id\n"
                f"WHERE t.status = 'completed' AND t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.depot_id, d.depot_name\n"
                f"HAVING COUNT(t.trip_id) >= {min_t}\n"
                f"ORDER BY total_km DESC, d.depot_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_t}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For closed work orders opened between {w0} and {w1} (closed_date is not null), compute average turnaround days "
                f"(julianday(closed_date) - julianday(opened_date)) by wo_type. "
                f"Columns: wo_type, closed_wos, avg_turnaround_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT wo_type, COUNT(wo_id) AS closed_wos, "
                f"ROUND(AVG(julianday(closed_date) - julianday(opened_date)), 2) AS avg_turnaround_days\n"
                f"FROM work_orders\n"
                f"WHERE status = 'closed' AND closed_date IS NOT NULL AND opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY wo_type;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For fuel_logs filled between {w0} and {w1}, count logs with non-null cost_usd and sum total liters "
                f"by vehicle_class. Columns: vehicle_class, priced_fills, total_liters (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT v.vehicle_class, COUNT(f.cost_usd) AS priced_fills, ROUND(SUM(f.liters), 2) AS total_liters\n"
                f"FROM vehicles v\n"
                f"JOIN fuel_logs f ON f.vehicle_id = v.vehicle_id\n"
                f"WHERE f.fill_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY v.vehicle_class;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every vehicle, compute total maintenance cost (labor_cost + parts cost SUM(qty * unit_cost)) for non-cancelled "
                f"work orders opened between {w0} and {w1}, keeping vehicles with no work orders at 0.0. Avoid double-counting labor_cost. "
                f"Columns: vehicle_id, plate_num, total_maint_cost (rounded to 2 decimals). Sorted by total_maint_cost descending, vehicle_id ascending."
            ),
            gold_sql=(
                f"WITH parts_wo AS (\n"
                f"    SELECT wo_id, SUM(qty * unit_cost) AS parts_cost FROM parts_used GROUP BY wo_id\n"
                f")\n"
                f"SELECT v.vehicle_id, v.plate_num, "
                f"ROUND(COALESCE(SUM(wo.labor_cost + COALESCE(pw.parts_cost, 0.0)), 0.0), 2) AS total_maint_cost\n"
                f"FROM vehicles v\n"
                f"LEFT JOIN work_orders wo ON wo.vehicle_id = v.vehicle_id AND wo.status != 'cancelled' "
                f"AND wo.opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN parts_wo pw ON pw.wo_id = wo.wo_id\n"
                f"GROUP BY v.vehicle_id, v.plate_num\n"
                f"ORDER BY total_maint_cost DESC, v.vehicle_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find drivers who logged ZERO completed trips between {w0} and {w1}. "
                f"Columns: driver_id, driver_name, depot_id."
            ),
            gold_sql=(
                f"SELECT d.driver_id, d.driver_name, d.depot_id\n"
                f"FROM drivers d\n"
                f"LEFT JOIN trips t ON t.driver_id = d.driver_id AND t.status = 'completed' "
                f"AND t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE t.trip_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By vehicle_class, compute total trips, cancelled trips, and cancellation rate percentage (rounded to 2 decimals) "
                f"for trip_date between {w0} and {w1}. Columns: vehicle_class, total_trips, cancelled_trips, cancel_pct."
            ),
            gold_sql=(
                f"SELECT v.vehicle_class, COUNT(t.trip_id) AS total_trips, "
                f"SUM(CASE WHEN t.status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_trips, "
                f"ROUND(100.0 * SUM(CASE WHEN t.status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(t.trip_id), 0), 2) AS cancel_pct\n"
                f"FROM vehicles v\n"
                f"JOIN trips t ON t.vehicle_id = v.vehicle_id\n"
                f"WHERE t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY v.vehicle_class;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each active vehicle with completed trips in {w0}..{w1}, compute total completed distance_km and total fuel liters "
                f"(fill_date in {w0}..{w1}) without fan-out between trips and fuel_logs. "
                f"Columns: vehicle_id, plate_num, total_km, total_liters (both rounded to 2 decimals). Sorted by vehicle_id ascending."
            ),
            gold_sql=(
                f"WITH tr_v AS (\n"
                f"    SELECT vehicle_id, SUM(distance_km) AS km FROM trips "
                f"WHERE status = 'completed' AND trip_date BETWEEN '{w0}' AND '{w1}' GROUP BY vehicle_id\n"
                f"),\n"
                f"fl_v AS (\n"
                f"    SELECT vehicle_id, SUM(liters) AS lit FROM fuel_logs "
                f"WHERE fill_date BETWEEN '{w0}' AND '{w1}' GROUP BY vehicle_id\n"
                f")\n"
                f"SELECT v.vehicle_id, v.plate_num, ROUND(t.km, 2) AS total_km, ROUND(COALESCE(f.lit, 0.0), 2) AS total_liters\n"
                f"FROM vehicles v\n"
                f"JOIN tr_v t ON t.vehicle_id = v.vehicle_id\n"
                f"LEFT JOIN fl_v f ON f.vehicle_id = v.vehicle_id\n"
                f"WHERE v.status = 'active'\n"
                f"ORDER BY v.vehicle_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank vehicles within each depot by completed distance_km between {w0} and {w1} using DENSE_RANK "
                f"(keep ranks <= {top_k}). Columns: depot_name, vehicle_id, total_km (rounded to 2 decimals), depot_rank. "
                f"Sorted by depot_name ascending, depot_rank ascending, vehicle_id ascending."
            ),
            gold_sql=(
                f"WITH vk AS (\n"
                f"    SELECT d.depot_name, v.vehicle_id, ROUND(SUM(t.distance_km), 2) AS total_km\n"
                f"    FROM depots d\n"
                f"    JOIN vehicles v ON v.depot_id = d.depot_id\n"
                f"    JOIN trips t ON t.vehicle_id = v.vehicle_id\n"
                f"    WHERE t.status = 'completed' AND t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY d.depot_name, v.vehicle_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT depot_name, vehicle_id, total_km,\n"
                f"           DENSE_RANK() OVER (PARTITION BY depot_name ORDER BY total_km DESC) AS depot_rank\n"
                f"    FROM vk\n"
                f")\n"
                f"SELECT depot_name, vehicle_id, total_km, depot_rank\n"
                f"FROM rk\n"
                f"WHERE depot_rank <= {top_k}\n"
                f"ORDER BY depot_name ASC, depot_rank ASC, vehicle_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly total fuel liters filled between {w0} and {w1}, along with previous month liters (LAG) "
                f"and cumulative liters across months. "
                f"Columns: fill_month, monthly_liters, prev_liters, cumulative_liters (all rounded to 2 decimals). Sorted by fill_month ascending."
            ),
            gold_sql=(
                f"WITH mf AS (\n"
                f"    SELECT substr(fill_date, 1, 7) AS fill_month, ROUND(SUM(liters), 2) AS monthly_liters\n"
                f"    FROM fuel_logs\n"
                f"    WHERE fill_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(fill_date, 1, 7)\n"
                f")\n"
                f"SELECT fill_month, monthly_liters,\n"
                f"       LAG(monthly_liters) OVER (ORDER BY fill_month) AS prev_liters,\n"
                f"       ROUND(SUM(monthly_liters) OVER (ORDER BY fill_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_liters\n"
                f"FROM mf\n"
                f"ORDER BY fill_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each depot's percentage share of total non-cancelled work order labor_cost for work orders opened between {w0} and {w1}. "
                f"Columns: depot_name, labor_total (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by labor_total descending, depot_name ascending."
            ),
            gold_sql=(
                f"WITH dl AS (\n"
                f"    SELECT d.depot_name, SUM(wo.labor_cost) AS raw_labor\n"
                f"    FROM depots d\n"
                f"    JOIN vehicles v ON v.depot_id = d.depot_id\n"
                f"    JOIN work_orders wo ON wo.vehicle_id = v.vehicle_id\n"
                f"    WHERE wo.status != 'cancelled' AND wo.opened_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY d.depot_id, d.depot_name\n"
                f")\n"
                f"SELECT depot_name, ROUND(raw_labor, 2) AS labor_total,\n"
                f"       ROUND(100.0 * raw_labor / NULLIF(SUM(raw_labor) OVER (), 0), 2) AS share_pct\n"
                f"FROM dl\n"
                f"ORDER BY labor_total DESC, depot_name ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT v.vehicle_id, v.plate_num, COUNT(t.trip_id) AS completed_trips\n"
            f"FROM vehicles v\n"
            f"LEFT JOIN trips t ON t.vehicle_id = v.vehicle_id\n"
            f"WHERE t.status = 'completed' AND t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.vehicle_id, v.plate_num\n"
            f"ORDER BY v.vehicle_id ASC;"
        )
        gold = (
            f"SELECT v.vehicle_id, v.plate_num, COUNT(t.trip_id) AS completed_trips\n"
            f"FROM vehicles v\n"
            f"LEFT JOIN trips t ON t.vehicle_id = v.vehicle_id AND t.status = 'completed' "
            f"AND t.trip_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.vehicle_id, v.plate_num\n"
            f"ORDER BY v.vehicle_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so vehicles with zero completed trips between {w0} and {w1} stay in the result "
                f"with completed_trips = 0. Columns: vehicle_id, plate_num, completed_trips. Sorted by vehicle_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT wo.vehicle_id, ROUND(SUM(wo.labor_cost), 2) AS labor_total, "
            f"ROUND(SUM(pu.qty * pu.unit_cost), 2) AS parts_total\n"
            f"FROM work_orders wo\n"
            f"LEFT JOIN parts_used pu ON pu.wo_id = wo.wo_id\n"
            f"WHERE wo.status != 'cancelled' AND wo.opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY wo.vehicle_id\n"
            f"ORDER BY wo.vehicle_id ASC;"
        )
        gold = (
            f"WITH pu_agg AS (\n"
            f"    SELECT wo_id, SUM(qty * unit_cost) AS pcost FROM parts_used GROUP BY wo_id\n"
            f")\n"
            f"SELECT wo.vehicle_id, ROUND(SUM(wo.labor_cost), 2) AS labor_total, "
            f"ROUND(COALESCE(SUM(p.pcost), 0.0), 2) AS parts_total\n"
            f"FROM work_orders wo\n"
            f"LEFT JOIN pu_agg p ON p.wo_id = wo.wo_id\n"
            f"WHERE wo.status != 'cancelled' AND wo.opened_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY wo.vehicle_id\n"
            f"ORDER BY wo.vehicle_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining parts_used to non-cancelled work orders opened between {w0} and {w1} "
                f"does not double-count wo.labor_cost. Columns: vehicle_id, labor_total, parts_total. Sorted by vehicle_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT v.vehicle_class, COUNT(*) AS priced_logs\n"
            f"FROM vehicles v\n"
            f"JOIN fuel_logs f ON f.vehicle_id = v.vehicle_id\n"
            f"WHERE f.fill_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.vehicle_class\n"
            f"ORDER BY v.vehicle_class ASC;"
        )
        gold = (
            f"SELECT v.vehicle_class, COUNT(f.cost_usd) AS priced_logs\n"
            f"FROM vehicles v\n"
            f"JOIN fuel_logs f ON f.vehicle_id = v.vehicle_id\n"
            f"WHERE f.fill_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY v.vehicle_class\n"
            f"ORDER BY v.vehicle_class ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so priced_logs counts only fuel_logs between {w0} and {w1} with a non-null cost_usd. "
                f"Columns: vehicle_class, priced_logs. Sorted by vehicle_class ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_depot_km", "moderate", "join_having", True, "Filter completed trips and sum distance_km by depot.", m1),
        TaskSpec("m2_wo_turnaround", "moderate", "date_arithmetic", False, "Filter closed_date IS NOT NULL and use julianday difference.", m2),
        TaskSpec("m3_class_fuel_priced", "moderate", "filter_agg", False, "Use COUNT(f.cost_usd) to exclude NULL fuel costs.", m3),
        TaskSpec("h1_vehicle_maint_total", "hard", "left_join_coalesce", True, "Aggregate parts_used per wo_id before LEFT JOIN to avoid labor fan-out.", h1),
        TaskSpec("h2_idle_drivers", "hard", "left_join_antijoin", False, "LEFT JOIN completed trips in window and check trip_id IS NULL.", h2),
        TaskSpec("h3_class_cancel_rate", "hard", "conditional_agg", False, "Compute 100.0 * cancelled_trips / NULLIF(total_trips, 0).", h3),
        TaskSpec("h4_vehicle_km_vs_fuel", "hard", "preagg_fanout", True, "Aggregate trips and fuel_logs per vehicle_id in separate CTEs.", h4),
        TaskSpec("x1_depot_vehicle_rank", "extra_hard", "window_cte", True, "Sum distance_km per vehicle first, then DENSE_RANK by depot.", x1),
        TaskSpec("x2_monthly_fuel_lag", "extra_hard", "window_lag_running", True, "Group fuel liters by YYYY-MM month, then compute LAG and cumulative SUM.", x2),
        TaskSpec("x3_depot_labor_share", "extra_hard", "share_of_total", True, "Divide labor_total by SUM(raw_labor) OVER () for share_pct.", x3),
        TaskSpec("b1_vehicle_left_where", "bug_repair", "bug_left_join_where", True, "Move trip filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_wo_parts_fanout", "bug_repair", "bug_fanout", True, "Aggregate parts_used per wo_id before joining to work_orders.", b2),
        TaskSpec("b3_fuel_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(f.cost_usd) instead of COUNT(*).", b3),
    ]


TRAIN_DOMAINS_B = [
    DomainSchema(
        domain="fintech_ledger",
        split="train",
        description="Multi-currency wallets, FX conversion, card/transfer ledger, fee tiers, and disputes.",
        tables=("fee_tiers", "users", "wallets", "fx_rates", "merchants", "transactions", "disputes"),
        ddl=_FINTECH_DDL,
        generate_inserts=_fintech_inserts,
        tasks=tuple(_fintech_tasks()),
    ),
    DomainSchema(
        domain="hr_payroll",
        split="train",
        description="Corporate HR departments, salary bands, timecards, leave requests, bonuses, and reviews.",
        tables=("departments_hr", "salary_bands", "employees", "timecards", "leave_requests", "bonuses", "performance_reviews"),
        ddl=_HR_DDL,
        generate_inserts=_hr_inserts,
        tasks=tuple(_hr_tasks()),
    ),
    DomainSchema(
        domain="ci_telemetry",
        split="train",
        description="CI/CD repositories, pipelines, runner jobs, build artifacts, deploys, and incidents.",
        tables=("repositories", "runners", "pipelines", "jobs", "artifacts", "deploys", "incidents"),
        ddl=_CI_DDL,
        generate_inserts=_ci_inserts,
        tasks=tuple(_ci_tasks()),
    ),
    DomainSchema(
        domain="fleet_maintenance",
        split="train",
        description="Commercial fleet depots, vehicles, drivers, trips, fuel logs, work orders, and parts.",
        tables=("depots", "vehicles", "drivers", "trips", "fuel_logs", "work_orders", "parts_used"),
        ddl=_FLEET_DDL,
        generate_inserts=_fleet_inserts,
        tasks=tuple(_fleet_tasks()),
    ),
]
