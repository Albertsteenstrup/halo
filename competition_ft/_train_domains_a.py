"""Train domains 1-4: saas_billing, ecommerce_ops, clinical_visits, warehouse_logistics."""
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
# 1. SAAS BILLING
# =============================================================================

_SAAS_DDL = """CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    account_name TEXT NOT NULL,
    region TEXT NOT NULL,
    industry TEXT,
    created_at TEXT NOT NULL,
    is_enterprise INTEGER NOT NULL
);

CREATE TABLE plans (
    plan_id INTEGER PRIMARY KEY,
    plan_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    monthly_price REAL NOT NULL,
    included_seats INTEGER NOT NULL
);

CREATE TABLE coupons (
    coupon_id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    discount_pct REAL NOT NULL,
    valid_until TEXT
);

CREATE TABLE subscriptions (
    subscription_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    plan_id INTEGER NOT NULL REFERENCES plans(plan_id),
    coupon_id INTEGER REFERENCES coupons(coupon_id),
    status TEXT NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT,
    seats INTEGER NOT NULL
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    subscription_id INTEGER NOT NULL REFERENCES subscriptions(subscription_id),
    issued_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    subtotal REAL NOT NULL,
    tax_amount REAL,
    status TEXT NOT NULL
);

CREATE TABLE payments (
    payment_id INTEGER PRIMARY KEY,
    invoice_id INTEGER NOT NULL REFERENCES invoices(invoice_id),
    paid_date TEXT NOT NULL,
    amount REAL NOT NULL,
    method TEXT NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE usage_events (
    event_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    feature_name TEXT NOT NULL,
    event_date TEXT NOT NULL,
    units INTEGER NOT NULL
);"""


def _saas_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 101)
    prefixes = [
        "Northstar", "Apex", "Helios", "Cobalt", "Vanguard", "Lumen",
        "Kestrel", "Cinder", "Stratos", "Beacon", "Quarry", "Meridian",
        "Harbor", "Vertex", "Sable", "Opal", "Summit", "Alder",
    ]
    suffixes = ["Labs", "Cloud", "Systems", "Digital", "Works", "Tech", "Group", "Corp"]
    regions = ["NA", "EU", "APAC", "LATAM"]
    industries = ["Fintech", "Retail", "Logistics", "Media", "Security", None]

    n_acc = rng.randint(12, 16)
    acc_rows = []
    used_names = set()
    for aid in range(1, n_acc + 1):
        while True:
            nm = f"{rng.choice(prefixes)} {rng.choice(suffixes)} {seed % 7 + aid}"
            if nm not in used_names:
                used_names.add(nm)
                break
        reg = regions[(aid - 1) % len(regions)]
        ind = None if aid in (2, 7) else rng.choice(industries[:-1])
        created = rand_date(rng, "2023-06-01", "2024-06-01")
        ent = 1 if aid % 3 == 0 else 0
        acc_rows.append((aid, nm, reg, ind, created, ent))

    plan_rows = [
        (1, "Starter", "self_serve", round(49.0 + rng.randint(0, 10), 2), 5),
        (2, "Growth", "mid_market", round(199.0 + rng.randint(0, 30), 2), 20),
        (3, "Scale", "mid_market", round(499.0 + rng.randint(0, 50), 2), 50),
        (4, "Enterprise", "enterprise", round(1299.0 + rng.randint(0, 150), 2), 150),
    ]

    coupon_rows = [
        (1, f"WELCOME{seed % 10}", 10.0, "2025-12-31"),
        (2, f"ANNUAL{seed % 10}", 20.0, "2025-06-30"),
        (3, f"VIP{seed % 10}", 15.0, None),
    ]

    # Accounts 1..(n_acc-2) get subscriptions; last 2 accounts have ZERO subscriptions (edge case!)
    sub_rows = []
    sid = 1
    for aid in range(1, n_acc - 1):
        n_subs = 2 if aid <= 5 else 1
        for k in range(n_subs):
            pid = rng.choice([1, 2, 3, 4])
            cid = rng.choice([1, 2, 3, None, None])
            if k == 0 and aid == 1:
                st = "cancelled"
                end_d = rand_date(rng, "2024-05-01", "2024-11-01")
            elif k == 1 and aid in (2, 3):
                st = "cancelled"
                end_d = rand_date(rng, "2024-09-01", "2025-03-01")
            else:
                st = rng.choice(["active", "active", "active", "past_due", "trial"])
                end_d = None if st in ("active", "trial") else rand_date(rng, "2025-07-01", "2025-12-01")
            start_d = rand_date(rng, "2024-01-01", "2024-10-01")
            # Force some tied seat counts for DENSE_RANK
            seats = 25 if aid in (3, 4) and k == 0 else rng.choice([5, 10, 15, 25, 40, 60, 100])
            sub_rows.append((sid, aid, pid, cid, st, start_d, end_d, seats))
            sid += 1

    # Invoices: leave last 2 subscriptions with ZERO invoices; create multiple invoices per sub + void rows
    inv_rows = []
    pay_rows = []
    iid = 1
    pay_id = 1
    tied_sub_amt = round(500.0 + (seed % 19) * 10.0, 2)
    for sub in sub_rows[:-2]:
        s_id = sub[0]
        n_inv = rng.randint(3, 6)
        for j in range(n_inv):
            issued = rand_date(rng, "2024-01-10", "2025-12-10")
            due = add_days(issued, rng.choice([15, 30]))
            if s_id in (2, 3) and j == 0:
                sub_amt = tied_sub_amt
            else:
                sub_amt = round(rng.uniform(120.0, 2400.0), 2)
            tax = None if j % 4 == 0 else round(sub_amt * 0.08, 2)
            st = "void" if j == n_inv - 1 and s_id % 2 == 0 else rng.choice(["paid", "paid", "open", "overdue"])
            inv_rows.append((iid, s_id, issued, due, sub_amt, tax, st))

            # Payments: some invoices get 2 partial payments (fan-out!), some get failed payment, some none
            if st == "paid":
                if iid % 3 == 0:
                    p1 = round(sub_amt * 0.6, 2)
                    p2 = round(sub_amt - p1, 2)
                    pay_rows.append((pay_id, iid, add_days(issued, 5), p1, "card", "settled"))
                    pay_id += 1
                    pay_rows.append((pay_id, iid, add_days(issued, 12), p2, "ach", "settled"))
                    pay_id += 1
                else:
                    pay_rows.append((pay_id, iid, add_days(issued, rng.randint(1, 25)), sub_amt, rng.choice(["card", "wire", "ach"]), "settled"))
                    pay_id += 1
            elif st in ("open", "overdue") and iid % 2 == 0:
                pay_rows.append((pay_id, iid, add_days(issued, 10), round(sub_amt * 0.3, 2), "card", "failed"))
                pay_id += 1
            iid += 1

    # Usage events: duplicates on same feature/account, leave account n_acc with zero events
    features = ["api_call", "export_csv", "sso_login", "webhook", "ai_query"]
    usage_rows = []
    eid = 1
    for aid in range(1, n_acc):
        n_ev = rng.randint(4, 10)
        for _ in range(n_ev):
            feat = rng.choice(features)
            edate = rand_date(rng, "2024-01-05", "2025-12-15")
            units = rng.randint(5, 400)
            usage_rows.append((eid, aid, feat, edate, units))
            eid += 1

    return join_inserts([
        make_inserts("accounts", ["account_id", "account_name", "region", "industry", "created_at", "is_enterprise"], acc_rows),
        make_inserts("plans", ["plan_id", "plan_name", "tier", "monthly_price", "included_seats"], plan_rows),
        make_inserts("coupons", ["coupon_id", "code", "discount_pct", "valid_until"], coupon_rows),
        make_inserts("subscriptions", ["subscription_id", "account_id", "plan_id", "coupon_id", "status", "start_date", "end_date", "seats"], sub_rows),
        make_inserts("invoices", ["invoice_id", "subscription_id", "issued_date", "due_date", "subtotal", "tax_amount", "status"], inv_rows),
        make_inserts("payments", ["payment_id", "invoice_id", "paid_date", "amount", "method", "status"], pay_rows),
        make_inserts("usage_events", ["event_id", "account_id", "feature_name", "event_date", "units"], usage_rows),
    ])


def _saas_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_inv = [1, 2, 1, 2, 1, 1, 2, 1, 2, 1][v % 10]
        return RenderedTask(
            question=(
                f"List each plan_name with at least {min_inv} non-void invoices issued between {w0} and {w1}. "
                f"Columns: plan_name, invoice_count, total_subtotal (rounded to 2 decimals). "
                f"Sorted by total_subtotal descending, then plan_name ascending."
            ),
            gold_sql=(
                f"SELECT p.plan_name, COUNT(i.invoice_id) AS invoice_count, "
                f"ROUND(SUM(i.subtotal), 2) AS total_subtotal\n"
                f"FROM plans p\n"
                f"JOIN subscriptions s ON s.plan_id = p.plan_id\n"
                f"JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY p.plan_id, p.plan_name\n"
                f"HAVING COUNT(i.invoice_id) >= {min_inv}\n"
                f"ORDER BY total_subtotal DESC, p.plan_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_inv}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_units = [20, 50, 100, 150, 30, 80, 120, 40, 60, 90][v % 10]
        return RenderedTask(
            question=(
                f"For SaaS accounts with a non-null industry, find total usage units and distinct features used "
                f"from {w0} through {w1} where total units reach at least {min_units}. "
                f"Columns: account_id, account_name, distinct_features, total_units."
            ),
            gold_sql=(
                f"SELECT a.account_id, a.account_name, "
                f"COUNT(DISTINCT u.feature_name) AS distinct_features, "
                f"SUM(u.units) AS total_units\n"
                f"FROM accounts a\n"
                f"JOIN usage_events u ON u.account_id = a.account_id\n"
                f"WHERE a.industry IS NOT NULL AND u.event_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY a.account_id, a.account_name\n"
                f"HAVING SUM(u.units) >= {min_units};"
            ),
            variant_key=f"{w0}_{w1}_{min_units}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        methods = ["card", "ach", "wire", "card", "ach", "card", "wire", "ach", "card", "wire"]
        exclude_m = methods[v % len(methods)]
        return RenderedTask(
            question=(
                f"Summarize settled payments between {w0} and {w1} excluding method '{exclude_m}' by payment method. "
                f"Columns: method, payment_count, avg_amount (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT method, COUNT(payment_id) AS payment_count, "
                f"ROUND(AVG(amount), 2) AS avg_amount\n"
                f"FROM payments\n"
                f"WHERE status = 'settled' AND method != '{exclude_m}' "
                f"AND paid_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY method;"
            ),
            variant_key=f"{w0}_{w1}_{exclude_m}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every account in the accounts table, compute non-void billed total (subtotal + COALESCE(tax_amount, 0)) "
                f"for invoices issued between {w0} and {w1}. Accounts with no qualifying invoices must appear with 0.0. "
                f"Columns: account_id, account_name, billed_total (rounded to 2 decimals). "
                f"Sorted by billed_total descending, then account_id ascending."
            ),
            gold_sql=(
                f"SELECT a.account_id, a.account_name, "
                f"ROUND(COALESCE(SUM(i.subtotal + COALESCE(i.tax_amount, 0)), 0.0), 2) AS billed_total\n"
                f"FROM accounts a\n"
                f"LEFT JOIN subscriptions s ON s.account_id = a.account_id\n"
                f"LEFT JOIN invoices i ON i.subscription_id = s.subscription_id "
                f"AND i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY a.account_id, a.account_name\n"
                f"ORDER BY billed_total DESC, a.account_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Identify accounts that have NO settled payment recorded for any of their invoices between {w0} and {w1}. "
                f"Columns: account_id, account_name, region."
            ),
            gold_sql=(
                f"SELECT a.account_id, a.account_name, a.region\n"
                f"FROM accounts a\n"
                f"LEFT JOIN (\n"
                f"    SELECT DISTINCT s.account_id\n"
                f"    FROM subscriptions s\n"
                f"    JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"    JOIN payments p ON p.invoice_id = i.invoice_id\n"
                f"    WHERE p.status = 'settled' AND p.paid_date BETWEEN '{w0}' AND '{w1}'\n"
                f") paid_acc ON paid_acc.account_id = a.account_id\n"
                f"WHERE paid_acc.account_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By account region, calculate total non-void invoice count, paid invoice count, and collection rate "
                f"(percentage of non-void invoices with status 'paid', rounded to 2 decimals) for invoices issued between {w0} and {w1}. "
                f"Columns: region, total_invoices, paid_invoices, paid_rate_pct."
            ),
            gold_sql=(
                f"SELECT a.region, "
                f"COUNT(i.invoice_id) AS total_invoices, "
                f"SUM(CASE WHEN i.status = 'paid' THEN 1 ELSE 0 END) AS paid_invoices, "
                f"ROUND(100.0 * SUM(CASE WHEN i.status = 'paid' THEN 1 ELSE 0 END) / NULLIF(COUNT(i.invoice_id), 0), 2) AS paid_rate_pct\n"
                f"FROM accounts a\n"
                f"JOIN subscriptions s ON s.account_id = a.account_id\n"
                f"JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY a.region;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each account with non-void invoices issued between {w0} and {w1}, compute total invoiced subtotal "
                f"and total settled payment amount on those invoices without fan-out double counting. "
                f"Columns: account_id, account_name, invoiced_subtotal, settled_total (both rounded to 2 decimals). "
                f"Sorted by account_id ascending."
            ),
            gold_sql=(
                f"WITH inv_agg AS (\n"
                f"    SELECT s.account_id, i.invoice_id, i.subtotal\n"
                f"    FROM subscriptions s\n"
                f"    JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"    WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"),\n"
                f"pay_agg AS (\n"
                f"    SELECT invoice_id, SUM(amount) AS paid_amt\n"
                f"    FROM payments\n"
                f"    WHERE status = 'settled'\n"
                f"    GROUP BY invoice_id\n"
                f")\n"
                f"SELECT a.account_id, a.account_name, "
                f"ROUND(SUM(ia.subtotal), 2) AS invoiced_subtotal, "
                f"ROUND(COALESCE(SUM(pa.paid_amt), 0.0), 2) AS settled_total\n"
                f"FROM inv_agg ia\n"
                f"JOIN accounts a ON a.account_id = ia.account_id\n"
                f"LEFT JOIN pay_agg pa ON pa.invoice_id = ia.invoice_id\n"
                f"GROUP BY a.account_id, a.account_name\n"
                f"ORDER BY a.account_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank accounts within each region by their non-void invoiced subtotal between {w0} and {w1} using DENSE_RANK "
                f"(ties share rank; keep ranks <= {top_k}). Include only accounts with positive billed subtotal. "
                f"Columns: region, account_id, account_name, billed_subtotal (rounded to 2 decimals), region_rank. "
                f"Sorted by region ascending, region_rank ascending, account_id ascending."
            ),
            gold_sql=(
                f"WITH acc_rev AS (\n"
                f"    SELECT a.region, a.account_id, a.account_name, ROUND(SUM(i.subtotal), 2) AS billed_subtotal\n"
                f"    FROM accounts a\n"
                f"    JOIN subscriptions s ON s.account_id = a.account_id\n"
                f"    JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"    WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY a.region, a.account_id, a.account_name\n"
                f"),\n"
                f"ranked AS (\n"
                f"    SELECT region, account_id, account_name, billed_subtotal,\n"
                f"           DENSE_RANK() OVER (PARTITION BY region ORDER BY billed_subtotal DESC) AS region_rank\n"
                f"    FROM acc_rev\n"
                f")\n"
                f"SELECT region, account_id, account_name, billed_subtotal, region_rank\n"
                f"FROM ranked\n"
                f"WHERE region_rank <= {top_k}\n"
                f"ORDER BY region ASC, region_rank ASC, account_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly non-void invoice subtotal between {w0} and {w1}, along with the prior month's subtotal "
                f"(LAG) and cumulative running subtotal across months. "
                f"Columns: invoice_month (YYYY-MM), monthly_subtotal, prev_month_subtotal, cumulative_subtotal (all rounded to 2 decimals). "
                f"Sorted by invoice_month ascending."
            ),
            gold_sql=(
                f"WITH monthly AS (\n"
                f"    SELECT substr(issued_date, 1, 7) AS invoice_month, ROUND(SUM(subtotal), 2) AS monthly_subtotal\n"
                f"    FROM invoices\n"
                f"    WHERE status != 'void' AND issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(issued_date, 1, 7)\n"
                f")\n"
                f"SELECT invoice_month, monthly_subtotal,\n"
                f"       LAG(monthly_subtotal) OVER (ORDER BY invoice_month) AS prev_month_subtotal,\n"
                f"       ROUND(SUM(monthly_subtotal) OVER (ORDER BY invoice_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS cumulative_subtotal\n"
                f"FROM monthly\n"
                f"ORDER BY invoice_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each plan tier, compute total settled payment revenue from invoices issued between {w0} and {w1} "
                f"and each tier's percentage share of overall settled revenue across all tiers. "
                f"Columns: tier, tier_settled (rounded to 2 decimals), share_pct (rounded to 2 decimals). "
                f"Sorted by tier_settled descending, tier ascending."
            ),
            gold_sql=(
                f"WITH tier_pay AS (\n"
                f"    SELECT p.tier, SUM(pay.amount) AS raw_settled\n"
                f"    FROM plans p\n"
                f"    JOIN subscriptions s ON s.plan_id = p.plan_id\n"
                f"    JOIN invoices i ON i.subscription_id = s.subscription_id\n"
                f"    JOIN payments pay ON pay.invoice_id = i.invoice_id\n"
                f"    WHERE i.status != 'void' AND pay.status = 'settled' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY p.tier\n"
                f")\n"
                f"SELECT tier, ROUND(raw_settled, 2) AS tier_settled,\n"
                f"       ROUND(100.0 * raw_settled / NULLIF(SUM(raw_settled) OVER (), 0), 2) AS share_pct\n"
                f"FROM tier_pay\n"
                f"ORDER BY tier_settled DESC, tier ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT a.account_id, a.account_name, COUNT(u.event_id) AS event_count\n"
            f"FROM accounts a\n"
            f"LEFT JOIN usage_events u ON u.account_id = a.account_id\n"
            f"WHERE u.event_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.account_id, a.account_name\n"
            f"ORDER BY a.account_id ASC;"
        )
        gold = (
            f"SELECT a.account_id, a.account_name, COUNT(u.event_id) AS event_count\n"
            f"FROM accounts a\n"
            f"LEFT JOIN usage_events u ON u.account_id = a.account_id AND u.event_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.account_id, a.account_name\n"
            f"ORDER BY a.account_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so that EVERY account is kept with event_count = 0 when it has no usage events "
                f"between {w0} and {w1}. Columns: account_id, account_name, event_count. Sorted by account_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT s.account_id, ROUND(SUM(i.subtotal), 2) AS total_invoiced, "
            f"ROUND(COALESCE(SUM(p.amount), 0.0), 2) AS total_paid\n"
            f"FROM subscriptions s\n"
            f"JOIN invoices i ON i.subscription_id = s.subscription_id\n"
            f"LEFT JOIN payments p ON p.invoice_id = i.invoice_id AND p.status = 'settled'\n"
            f"WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.account_id\n"
            f"ORDER BY s.account_id ASC;"
        )
        gold = (
            f"WITH inv AS (\n"
            f"    SELECT s.account_id, i.invoice_id, i.subtotal\n"
            f"    FROM subscriptions s\n"
            f"    JOIN invoices i ON i.subscription_id = s.subscription_id\n"
            f"    WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
            f"),\n"
            f"pay AS (\n"
            f"    SELECT invoice_id, SUM(amount) AS paid_amt\n"
            f"    FROM payments\n"
            f"    WHERE status = 'settled'\n"
            f"    GROUP BY invoice_id\n"
            f")\n"
            f"SELECT inv.account_id, ROUND(SUM(inv.subtotal), 2) AS total_invoiced, "
            f"ROUND(COALESCE(SUM(pay.paid_amt), 0.0), 2) AS total_paid\n"
            f"FROM inv\n"
            f"LEFT JOIN pay ON pay.invoice_id = inv.invoice_id\n"
            f"GROUP BY inv.account_id\n"
            f"ORDER BY inv.account_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so partial payments on an invoice do not double-count i.subtotal for non-void invoices "
                f"issued between {w0} and {w1}. Columns: account_id, total_invoiced, total_paid. Sorted by account_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT a.region, COUNT(*) AS invoice_rows, ROUND(SUM(i.subtotal), 2) AS net_subtotal\n"
            f"FROM accounts a\n"
            f"JOIN subscriptions s ON s.account_id = a.account_id\n"
            f"JOIN invoices i ON i.subscription_id = s.subscription_id\n"
            f"WHERE i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.region\n"
            f"ORDER BY a.region ASC;"
        )
        gold = (
            f"SELECT a.region, COUNT(i.tax_amount) AS taxed_invoices, ROUND(SUM(i.subtotal), 2) AS net_subtotal\n"
            f"FROM accounts a\n"
            f"JOIN subscriptions s ON s.account_id = a.account_id\n"
            f"JOIN invoices i ON i.subscription_id = s.subscription_id\n"
            f"WHERE i.status != 'void' AND i.issued_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.region\n"
            f"ORDER BY a.region ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so it excludes void invoices issued between {w0} and {w1} and counts only invoices "
                f"with a non-null tax_amount (column taxed_invoices). Columns: region, taxed_invoices, net_subtotal. Sorted by region ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_plan_invoices", "moderate", "join_having", True, "Exclude void invoices before grouping by plan.", m1),
        TaskSpec("m2_industry_usage", "moderate", "null_distinct_having", False, "Filter industry IS NOT NULL and use COUNT(DISTINCT feature_name).", m2),
        TaskSpec("m3_payment_method_avg", "moderate", "filter_agg", False, "Filter to settled payments and exclude the named method.", m3),
        TaskSpec("h1_account_billed_left", "hard", "left_join_coalesce", True, "Put status and date filters in LEFT JOIN ON clause and COALESCE NULL tax_amount.", h1),
        TaskSpec("h2_unpaid_accounts_antijoin", "hard", "left_join_antijoin", False, "Pre-filter settled payments in window before LEFT JOIN anti-join.", h2),
        TaskSpec("h3_region_paid_rate", "hard", "conditional_agg", False, "Use floating-point 100.0 * SUM(CASE...) / NULLIF(COUNT(...), 0).", h3),
        TaskSpec("h4_invoiced_vs_settled", "hard", "preagg_fanout", True, "Aggregate payments per invoice before joining to avoid subtotal fan-out.", h4),
        TaskSpec("x1_region_revenue_rank", "extra_hard", "window_cte", True, "Aggregate per account first, then apply DENSE_RANK() partitioned by region.", x1),
        TaskSpec("x2_monthly_lag_running", "extra_hard", "window_lag_running", True, "Group by YYYY-MM month first, then apply LAG and cumulative SUM window.", x2),
        TaskSpec("x3_tier_revenue_share", "extra_hard", "share_of_total", True, "Compute tier totals in a CTE, then divide by SUM() OVER () for share_pct.", x3),
        TaskSpec("b1_left_join_where", "bug_repair", "bug_left_join_where", True, "Move right-table date predicate from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_payment_fanout", "bug_repair", "bug_fanout", True, "Pre-aggregate payments per invoice in a CTE so partial payments do not inflate subtotal.", b2),
        TaskSpec("b3_void_and_null_tax", "bug_repair", "bug_null_count", True, "Exclude status='void' and use COUNT(i.tax_amount) instead of COUNT(*).", b3),
    ]


# =============================================================================
# 2. ECOMMERCE OPS
# =============================================================================

_ECOM_DDL = """CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    country TEXT NOT NULL,
    loyalty_tier TEXT,
    signup_date TEXT NOT NULL
);

CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT NOT NULL,
    department TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    category_id INTEGER NOT NULL REFERENCES categories(category_id),
    product_name TEXT NOT NULL,
    unit_price REAL NOT NULL,
    cost_price REAL NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,
    status TEXT NOT NULL,
    shipping_fee REAL
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    discount_amount REAL NOT NULL
);

CREATE TABLE shipments (
    shipment_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    carrier TEXT NOT NULL,
    shipped_date TEXT NOT NULL,
    delivered_date TEXT,
    status TEXT NOT NULL
);

CREATE TABLE returns (
    return_id INTEGER PRIMARY KEY,
    order_item_id INTEGER NOT NULL REFERENCES order_items(order_item_id),
    return_date TEXT NOT NULL,
    refund_amount REAL NOT NULL,
    reason TEXT NOT NULL
);"""


def _ecom_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 202)
    firsts = ["Aria", "Mateo", "Nora", "Liam", "Priya", "Owen", "Mei", "Lucas", "Zara", "Devon", "Freya", "Hugo", "Elena", "Samir", "Tessa", "Koji"]
    lasts = ["Chen", "Novak", "Patel", "Silva", "Keller", "Okafor", "Jensen", "Rossi", "Park", "Bauer", "Vega", "Sato"]
    countries = ["US", "DE", "UK", "JP"]
    tiers = ["bronze", "silver", "gold", None]

    n_cust = rng.randint(12, 15)
    cust_rows = []
    for cid in range(1, n_cust + 1):
        nm = f"{firsts[(cid + seed) % len(firsts)]} {lasts[(cid * 3 + seed) % len(lasts)]}"
        ctry = countries[(cid - 1) % len(countries)]
        tier = None if cid in (2, 8) else rng.choice(tiers[:-1])
        cust_rows.append((cid, nm, ctry, tier, rand_date(rng, "2023-05-01", "2024-06-01")))

    cat_rows = [
        (1, "Audio", "Electronics"),
        (2, "Wearables", "Electronics"),
        (3, "Cookware", "Home"),
        (4, "Lighting", "Home"),
        (5, "Apparel", "Lifestyle"),
    ]

    prod_rows = []
    for pid in range(1, 13):
        cat_id = ((pid - 1) % 5) + 1
        cost = round(rng.uniform(12.0, 95.0), 2)
        price = round(cost * rng.uniform(1.4, 2.2), 2)
        prod_rows.append((pid, cat_id, f"Item-{cat_id}-{pid}-S{seed % 11}", price, cost))

    # Leave last 2 customers with ZERO orders
    order_rows = []
    item_rows = []
    ship_rows = []
    ret_rows = []
    oid = 1
    oi_id = 1
    sh_id = 1
    rt_id = 1
    tied_qty = 4 + (seed % 3)
    for cid in range(1, n_cust - 1):
        n_ord = rng.randint(3, 5)
        for j in range(n_ord):
            odate = rand_date(rng, "2024-01-10", "2025-12-05")
            st = "cancelled" if (j == 0 and cid % 3 == 0) else rng.choice(["completed", "completed", "shipped", "processing"])
            sfee = None if (oid % 4 == 0) else round(rng.choice([0.0, 7.5, 12.0, 18.5]), 2)
            order_rows.append((oid, cid, odate, st, sfee))

            # 2-3 items per order
            n_items = rng.randint(2, 3)
            for k in range(n_items):
                pid = rng.randint(1, 12)
                qty = tied_qty if (cid in (3, 4) and j == 1 and k == 0) else rng.randint(1, 5)
                up = prod_rows[pid - 1][3]
                disc = round(rng.choice([0.0, 5.0, 10.0, 15.0]), 2)
                item_rows.append((oi_id, oid, pid, qty, up, disc))
                if st == "completed" and oi_id % 5 == 0:
                    ret_rows.append((rt_id, oi_id, add_days(odate, rng.randint(7, 25)), round(up * 0.8, 2), rng.choice(["damaged", "wrong_size", "changed_mind"])))
                    rt_id += 1
                oi_id += 1

            # Shipments: some orders split into 2 shipments (fan-out!)
            if st in ("completed", "shipped"):
                n_sh = 2 if oid % 3 == 0 else 1
                for s_idx in range(n_sh):
                    sdate = add_days(odate, 1 + s_idx)
                    ddate = None if (st == "shipped" and s_idx == n_sh - 1) else add_days(sdate, rng.randint(2, 9))
                    sh_st = "delivered" if ddate is not None else "in_transit"
                    ship_rows.append((sh_id, oid, rng.choice(["UPS", "FedEx", "DHL"]), sdate, ddate, sh_st))
                    sh_id += 1
            oid += 1

    return join_inserts([
        make_inserts("customers", ["customer_id", "full_name", "country", "loyalty_tier", "signup_date"], cust_rows),
        make_inserts("categories", ["category_id", "category_name", "department"], cat_rows),
        make_inserts("products", ["product_id", "category_id", "product_name", "unit_price", "cost_price"], prod_rows),
        make_inserts("orders", ["order_id", "customer_id", "order_date", "status", "shipping_fee"], order_rows),
        make_inserts("order_items", ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount_amount"], item_rows),
        make_inserts("shipments", ["shipment_id", "order_id", "carrier", "shipped_date", "delivered_date", "status"], ship_rows),
        make_inserts("returns", ["return_id", "order_item_id", "return_date", "refund_amount", "reason"], ret_rows),
    ])


def _ecom_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_qty = [3, 5, 4, 6, 3, 5, 4, 6, 3, 5][v % 10]
        return RenderedTask(
            question=(
                f"Find each category_name whose non-cancelled orders between {w0} and {w1} sold at least {min_qty} total units. "
                f"Columns: category_name, total_units, net_sales (SUM(quantity * unit_price - discount_amount), rounded to 2 decimals). "
                f"Sorted by net_sales descending, category_name ascending."
            ),
            gold_sql=(
                f"SELECT c.category_name, SUM(oi.quantity) AS total_units, "
                f"ROUND(SUM(oi.quantity * oi.unit_price - oi.discount_amount), 2) AS net_sales\n"
                f"FROM categories c\n"
                f"JOIN products p ON p.category_id = c.category_id\n"
                f"JOIN order_items oi ON oi.product_id = p.product_id\n"
                f"JOIN orders o ON o.order_id = oi.order_id\n"
                f"WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.category_id, c.category_name\n"
                f"HAVING SUM(oi.quantity) >= {min_qty}\n"
                f"ORDER BY net_sales DESC, c.category_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_qty}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For delivered shipments shipped between {w0} and {w1} (where delivered_date is not null), compute average transit days "
                f"(julianday(delivered_date) - julianday(shipped_date)) per carrier. "
                f"Columns: carrier, delivered_shipments, avg_transit_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT carrier, COUNT(shipment_id) AS delivered_shipments, "
                f"ROUND(AVG(julianday(delivered_date) - julianday(shipped_date)), 2) AS avg_transit_days\n"
                f"FROM shipments\n"
                f"WHERE delivered_date IS NOT NULL AND shipped_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY carrier;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For customers with a non-null loyalty_tier, count distinct non-cancelled orders and total shipping_fee "
                f"(treating NULL shipping_fee as 0) placed between {w0} and {w1}. "
                f"Columns: loyalty_tier, order_count, total_shipping (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT c.loyalty_tier, COUNT(DISTINCT o.order_id) AS order_count, "
                f"ROUND(SUM(COALESCE(o.shipping_fee, 0.0)), 2) AS total_shipping\n"
                f"FROM customers c\n"
                f"JOIN orders o ON o.customer_id = c.customer_id\n"
                f"WHERE c.loyalty_tier IS NOT NULL AND o.status != 'cancelled' "
                f"AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.loyalty_tier;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Show every customer's net spend (SUM(quantity * unit_price - discount_amount)) on non-cancelled orders "
                f"placed between {w0} and {w1}, keeping customers with no matching orders at 0.0. "
                f"Columns: customer_id, full_name, net_spend (rounded to 2 decimals). Sorted by net_spend descending, customer_id ascending."
            ),
            gold_sql=(
                f"SELECT c.customer_id, c.full_name, "
                f"ROUND(COALESCE(SUM(oi.quantity * oi.unit_price - oi.discount_amount), 0.0), 2) AS net_spend\n"
                f"FROM customers c\n"
                f"LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status != 'cancelled' "
                f"AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN order_items oi ON oi.order_id = o.order_id\n"
                f"GROUP BY c.customer_id, c.full_name\n"
                f"ORDER BY net_spend DESC, c.customer_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"List all customers who placed zero non-cancelled orders between {w0} and {w1}. "
                f"Columns: customer_id, full_name, country."
            ),
            gold_sql=(
                f"SELECT c.customer_id, c.full_name, c.country\n"
                f"FROM customers c\n"
                f"LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status != 'cancelled' "
                f"AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE o.order_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each customer country, compute total orders, cancelled orders, and cancellation percentage "
                f"(rounded to 2 decimals) for orders dated between {w0} and {w1}. "
                f"Columns: country, total_orders, cancelled_orders, cancel_pct."
            ),
            gold_sql=(
                f"SELECT c.country, COUNT(o.order_id) AS total_orders, "
                f"SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_orders, "
                f"ROUND(100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(o.order_id), 0), 2) AS cancel_pct\n"
                f"FROM customers c\n"
                f"JOIN orders o ON o.customer_id = c.customer_id\n"
                f"WHERE o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.country;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each department, compute net sales from non-cancelled orders between {w0} and {w1} minus total refunds "
                f"from returns on those order items, keeping products with zero returns. "
                f"Columns: department, gross_net_sales, total_refunds, net_after_returns (all rounded to 2 decimals). "
                f"Sorted by net_after_returns descending, department ascending."
            ),
            gold_sql=(
                f"WITH item_rev AS (\n"
                f"    SELECT cat.department, oi.order_item_id, (oi.quantity * oi.unit_price - oi.discount_amount) AS item_net\n"
                f"    FROM categories cat\n"
                f"    JOIN products p ON p.category_id = cat.category_id\n"
                f"    JOIN order_items oi ON oi.product_id = p.product_id\n"
                f"    JOIN orders o ON o.order_id = oi.order_id\n"
                f"    WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"),\n"
                f"ret_agg AS (\n"
                f"    SELECT order_item_id, SUM(refund_amount) AS refund_sum\n"
                f"    FROM returns\n"
                f"    GROUP BY order_item_id\n"
                f")\n"
                f"SELECT ir.department, ROUND(SUM(ir.item_net), 2) AS gross_net_sales, "
                f"ROUND(COALESCE(SUM(ra.refund_sum), 0.0), 2) AS total_refunds, "
                f"ROUND(SUM(ir.item_net) - COALESCE(SUM(ra.refund_sum), 0.0), 2) AS net_after_returns\n"
                f"FROM item_rev ir\n"
                f"LEFT JOIN ret_agg ra ON ra.order_item_id = ir.order_item_id\n"
                f"GROUP BY ir.department\n"
                f"ORDER BY net_after_returns DESC, ir.department ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank products inside each category by total gross profit SUM(quantity * (oi.unit_price - p.cost_price) - discount_amount) "
                f"for non-cancelled orders between {w0} and {w1} using DENSE_RANK, returning ranks <= {top_k}. "
                f"Columns: category_name, product_id, gross_profit (rounded to 2 decimals), cat_rank. "
                f"Sorted by category_name ascending, cat_rank ascending, product_id ascending."
            ),
            gold_sql=(
                f"WITH prod_profit AS (\n"
                f"    SELECT c.category_name, p.product_id, "
                f"ROUND(SUM(oi.quantity * (oi.unit_price - p.cost_price) - oi.discount_amount), 2) AS gross_profit\n"
                f"    FROM categories c\n"
                f"    JOIN products p ON p.category_id = c.category_id\n"
                f"    JOIN order_items oi ON oi.product_id = p.product_id\n"
                f"    JOIN orders o ON o.order_id = oi.order_id\n"
                f"    WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY c.category_name, p.product_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT category_name, product_id, gross_profit,\n"
                f"           DENSE_RANK() OVER (PARTITION BY category_name ORDER BY gross_profit DESC) AS cat_rank\n"
                f"    FROM prod_profit\n"
                f")\n"
                f"SELECT category_name, product_id, gross_profit, cat_rank\n"
                f"FROM rk\n"
                f"WHERE cat_rank <= {top_k}\n"
                f"ORDER BY category_name ASC, cat_rank ASC, product_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For non-cancelled orders between {w0} and {w1}, calculate monthly net sales, previous month net sales (LAG), "
                f"and month-over-month delta (current minus previous, rounded to 2 decimals). "
                f"Columns: order_month, monthly_sales, prev_sales, mom_delta. Sorted by order_month ascending."
            ),
            gold_sql=(
                f"WITH ms AS (\n"
                f"    SELECT substr(o.order_date, 1, 7) AS order_month, "
                f"ROUND(SUM(oi.quantity * oi.unit_price - oi.discount_amount), 2) AS monthly_sales\n"
                f"    FROM orders o\n"
                f"    JOIN order_items oi ON oi.order_id = o.order_id\n"
                f"    WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(o.order_date, 1, 7)\n"
                f")\n"
                f"SELECT order_month, monthly_sales,\n"
                f"       LAG(monthly_sales) OVER (ORDER BY order_month) AS prev_sales,\n"
                f"       ROUND(monthly_sales - LAG(monthly_sales) OVER (ORDER BY order_month), 2) AS mom_delta\n"
                f"FROM ms\n"
                f"ORDER BY order_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each country's share of total non-cancelled net sales between {w0} and {w1}. "
                f"Columns: country, country_sales (rounded to 2 decimals), sales_share_pct (rounded to 2 decimals). "
                f"Sorted by country_sales descending, country ascending."
            ),
            gold_sql=(
                f"WITH cs AS (\n"
                f"    SELECT c.country, SUM(oi.quantity * oi.unit_price - oi.discount_amount) AS raw_sales\n"
                f"    FROM customers c\n"
                f"    JOIN orders o ON o.customer_id = c.customer_id\n"
                f"    JOIN order_items oi ON oi.order_id = o.order_id\n"
                f"    WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY c.country\n"
                f")\n"
                f"SELECT country, ROUND(raw_sales, 2) AS country_sales,\n"
                f"       ROUND(100.0 * raw_sales / NULLIF(SUM(raw_sales) OVER (), 0), 2) AS sales_share_pct\n"
                f"FROM cs\n"
                f"ORDER BY country_sales DESC, country ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT o.customer_id, ROUND(SUM(oi.quantity * oi.unit_price), 2) AS gross_merch, "
            f"COUNT(s.shipment_id) AS shipment_count\n"
            f"FROM orders o\n"
            f"JOIN order_items oi ON oi.order_id = o.order_id\n"
            f"LEFT JOIN shipments s ON s.order_id = o.order_id\n"
            f"WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY o.customer_id\n"
            f"ORDER BY o.customer_id ASC;"
        )
        gold = (
            f"WITH item_tot AS (\n"
            f"    SELECT o.customer_id, o.order_id, SUM(oi.quantity * oi.unit_price) AS order_merch\n"
            f"    FROM orders o\n"
            f"    JOIN order_items oi ON oi.order_id = o.order_id\n"
            f"    WHERE o.status != 'cancelled' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY o.customer_id, o.order_id\n"
            f"),\n"
            f"ship_tot AS (\n"
            f"    SELECT order_id, COUNT(shipment_id) AS ship_cnt\n"
            f"    FROM shipments\n"
            f"    GROUP BY order_id\n"
            f")\n"
            f"SELECT it.customer_id, ROUND(SUM(it.order_merch), 2) AS gross_merch, "
            f"COALESCE(SUM(st.ship_cnt), 0) AS shipment_count\n"
            f"FROM item_tot it\n"
            f"LEFT JOIN ship_tot st ON st.order_id = it.order_id\n"
            f"GROUP BY it.customer_id\n"
            f"ORDER BY it.customer_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining order_items and shipments on the same order does not multiply gross_merch "
                f"or shipment_count for non-cancelled orders between {w0} and {w1}. "
                f"Columns: customer_id, gross_merch, shipment_count. Sorted by customer_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT c.customer_id, c.full_name, COUNT(o.order_id) AS completed_orders\n"
            f"FROM customers c\n"
            f"INNER JOIN orders o ON o.customer_id = c.customer_id\n"
            f"WHERE o.status = 'completed' AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.customer_id, c.full_name\n"
            f"ORDER BY c.customer_id ASC;"
        )
        gold = (
            f"SELECT c.customer_id, c.full_name, COUNT(o.order_id) AS completed_orders\n"
            f"FROM customers c\n"
            f"LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status = 'completed' "
            f"AND o.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY c.customer_id, c.full_name\n"
            f"ORDER BY c.customer_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so all customers appear—even those with 0 completed orders between {w0} and {w1}. "
                f"Columns: customer_id, full_name, completed_orders. Sorted by customer_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT carrier, COUNT(*) AS delivered_count, "
            f"ROUND(SUM(CASE WHEN status = 'delivered' THEN 1 ELSE 0 END) / COUNT(*), 4) AS delivery_ratio\n"
            f"FROM shipments\n"
            f"WHERE shipped_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY carrier\n"
            f"ORDER BY carrier ASC;"
        )
        gold = (
            f"SELECT carrier, COUNT(delivered_date) AS delivered_count, "
            f"ROUND(1.0 * COUNT(delivered_date) / NULLIF(COUNT(*), 0), 4) AS delivery_ratio\n"
            f"FROM shipments\n"
            f"WHERE shipped_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY carrier\n"
            f"ORDER BY carrier ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query for shipments shipped between {w0} and {w1} so delivered_count counts only rows "
                f"with non-null delivered_date and delivery_ratio avoids SQLite integer division truncation. "
                f"Columns: carrier, delivered_count, delivery_ratio. Sorted by carrier ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_category_sales", "moderate", "join_having", True, "Exclude cancelled orders and compute quantity * unit_price - discount_amount.", m1),
        TaskSpec("m2_carrier_transit_days", "moderate", "date_arithmetic", False, "Filter delivered_date IS NOT NULL and use julianday difference.", m2),
        TaskSpec("m3_tier_shipping", "moderate", "null_distinct_having", False, "Filter loyalty_tier IS NOT NULL and COALESCE NULL shipping_fee.", m3),
        TaskSpec("h1_customer_net_spend", "hard", "left_join_coalesce", True, "Keep all customers via LEFT JOIN with order predicates in ON.", h1),
        TaskSpec("h2_inactive_customers", "hard", "left_join_antijoin", False, "LEFT JOIN filtered non-cancelled orders and test order_id IS NULL.", h2),
        TaskSpec("h3_country_cancel_rate", "hard", "conditional_agg", False, "Use floating-point division 100.0 * SUM(CASE...) / NULLIF(COUNT(...), 0).", h3),
        TaskSpec("h4_dept_net_after_returns", "hard", "preagg_fanout", True, "Aggregate returns by order_item_id before joining to order_items.", h4),
        TaskSpec("x1_category_profit_rank", "extra_hard", "window_cte", True, "Compute gross_profit per product in CTE, then DENSE_RANK by category.", x1),
        TaskSpec("x2_monthly_sales_mom", "extra_hard", "window_lag_running", True, "Aggregate monthly sales first, then compute LAG and delta.", x2),
        TaskSpec("x3_country_sales_share", "extra_hard", "share_of_total", True, "Use SUM(raw_sales) OVER () in outer query to compute share_pct.", x3),
        TaskSpec("b1_item_shipment_fanout", "bug_repair", "bug_fanout", True, "Aggregate order_items and shipments in separate CTEs before joining by order_id.", b1),
        TaskSpec("b2_inner_join_drops_zero", "bug_repair", "bug_inner_join_drop", True, "Switch INNER JOIN to LEFT JOIN and move filters into ON.", b2),
        TaskSpec("b3_int_div_and_count_star", "bug_repair", "bug_null_count", True, "Use COUNT(delivered_date) and multiply numerator by 1.0.", b3),
    ]


# =============================================================================
# 3. CLINICAL VISITS
# =============================================================================

_CLINICAL_DDL = """CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL,
    floor_num INTEGER NOT NULL
);

CREATE TABLE clinicians (
    clinician_id INTEGER PRIMARY KEY,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    clinician_name TEXT NOT NULL,
    specialty TEXT NOT NULL,
    hire_date TEXT NOT NULL
);

CREATE TABLE patients (
    patient_id INTEGER PRIMARY KEY,
    patient_name TEXT NOT NULL,
    birth_year INTEGER NOT NULL,
    insurance_group TEXT,
    primary_clinician_id INTEGER REFERENCES clinicians(clinician_id)
);

CREATE TABLE appointments (
    appointment_id INTEGER PRIMARY KEY,
    patient_id INTEGER NOT NULL REFERENCES patients(patient_id),
    clinician_id INTEGER NOT NULL REFERENCES clinicians(clinician_id),
    visit_date TEXT NOT NULL,
    status TEXT NOT NULL,
    copay_amount REAL
);

CREATE TABLE diagnoses (
    diagnosis_id INTEGER PRIMARY KEY,
    appointment_id INTEGER NOT NULL REFERENCES appointments(appointment_id),
    icd_code TEXT NOT NULL,
    severity TEXT NOT NULL
);

CREATE TABLE prescriptions (
    prescription_id INTEGER PRIMARY KEY,
    appointment_id INTEGER NOT NULL REFERENCES appointments(appointment_id),
    drug_name TEXT NOT NULL,
    days_supply INTEGER NOT NULL,
    cost_usd REAL NOT NULL
);

CREATE TABLE lab_results (
    lab_id INTEGER PRIMARY KEY,
    appointment_id INTEGER NOT NULL REFERENCES appointments(appointment_id),
    panel_name TEXT NOT NULL,
    numeric_value REAL,
    is_abnormal INTEGER NOT NULL
);"""


def _clinical_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 303)
    dept_rows = [
        (1, "Cardiology", 3),
        (2, "Neurology", 4),
        (3, "Internal Medicine", 2),
        (4, "Orthopedics", 5),
    ]
    cnames = ["Dr. Alvarez", "Dr. Osei", "Dr. Lindholm", "Dr. Patel", "Dr. Morales", "Dr. Cho", "Dr. Novak", "Dr. Brooks"]
    specs = ["Cardiology", "Neurology", "Internal", "Orthopedics"]
    clin_rows = []
    for cid in range(1, 9):
        did = ((cid - 1) % 4) + 1
        clin_rows.append((cid, did, f"{cnames[(cid + seed) % len(cnames)]} #{cid}", specs[did - 1], rand_date(rng, "2018-01-01", "2023-06-01")))

    ins_groups = ["BlueCross", "Aetna", "Medicare", None]
    n_pat = rng.randint(13, 17)
    pat_rows = []
    for pid in range(1, n_pat + 1):
        ins = None if pid in (2, 9) else rng.choice(ins_groups[:-1])
        prim = None if pid == n_pat else ((pid - 1) % 7) + 1  # clinician 8 has fewer/zero primary
        pat_rows.append((pid, f"Patient-{seed % 13}-{pid:02d}", rng.randint(1948, 2004), ins, prim))

    # Appointments: leave last 2 patients with ZERO appointments; clinician 8 gets zero appointments in some windows
    appt_rows = []
    diag_rows = []
    rx_rows = []
    lab_rows = []
    aid = 1
    dg_id = 1
    rx_id = 1
    lb_id = 1
    icds = ["I10", "E11", "M54", "G43", "J45", "K21"]
    drugs = ["Lisinopril", "Metformin", "Atorvastatin", "Sumatriptan", "Albuterol", "Omeprazole"]
    panels = ["CBC", "CMP", "Lipid", "HbA1c"]
    tied_copay = round(35.0 + (seed % 7) * 5.0, 2)

    for pid in range(1, n_pat - 1):
        n_ap = rng.randint(3, 5)
        for j in range(n_ap):
            cid = rng.randint(1, 7) if pid > 2 else rng.randint(1, 8)
            vdate = rand_date(rng, "2024-01-10", "2025-12-12")
            st = "no_show" if (j == 0 and pid % 3 == 0) else ("cancelled" if (j == 1 and pid % 4 == 0) else "completed")
            copay = None if (aid % 5 == 0) else (tied_copay if pid in (3, 4) else round(rng.choice([20.0, 30.0, 40.0, 55.0]), 2))
            appt_rows.append((aid, pid, cid, vdate, st, copay))

            if st == "completed":
                # 1-2 diagnoses
                for k in range(rng.randint(1, 2)):
                    diag_rows.append((dg_id, aid, rng.choice(icds), rng.choice(["mild", "moderate", "severe"])))
                    dg_id += 1
                # 1-2 prescriptions (fan-out with labs!)
                for k in range(rng.randint(1, 2)):
                    rx_rows.append((rx_id, aid, rng.choice(drugs), rng.choice([14, 30, 60, 90]), round(rng.uniform(15.0, 260.0), 2)))
                    rx_id += 1
                # 1-2 lab results (some numeric_value NULL)
                for k in range(rng.randint(1, 2)):
                    nval = None if (lb_id % 4 == 0) else round(rng.uniform(3.5, 185.0), 2)
                    abn = 1 if (nval is not None and lb_id % 3 == 0) else 0
                    lab_rows.append((lb_id, aid, rng.choice(panels), nval, abn))
                    lb_id += 1
            aid += 1

    return join_inserts([
        make_inserts("departments", ["department_id", "department_name", "floor_num"], dept_rows),
        make_inserts("clinicians", ["clinician_id", "department_id", "clinician_name", "specialty", "hire_date"], clin_rows),
        make_inserts("patients", ["patient_id", "patient_name", "birth_year", "insurance_group", "primary_clinician_id"], pat_rows),
        make_inserts("appointments", ["appointment_id", "patient_id", "clinician_id", "visit_date", "status", "copay_amount"], appt_rows),
        make_inserts("diagnoses", ["diagnosis_id", "appointment_id", "icd_code", "severity"], diag_rows),
        make_inserts("prescriptions", ["prescription_id", "appointment_id", "drug_name", "days_supply", "cost_usd"], rx_rows),
        make_inserts("lab_results", ["lab_id", "appointment_id", "panel_name", "numeric_value", "is_abnormal"], lab_rows),
    ])


def _clinical_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_v = [2, 3, 2, 3, 2, 1, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"List each department_name with at least {min_v} completed appointments between {w0} and {w1}. "
                f"Columns: department_name, completed_visits, total_copay (treating NULL copay_amount as 0, rounded to 2 decimals). "
                f"Sorted by total_copay descending, department_name ascending."
            ),
            gold_sql=(
                f"SELECT d.department_name, COUNT(a.appointment_id) AS completed_visits, "
                f"ROUND(SUM(COALESCE(a.copay_amount, 0.0)), 2) AS total_copay\n"
                f"FROM departments d\n"
                f"JOIN clinicians c ON c.department_id = d.department_id\n"
                f"JOIN appointments a ON a.clinician_id = c.clinician_id\n"
                f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.department_id, d.department_name\n"
                f"HAVING COUNT(a.appointment_id) >= {min_v}\n"
                f"ORDER BY total_copay DESC, d.department_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_v}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For completed appointments between {w0} and {w1}, count distinct patients and total prescription cost "
                f"by drug_name for prescriptions with days_supply >= 30. "
                f"Columns: drug_name, distinct_patients, total_rx_cost (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT rx.drug_name, COUNT(DISTINCT a.patient_id) AS distinct_patients, "
                f"ROUND(SUM(rx.cost_usd), 2) AS total_rx_cost\n"
                f"FROM prescriptions rx\n"
                f"JOIN appointments a ON a.appointment_id = rx.appointment_id\n"
                f"WHERE a.status = 'completed' AND rx.days_supply >= 30 "
                f"AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY rx.drug_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For lab panels recorded on completed visits between {w0} and {w1}, compute how many labs have a non-null "
                f"numeric_value and their average numeric_value (rounded to 2 decimals) per panel_name. "
                f"Columns: panel_name, measured_labs, avg_value."
            ),
            gold_sql=(
                f"SELECT l.panel_name, COUNT(l.numeric_value) AS measured_labs, "
                f"ROUND(AVG(l.numeric_value), 2) AS avg_value\n"
                f"FROM lab_results l\n"
                f"JOIN appointments a ON a.appointment_id = l.appointment_id\n"
                f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY l.panel_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every patient in patients, report their count of completed appointments and total prescription spend "
                f"between {w0} and {w1}, keeping patients without visits at 0 and 0.0. Avoid double-counting appointments when "
                f"multiple prescriptions exist. Columns: patient_id, patient_name, completed_visits, rx_spend (rounded to 2 decimals). "
                f"Sorted by rx_spend descending, patient_id ascending."
            ),
            gold_sql=(
                f"WITH rx_per_appt AS (\n"
                f"    SELECT appointment_id, SUM(cost_usd) AS appt_rx_cost\n"
                f"    FROM prescriptions\n"
                f"    GROUP BY appointment_id\n"
                f")\n"
                f"SELECT p.patient_id, p.patient_name, COUNT(a.appointment_id) AS completed_visits, "
                f"ROUND(COALESCE(SUM(r.appt_rx_cost), 0.0), 2) AS rx_spend\n"
                f"FROM patients p\n"
                f"LEFT JOIN appointments a ON a.patient_id = p.patient_id AND a.status = 'completed' "
                f"AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN rx_per_appt r ON r.appointment_id = a.appointment_id\n"
                f"GROUP BY p.patient_id, p.patient_name\n"
                f"ORDER BY rx_spend DESC, p.patient_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find patients who had NO completed appointments between {w0} and {w1}. "
                f"Columns: patient_id, patient_name, birth_year."
            ),
            gold_sql=(
                f"SELECT p.patient_id, p.patient_name, p.birth_year\n"
                f"FROM patients p\n"
                f"LEFT JOIN appointments a ON a.patient_id = p.patient_id AND a.status = 'completed' "
                f"AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE a.appointment_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each department, compute total scheduled appointments, no_show count, and no_show percentage "
                f"(rounded to 2 decimals) for visit_date between {w0} and {w1}. "
                f"Columns: department_name, total_appts, no_show_appts, no_show_pct."
            ),
            gold_sql=(
                f"SELECT d.department_name, COUNT(a.appointment_id) AS total_appts, "
                f"SUM(CASE WHEN a.status = 'no_show' THEN 1 ELSE 0 END) AS no_show_appts, "
                f"ROUND(100.0 * SUM(CASE WHEN a.status = 'no_show' THEN 1 ELSE 0 END) / NULLIF(COUNT(a.appointment_id), 0), 2) AS no_show_pct\n"
                f"FROM departments d\n"
                f"JOIN clinicians c ON c.department_id = d.department_id\n"
                f"JOIN appointments a ON a.clinician_id = c.clinician_id\n"
                f"WHERE a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY d.department_id, d.department_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For each clinician with completed appointments between {w0} and {w1}, compute total prescription cost "
                f"and total abnormal lab count across those appointments without join fan-out. "
                f"Columns: clinician_id, clinician_name, total_rx_cost (rounded to 2 decimals), abnormal_labs. "
                f"Sorted by clinician_id ascending."
            ),
            gold_sql=(
                f"WITH rx_a AS (\n"
                f"    SELECT appointment_id, SUM(cost_usd) AS rx_cost FROM prescriptions GROUP BY appointment_id\n"
                f"),\n"
                f"lab_a AS (\n"
                f"    SELECT appointment_id, SUM(CASE WHEN is_abnormal = 1 THEN 1 ELSE 0 END) AS abn_cnt "
                f"FROM lab_results GROUP BY appointment_id\n"
                f")\n"
                f"SELECT c.clinician_id, c.clinician_name, "
                f"ROUND(COALESCE(SUM(r.rx_cost), 0.0), 2) AS total_rx_cost, "
                f"COALESCE(SUM(l.abn_cnt), 0) AS abnormal_labs\n"
                f"FROM clinicians c\n"
                f"JOIN appointments a ON a.clinician_id = c.clinician_id\n"
                f"LEFT JOIN rx_a r ON r.appointment_id = a.appointment_id\n"
                f"LEFT JOIN lab_a l ON l.appointment_id = a.appointment_id\n"
                f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY c.clinician_id, c.clinician_name\n"
                f"ORDER BY c.clinician_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 1, 2, 1, 2, 1, 2, 1, 2, 1][v % 10]
        return RenderedTask(
            question=(
                f"Rank clinicians within each department by total prescription cost from completed appointments between {w0} and {w1} "
                f"using DENSE_RANK (keep ranks <= {top_k}). "
                f"Columns: department_name, clinician_id, total_rx_cost (rounded to 2 decimals), dept_rank. "
                f"Sorted by department_name ascending, dept_rank ascending, clinician_id ascending."
            ),
            gold_sql=(
                f"WITH clin_rx AS (\n"
                f"    SELECT d.department_name, c.clinician_id, ROUND(SUM(rx.cost_usd), 2) AS total_rx_cost\n"
                f"    FROM departments d\n"
                f"    JOIN clinicians c ON c.department_id = d.department_id\n"
                f"    JOIN appointments a ON a.clinician_id = c.clinician_id\n"
                f"    JOIN prescriptions rx ON rx.appointment_id = a.appointment_id\n"
                f"    WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY d.department_name, c.clinician_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT department_name, clinician_id, total_rx_cost,\n"
                f"           DENSE_RANK() OVER (PARTITION BY department_name ORDER BY total_rx_cost DESC) AS dept_rank\n"
                f"    FROM clin_rx\n"
                f")\n"
                f"SELECT department_name, clinician_id, total_rx_cost, dept_rank\n"
                f"FROM rk\n"
                f"WHERE dept_rank <= {top_k}\n"
                f"ORDER BY department_name ASC, dept_rank ASC, clinician_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For completed appointments between {w0} and {w1}, compute each patient's days since their prior completed visit "
                f"using LAG(visit_date) partitioned by patient_id (keep only visits that have a prior visit in the window). "
                f"Columns: patient_id, appointment_id, visit_date, days_since_prior (integer). "
                f"Sorted by patient_id ascending, visit_date ascending, appointment_id ascending."
            ),
            gold_sql=(
                f"WITH ordered_visits AS (\n"
                f"    SELECT patient_id, appointment_id, visit_date,\n"
                f"           LAG(visit_date) OVER (PARTITION BY patient_id ORDER BY visit_date ASC, appointment_id ASC) AS prev_date\n"
                f"    FROM appointments\n"
                f"    WHERE status = 'completed' AND visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f")\n"
                f"SELECT patient_id, appointment_id, visit_date, "
                f"CAST(julianday(visit_date) - julianday(prev_date) AS INTEGER) AS days_since_prior\n"
                f"FROM ordered_visits\n"
                f"WHERE prev_date IS NOT NULL\n"
                f"ORDER BY patient_id ASC, visit_date ASC, appointment_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each ICD code's share of all diagnoses recorded on completed appointments between {w0} and {w1}. "
                f"Columns: icd_code, diag_count, share_pct (rounded to 2 decimals). "
                f"Sorted by diag_count descending, icd_code ascending."
            ),
            gold_sql=(
                f"WITH icd_cnt AS (\n"
                f"    SELECT dg.icd_code, COUNT(dg.diagnosis_id) AS diag_count\n"
                f"    FROM diagnoses dg\n"
                f"    JOIN appointments a ON a.appointment_id = dg.appointment_id\n"
                f"    WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY dg.icd_code\n"
                f")\n"
                f"SELECT icd_code, diag_count, "
                f"ROUND(100.0 * diag_count / NULLIF(SUM(diag_count) OVER (), 0), 2) AS share_pct\n"
                f"FROM icd_cnt\n"
                f"ORDER BY diag_count DESC, icd_code ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT p.patient_id, p.patient_name, COUNT(a.appointment_id) AS visit_count\n"
            f"FROM patients p\n"
            f"LEFT JOIN appointments a ON a.patient_id = p.patient_id\n"
            f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY p.patient_id, p.patient_name\n"
            f"ORDER BY p.patient_id ASC;"
        )
        gold = (
            f"SELECT p.patient_id, p.patient_name, COUNT(a.appointment_id) AS visit_count\n"
            f"FROM patients p\n"
            f"LEFT JOIN appointments a ON a.patient_id = p.patient_id AND a.status = 'completed' "
            f"AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY p.patient_id, p.patient_name\n"
            f"ORDER BY p.patient_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so patients with zero completed visits between {w0} and {w1} stay in the output "
                f"with visit_count = 0. Columns: patient_id, patient_name, visit_count. Sorted by patient_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT a.clinician_id, ROUND(SUM(rx.cost_usd), 2) AS total_rx_cost, "
            f"COUNT(l.lab_id) AS lab_count\n"
            f"FROM appointments a\n"
            f"JOIN prescriptions rx ON rx.appointment_id = a.appointment_id\n"
            f"JOIN lab_results l ON l.appointment_id = a.appointment_id\n"
            f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.clinician_id\n"
            f"ORDER BY a.clinician_id ASC;"
        )
        gold = (
            f"WITH rx_a AS (\n"
            f"    SELECT appointment_id, SUM(cost_usd) AS rx_cost FROM prescriptions GROUP BY appointment_id\n"
            f"),\n"
            f"lab_a AS (\n"
            f"    SELECT appointment_id, COUNT(lab_id) AS lab_cnt FROM lab_results GROUP BY appointment_id\n"
            f")\n"
            f"SELECT a.clinician_id, ROUND(COALESCE(SUM(r.rx_cost), 0.0), 2) AS total_rx_cost, "
            f"COALESCE(SUM(l.lab_cnt), 0) AS lab_count\n"
            f"FROM appointments a\n"
            f"LEFT JOIN rx_a r ON r.appointment_id = a.appointment_id\n"
            f"LEFT JOIN lab_a l ON l.appointment_id = a.appointment_id\n"
            f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY a.clinician_id\n"
            f"ORDER BY a.clinician_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining prescriptions and lab_results on the same completed appointment "
                f"between {w0} and {w1} does not inflate total_rx_cost or lab_count. "
                f"Columns: clinician_id, total_rx_cost, lab_count. Sorted by clinician_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT l.panel_name, COUNT(*) AS measured_count\n"
            f"FROM lab_results l\n"
            f"JOIN appointments a ON a.appointment_id = l.appointment_id\n"
            f"WHERE a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY l.panel_name\n"
            f"ORDER BY l.panel_name ASC;"
        )
        gold = (
            f"SELECT l.panel_name, COUNT(l.numeric_value) AS measured_count\n"
            f"FROM lab_results l\n"
            f"JOIN appointments a ON a.appointment_id = l.appointment_id\n"
            f"WHERE a.status = 'completed' AND a.visit_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY l.panel_name\n"
            f"ORDER BY l.panel_name ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so measured_count excludes rows where numeric_value is NULL and limits to "
                f"completed appointments between {w0} and {w1}. Columns: panel_name, measured_count. Sorted by panel_name ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_dept_copay", "moderate", "join_having", True, "Filter to completed appointments and COALESCE NULL copay_amount.", m1),
        TaskSpec("m2_drug_patients", "moderate", "null_distinct_having", False, "Use COUNT(DISTINCT patient_id) for repeated prescriptions.", m2),
        TaskSpec("m3_panel_measured", "moderate", "filter_agg", False, "Use COUNT(numeric_value) so NULL lab values are not counted as measured.", m3),
        TaskSpec("h1_patient_rx_left", "hard", "left_join_coalesce", True, "Pre-aggregate prescriptions per appointment before LEFT JOIN from patients.", h1),
        TaskSpec("h2_no_visit_patients", "hard", "left_join_antijoin", False, "Place completed/date filters in LEFT JOIN ON and check appointment_id IS NULL.", h2),
        TaskSpec("h3_dept_noshow_rate", "hard", "conditional_agg", False, "Use 100.0 * SUM(CASE WHEN status='no_show'...) / NULLIF(COUNT(...), 0).", h3),
        TaskSpec("h4_clinician_rx_labs", "hard", "preagg_fanout", True, "Aggregate prescriptions and lab_results per appointment separately before joining.", h4),
        TaskSpec("x1_dept_clinician_rank", "extra_hard", "window_cte", True, "Sum prescription cost per clinician first, then DENSE_RANK by department.", x1),
        TaskSpec("x2_patient_visit_gap", "extra_hard", "window_lag_running", True, "Use LAG(visit_date) OVER (PARTITION BY patient_id ORDER BY visit_date, appointment_id).", x2),
        TaskSpec("x3_icd_share", "extra_hard", "share_of_total", True, "Divide each icd_code count by SUM(diag_count) OVER ().", x3),
        TaskSpec("b1_patient_left_where", "bug_repair", "bug_left_join_where", True, "Move appointment predicates from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_rx_lab_fanout", "bug_repair", "bug_fanout", True, "Aggregate prescriptions and lab_results in CTEs per appointment before joining.", b2),
        TaskSpec("b3_lab_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(l.numeric_value) and filter a.status = 'completed'.", b3),
    ]


# =============================================================================
# 4. WAREHOUSE LOGISTICS
# =============================================================================

_WAREHOUSE_DDL = """CREATE TABLE warehouses (
    warehouse_id INTEGER PRIMARY KEY,
    warehouse_code TEXT NOT NULL,
    region TEXT NOT NULL,
    capacity_pallets INTEGER NOT NULL
);

CREATE TABLE suppliers (
    supplier_id INTEGER PRIMARY KEY,
    supplier_name TEXT NOT NULL,
    country TEXT NOT NULL,
    lead_time_days INTEGER
);

CREATE TABLE skus (
    sku_id INTEGER PRIMARY KEY,
    sku_code TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    reorder_point INTEGER NOT NULL
);

CREATE TABLE inventory_lots (
    lot_id INTEGER PRIMARY KEY,
    warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id INTEGER NOT NULL REFERENCES skus(sku_id),
    received_date TEXT NOT NULL,
    qty_on_hand INTEGER NOT NULL,
    expiry_date TEXT
);

CREATE TABLE purchase_orders (
    po_id INTEGER PRIMARY KEY,
    supplier_id INTEGER NOT NULL REFERENCES suppliers(supplier_id),
    warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id INTEGER NOT NULL REFERENCES skus(sku_id),
    order_date TEXT NOT NULL,
    received_date TEXT,
    qty_ordered INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE transfers (
    transfer_id INTEGER PRIMARY KEY,
    from_warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    to_warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id INTEGER NOT NULL REFERENCES skus(sku_id),
    transfer_date TEXT NOT NULL,
    qty_moved INTEGER NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE stockouts (
    stockout_id INTEGER PRIMARY KEY,
    warehouse_id INTEGER NOT NULL REFERENCES warehouses(warehouse_id),
    sku_id INTEGER NOT NULL REFERENCES skus(sku_id),
    stockout_date TEXT NOT NULL,
    lost_units INTEGER NOT NULL
);"""


def _warehouse_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 404)
    wh_rows = [
        (1, f"WH-E{seed % 9 + 1}", "East", 1200 + rng.randint(0, 300)),
        (2, f"WH-W{seed % 9 + 1}", "West", 1400 + rng.randint(0, 300)),
        (3, f"WH-C{seed % 9 + 1}", "Central", 900 + rng.randint(0, 200)),
        (4, f"WH-S{seed % 9 + 1}", "South", 1100 + rng.randint(0, 250)),
        (5, f"WH-N{seed % 9 + 1}", "North", 800 + rng.randint(0, 150)),
    ]
    sup_rows = [
        (1, f"ApexSupply-{seed % 7}", "US", 5),
        (2, f"NordicParts-{seed % 7}", "SE", 9),
        (3, f"KantoComponents-{seed % 7}", "JP", None),
        (4, f"RheinPack-{seed % 7}", "DE", 7),
        (5, f"AndesGoods-{seed % 7}", "CL", 12),
    ]
    cats = ["Fasteners", "Motors", "Packaging", "Sensors"]
    sku_rows = []
    for sid in range(1, 13):
        sku_rows.append((sid, f"SKU-{sid:03d}-{seed % 5}", cats[(sid - 1) % 4], round(rng.uniform(4.5, 65.0), 2), rng.choice([20, 40, 60])))

    # Inventory lots: leave SKU 12 with ZERO inventory lots!
    lot_rows = []
    lid = 1
    for wh_id in range(1, 5):  # warehouse 5 has zero lots
        for sid in range(1, 12):
            if rng.random() < 0.65:
                rdate = rand_date(rng, "2024-01-05", "2025-11-15")
                exp = None if lid % 3 == 0 else add_days(rdate, rng.randint(180, 540))
                qty = 50 if (sid in (2, 3) and wh_id == 1) else rng.randint(10, 180)
                lot_rows.append((lid, wh_id, sid, rdate, qty, exp))
                lid += 1

    # Purchase orders: supplier 5 gets zero POs; multiple POs per warehouse/sku + cancelled rows
    po_rows = []
    po_id = 1
    for sup_id in range(1, 5):
        for _ in range(rng.randint(8, 12)):
            wh_id = rng.randint(1, 4)
            sid = rng.randint(1, 11)
            odate = rand_date(rng, "2024-01-10", "2025-11-25")
            st = rng.choice(["received", "received", "received", "open", "cancelled"])
            rdate = add_days(odate, rng.randint(3, 18)) if st == "received" else None
            qty = rng.randint(25, 250)
            uprice = round(sku_rows[sid - 1][3] * rng.uniform(0.9, 1.15), 2)
            po_rows.append((po_id, sup_id, wh_id, sid, odate, rdate, qty, uprice, st))
            po_id += 1

    # Transfers
    tr_rows = []
    tid = 1
    for _ in range(rng.randint(18, 26)):
        fwh = rng.randint(1, 4)
        twh = (fwh % 4) + 1
        sid = rng.randint(1, 11)
        tdate = rand_date(rng, "2024-01-15", "2025-12-10")
        st = rng.choice(["completed", "completed", "cancelled"])
        tr_rows.append((tid, fwh, twh, sid, tdate, rng.randint(10, 90), st))
        tid += 1

    # Stockouts: fan-out with purchase_orders on (warehouse_id, sku_id)
    so_rows = []
    so_id = 1
    for _ in range(rng.randint(16, 24)):
        wh_id = rng.randint(1, 4)
        sid = rng.randint(1, 10)
        sdate = rand_date(rng, "2024-01-15", "2025-12-12")
        so_rows.append((so_id, wh_id, sid, sdate, rng.randint(5, 85)))
        so_id += 1

    return join_inserts([
        make_inserts("warehouses", ["warehouse_id", "warehouse_code", "region", "capacity_pallets"], wh_rows),
        make_inserts("suppliers", ["supplier_id", "supplier_name", "country", "lead_time_days"], sup_rows),
        make_inserts("skus", ["sku_id", "sku_code", "category", "unit_cost", "reorder_point"], sku_rows),
        make_inserts("inventory_lots", ["lot_id", "warehouse_id", "sku_id", "received_date", "qty_on_hand", "expiry_date"], lot_rows),
        make_inserts("purchase_orders", ["po_id", "supplier_id", "warehouse_id", "sku_id", "order_date", "received_date", "qty_ordered", "unit_price", "status"], po_rows),
        make_inserts("transfers", ["transfer_id", "from_warehouse_id", "to_warehouse_id", "sku_id", "transfer_date", "qty_moved", "status"], tr_rows),
        make_inserts("stockouts", ["stockout_id", "warehouse_id", "sku_id", "stockout_date", "lost_units"], so_rows),
    ])


def _warehouse_tasks() -> List[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        min_po = [2, 3, 2, 3, 2, 1, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"List each supplier_name with at least {min_po} received purchase orders ordered between {w0} and {w1}. "
                f"Columns: supplier_name, received_pos, total_spend (SUM(qty_ordered * unit_price), rounded to 2 decimals). "
                f"Sorted by total_spend descending, supplier_name ascending."
            ),
            gold_sql=(
                f"SELECT s.supplier_name, COUNT(po.po_id) AS received_pos, "
                f"ROUND(SUM(po.qty_ordered * po.unit_price), 2) AS total_spend\n"
                f"FROM suppliers s\n"
                f"JOIN purchase_orders po ON po.supplier_id = s.supplier_id\n"
                f"WHERE po.status = 'received' AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY s.supplier_id, s.supplier_name\n"
                f"HAVING COUNT(po.po_id) >= {min_po}\n"
                f"ORDER BY total_spend DESC, s.supplier_name ASC;"
            ),
            variant_key=f"{w0}_{w1}_{min_po}",
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute average actual delivery lead time in days (julianday(received_date) - julianday(order_date)) "
                f"per supplier for received purchase orders ordered between {w0} and {w1} where received_date is not null. "
                f"Columns: supplier_id, supplier_name, avg_actual_days (rounded to 2 decimals)."
            ),
            gold_sql=(
                f"SELECT s.supplier_id, s.supplier_name, "
                f"ROUND(AVG(julianday(po.received_date) - julianday(po.order_date)), 2) AS avg_actual_days\n"
                f"FROM suppliers s\n"
                f"JOIN purchase_orders po ON po.supplier_id = s.supplier_id\n"
                f"WHERE po.status = 'received' AND po.received_date IS NOT NULL "
                f"AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY s.supplier_id, s.supplier_name;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For completed transfers dated between {w0} and {w1}, report distinct SKUs moved and total qty_moved "
                f"outbound from each warehouse. Columns: warehouse_code, distinct_skus, outbound_units."
            ),
            gold_sql=(
                f"SELECT w.warehouse_code, COUNT(DISTINCT t.sku_id) AS distinct_skus, SUM(t.qty_moved) AS outbound_units\n"
                f"FROM warehouses w\n"
                f"JOIN transfers t ON t.from_warehouse_id = w.warehouse_id\n"
                f"WHERE t.status = 'completed' AND t.transfer_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY w.warehouse_id, w.warehouse_code;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every warehouse, show total lost_units from stockouts between {w0} and {w1}, keeping warehouses with zero "
                f"stockouts at 0. Columns: warehouse_id, warehouse_code, total_lost_units. "
                f"Sorted by total_lost_units descending, warehouse_id ascending."
            ),
            gold_sql=(
                f"SELECT w.warehouse_id, w.warehouse_code, COALESCE(SUM(st.lost_units), 0) AS total_lost_units\n"
                f"FROM warehouses w\n"
                f"LEFT JOIN stockouts st ON st.warehouse_id = w.warehouse_id "
                f"AND st.stockout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY w.warehouse_id, w.warehouse_code\n"
                f"ORDER BY total_lost_units DESC, w.warehouse_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(HALF_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Find SKUs that had NO received purchase orders ordered between {w0} and {w1}. "
                f"Columns: sku_id, sku_code, category."
            ),
            gold_sql=(
                f"SELECT k.sku_id, k.sku_code, k.category\n"
                f"FROM skus k\n"
                f"LEFT JOIN purchase_orders po ON po.sku_id = k.sku_id AND po.status = 'received' "
                f"AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"WHERE po.po_id IS NULL;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"By SKU category, compute total purchase orders, cancelled purchase orders, and cancellation rate percentage "
                f"(rounded to 2 decimals) for order_date between {w0} and {w1}. "
                f"Columns: category, total_pos, cancelled_pos, cancel_rate_pct."
            ),
            gold_sql=(
                f"SELECT k.category, COUNT(po.po_id) AS total_pos, "
                f"SUM(CASE WHEN po.status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_pos, "
                f"ROUND(100.0 * SUM(CASE WHEN po.status = 'cancelled' THEN 1 ELSE 0 END) / NULLIF(COUNT(po.po_id), 0), 2) AS cancel_rate_pct\n"
                f"FROM skus k\n"
                f"JOIN purchase_orders po ON po.sku_id = k.sku_id\n"
                f"WHERE po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY k.category;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=False,
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every warehouse, compute total received PO quantity (order_date in {w0}..{w1}) and total stockout lost_units "
                f"(stockout_date in {w0}..{w1}) without fan-out between purchase_orders and stockouts. "
                f"Columns: warehouse_id, warehouse_code, received_qty, lost_units. Sorted by warehouse_id ascending."
            ),
            gold_sql=(
                f"WITH po_w AS (\n"
                f"    SELECT warehouse_id, SUM(qty_ordered) AS recv_qty\n"
                f"    FROM purchase_orders\n"
                f"    WHERE status = 'received' AND order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY warehouse_id\n"
                f"),\n"
                f"so_w AS (\n"
                f"    SELECT warehouse_id, SUM(lost_units) AS lost_qty\n"
                f"    FROM stockouts\n"
                f"    WHERE stockout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY warehouse_id\n"
                f")\n"
                f"SELECT w.warehouse_id, w.warehouse_code, "
                f"COALESCE(p.recv_qty, 0) AS received_qty, COALESCE(s.lost_qty, 0) AS lost_units\n"
                f"FROM warehouses w\n"
                f"LEFT JOIN po_w p ON p.warehouse_id = w.warehouse_id\n"
                f"LEFT JOIN so_w s ON s.warehouse_id = w.warehouse_id\n"
                f"ORDER BY w.warehouse_id ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        top_k = [2, 3, 2, 3, 2, 3, 2, 3, 2, 3][v % 10]
        return RenderedTask(
            question=(
                f"Rank SKUs within each category by total received PO spend (qty_ordered * unit_price) ordered between {w0} and {w1} "
                f"using DENSE_RANK; keep ranks <= {top_k}. "
                f"Columns: category, sku_id, po_spend (rounded to 2 decimals), cat_rank. "
                f"Sorted by category ascending, cat_rank ascending, sku_id ascending."
            ),
            gold_sql=(
                f"WITH sku_spend AS (\n"
                f"    SELECT k.category, k.sku_id, ROUND(SUM(po.qty_ordered * po.unit_price), 2) AS po_spend\n"
                f"    FROM skus k\n"
                f"    JOIN purchase_orders po ON po.sku_id = k.sku_id\n"
                f"    WHERE po.status = 'received' AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY k.category, k.sku_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT category, sku_id, po_spend,\n"
                f"           DENSE_RANK() OVER (PARTITION BY category ORDER BY po_spend DESC) AS cat_rank\n"
                f"    FROM sku_spend\n"
                f")\n"
                f"SELECT category, sku_id, po_spend, cat_rank\n"
                f"FROM rk\n"
                f"WHERE cat_rank <= {top_k}\n"
                f"ORDER BY category ASC, cat_rank ASC, sku_id ASC;"
            ),
            variant_key=f"{w0}_{w1}_k{top_k}",
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute monthly stockout lost_units between {w0} and {w1} along with cumulative lost_units across months. "
                f"Columns: stockout_month, monthly_lost, cumulative_lost. Sorted by stockout_month ascending."
            ),
            gold_sql=(
                f"WITH ms AS (\n"
                f"    SELECT substr(stockout_date, 1, 7) AS stockout_month, SUM(lost_units) AS monthly_lost\n"
                f"    FROM stockouts\n"
                f"    WHERE stockout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(stockout_date, 1, 7)\n"
                f")\n"
                f"SELECT stockout_month, monthly_lost,\n"
                f"       SUM(monthly_lost) OVER (ORDER BY stockout_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_lost\n"
                f"FROM ms\n"
                f"ORDER BY stockout_month ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Compute each warehouse's share of total received PO units ordered between {w0} and {w1}. "
                f"Columns: warehouse_code, recv_units, share_pct (rounded to 2 decimals). "
                f"Sorted by recv_units descending, warehouse_code ascending."
            ),
            gold_sql=(
                f"WITH wr AS (\n"
                f"    SELECT w.warehouse_code, SUM(po.qty_ordered) AS recv_units\n"
                f"    FROM warehouses w\n"
                f"    JOIN purchase_orders po ON po.warehouse_id = w.warehouse_id\n"
                f"    WHERE po.status = 'received' AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY w.warehouse_id, w.warehouse_code\n"
                f")\n"
                f"SELECT warehouse_code, recv_units, "
                f"ROUND(100.0 * recv_units / NULLIF(SUM(recv_units) OVER (), 0), 2) AS share_pct\n"
                f"FROM wr\n"
                f"ORDER BY recv_units DESC, warehouse_code ASC;"
            ),
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT s.supplier_id, s.supplier_name, COUNT(po.po_id) AS po_count\n"
            f"FROM suppliers s\n"
            f"LEFT JOIN purchase_orders po ON po.supplier_id = s.supplier_id\n"
            f"WHERE po.status = 'received' AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.supplier_id, s.supplier_name\n"
            f"ORDER BY s.supplier_id ASC;"
        )
        gold = (
            f"SELECT s.supplier_id, s.supplier_name, COUNT(po.po_id) AS po_count\n"
            f"FROM suppliers s\n"
            f"LEFT JOIN purchase_orders po ON po.supplier_id = s.supplier_id AND po.status = 'received' "
            f"AND po.order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY s.supplier_id, s.supplier_name\n"
            f"ORDER BY s.supplier_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so suppliers with zero received POs between {w0} and {w1} still appear with po_count = 0. "
                f"Columns: supplier_id, supplier_name, po_count. Sorted by supplier_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT w.warehouse_id, SUM(po.qty_ordered) AS recv_qty, SUM(st.lost_units) AS lost_qty\n"
            f"FROM warehouses w\n"
            f"JOIN purchase_orders po ON po.warehouse_id = w.warehouse_id\n"
            f"JOIN stockouts st ON st.warehouse_id = w.warehouse_id\n"
            f"WHERE po.status = 'received' AND po.order_date BETWEEN '{w0}' AND '{w1}' "
            f"AND st.stockout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.warehouse_id\n"
            f"ORDER BY w.warehouse_id ASC;"
        )
        gold = (
            f"WITH po_w AS (\n"
            f"    SELECT warehouse_id, SUM(qty_ordered) AS recv_qty\n"
            f"    FROM purchase_orders\n"
            f"    WHERE status = 'received' AND order_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY warehouse_id\n"
            f"),\n"
            f"so_w AS (\n"
            f"    SELECT warehouse_id, SUM(lost_units) AS lost_qty\n"
            f"    FROM stockouts\n"
            f"    WHERE stockout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"    GROUP BY warehouse_id\n"
            f")\n"
            f"SELECT po_w.warehouse_id, po_w.recv_qty, so_w.lost_qty\n"
            f"FROM po_w\n"
            f"JOIN so_w ON so_w.warehouse_id = po_w.warehouse_id\n"
            f"ORDER BY po_w.warehouse_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so joining purchase_orders and stockouts per warehouse in {w0}..{w1} does not create "
                f"Cartesian fan-out inflating recv_qty and lost_qty. Columns: warehouse_id, recv_qty, lost_qty. Sorted by warehouse_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(DATE_WINDOWS, v)
        buggy = (
            f"SELECT w.warehouse_code, COUNT(*) AS perishable_lots, SUM(l.qty_on_hand) AS total_qty\n"
            f"FROM warehouses w\n"
            f"JOIN inventory_lots l ON l.warehouse_id = w.warehouse_id\n"
            f"WHERE l.received_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.warehouse_code\n"
            f"ORDER BY w.warehouse_code ASC;"
        )
        gold = (
            f"SELECT w.warehouse_code, COUNT(l.expiry_date) AS perishable_lots, SUM(l.qty_on_hand) AS total_qty\n"
            f"FROM warehouses w\n"
            f"JOIN inventory_lots l ON l.warehouse_id = w.warehouse_id\n"
            f"WHERE l.received_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY w.warehouse_code\n"
            f"ORDER BY w.warehouse_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Repair the SQL query so perishable_lots counts only lots with a non-null expiry_date received between {w0} and {w1}. "
                f"Columns: warehouse_code, perishable_lots, total_qty. Sorted by warehouse_code ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            variant_key=f"{w0}_{w1}",
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_supplier_spend", "moderate", "join_having", True, "Filter po.status = 'received' and multiply qty_ordered * unit_price.", m1),
        TaskSpec("m2_supplier_lead_time", "moderate", "date_arithmetic", False, "Use julianday(received_date) - julianday(order_date) on non-null received_date.", m2),
        TaskSpec("m3_outbound_transfers", "moderate", "null_distinct_having", False, "Filter completed transfers and use COUNT(DISTINCT sku_id).", m3),
        TaskSpec("h1_warehouse_stockouts", "hard", "left_join_coalesce", True, "Keep warehouses with zero stockouts via LEFT JOIN and COALESCE.", h1),
        TaskSpec("h2_skus_no_received_po", "hard", "left_join_antijoin", False, "LEFT JOIN filtered received POs and check po_id IS NULL.", h2),
        TaskSpec("h3_category_cancel_rate", "hard", "conditional_agg", False, "Compute 100.0 * cancelled_pos / NULLIF(total_pos, 0).", h3),
        TaskSpec("h4_warehouse_recv_vs_lost", "hard", "preagg_fanout", True, "Pre-aggregate purchase_orders and stockouts per warehouse in CTEs.", h4),
        TaskSpec("x1_category_sku_rank", "extra_hard", "window_cte", True, "Aggregate spend per SKU first, then apply DENSE_RANK() by category.", x1),
        TaskSpec("x2_monthly_stockouts_cum", "extra_hard", "window_lag_running", True, "Group stockouts by YYYY-MM then compute cumulative SUM window.", x2),
        TaskSpec("x3_warehouse_recv_share", "extra_hard", "share_of_total", True, "Divide warehouse recv_units by SUM(recv_units) OVER ().", x3),
        TaskSpec("b1_supplier_left_where", "bug_repair", "bug_left_join_where", True, "Move PO filters from WHERE into LEFT JOIN ON.", b1),
        TaskSpec("b2_po_stockout_fanout", "bug_repair", "bug_fanout", True, "Aggregate purchase_orders and stockouts separately before joining on warehouse_id.", b2),
        TaskSpec("b3_expiry_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(l.expiry_date) instead of COUNT(*).", b3),
    ]


TRAIN_DOMAINS_A = [
    DomainSchema(
        domain="saas_billing",
        split="train",
        description="B2B SaaS subscriptions, invoicing, payments, coupons, and product usage telemetry.",
        tables=("accounts", "plans", "coupons", "subscriptions", "invoices", "payments", "usage_events"),
        ddl=_SAAS_DDL,
        generate_inserts=_saas_inserts,
        tasks=tuple(_saas_tasks()),
    ),
    DomainSchema(
        domain="ecommerce_ops",
        split="train",
        description="Online retail catalog, customer orders, line items, split shipments, and returns.",
        tables=("customers", "categories", "products", "orders", "order_items", "shipments", "returns"),
        ddl=_ECOM_DDL,
        generate_inserts=_ecom_inserts,
        tasks=tuple(_ecom_tasks()),
    ),
    DomainSchema(
        domain="clinical_visits",
        split="train",
        description="Outpatient clinic appointments, diagnoses, prescriptions, and lab panel results.",
        tables=("departments", "clinicians", "patients", "appointments", "diagnoses", "prescriptions", "lab_results"),
        ddl=_CLINICAL_DDL,
        generate_inserts=_clinical_inserts,
        tasks=tuple(_clinical_tasks()),
    ),
    DomainSchema(
        domain="warehouse_logistics",
        split="train",
        description="Multi-warehouse inventory lots, supplier purchase orders, transfers, and stockouts.",
        tables=("warehouses", "suppliers", "skus", "inventory_lots", "purchase_orders", "transfers", "stockouts"),
        ddl=_WAREHOUSE_DDL,
        generate_inserts=_warehouse_inserts,
        tasks=tuple(_warehouse_tasks()),
    ),
]
