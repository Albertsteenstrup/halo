"""Fresh DualDB-SQL domains public_library and wildlife_survey, kept out of TRAIN_DOMAINS and EVAL_DOMAINS.

They use the 13-task mix of the other domains with their own schemas, questions, SQL and date windows.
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

# Date strings that no training or held-out question uses, so a date range never repeats a seen 8-word shingle.
FRESH_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-03-10", "2025-01-20"),
    ("2024-09-05", "2025-08-25"),
    ("2024-01-15", "2024-12-15"),
    ("2025-01-10", "2025-11-20"),
)

FRESH_SHORT_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-04-12", "2024-09-18"),
    ("2025-02-03", "2025-07-09"),
    ("2024-10-14", "2025-03-22"),
    ("2025-05-06", "2025-10-27"),
)


# =============================================================================
# PUBLIC LIBRARY
# =============================================================================

_LIBRARY_DDL = """CREATE TABLE library_branches (
    branch_id INTEGER PRIMARY KEY,
    branch_code TEXT NOT NULL,
    district TEXT NOT NULL,
    weekly_open_hours INTEGER NOT NULL
);

CREATE TABLE patrons (
    patron_id INTEGER PRIMARY KEY,
    home_branch_id INTEGER NOT NULL REFERENCES library_branches(branch_id),
    card_number TEXT NOT NULL,
    patron_type TEXT NOT NULL,
    registered_date TEXT NOT NULL
);

CREATE TABLE titles (
    title_id INTEGER PRIMARY KEY,
    isbn13 TEXT NOT NULL,
    title_name TEXT NOT NULL,
    genre TEXT NOT NULL,
    publication_year INTEGER NOT NULL
);

CREATE TABLE copies (
    copy_id INTEGER PRIMARY KEY,
    title_id INTEGER NOT NULL REFERENCES titles(title_id),
    branch_id INTEGER NOT NULL REFERENCES library_branches(branch_id),
    barcode TEXT NOT NULL,
    purchase_price REAL NOT NULL
);

CREATE TABLE checkouts (
    checkout_id INTEGER PRIMARY KEY,
    copy_id INTEGER NOT NULL REFERENCES copies(copy_id),
    patron_id INTEGER NOT NULL REFERENCES patrons(patron_id),
    checkout_date TEXT NOT NULL,
    due_date TEXT NOT NULL,
    returned_date TEXT,
    renewal_count INTEGER NOT NULL,
    loan_state TEXT NOT NULL
);

CREATE TABLE holds (
    hold_id INTEGER PRIMARY KEY,
    title_id INTEGER NOT NULL REFERENCES titles(title_id),
    patron_id INTEGER NOT NULL REFERENCES patrons(patron_id),
    pickup_branch_id INTEGER NOT NULL REFERENCES library_branches(branch_id),
    requested_date TEXT NOT NULL,
    ready_date TEXT,
    hold_state TEXT NOT NULL
);

CREATE TABLE overdue_fines (
    fine_id INTEGER PRIMARY KEY,
    checkout_id INTEGER NOT NULL REFERENCES checkouts(checkout_id),
    assessed_date TEXT NOT NULL,
    fine_amount REAL NOT NULL,
    settled_date TEXT
);"""

_TITLE_NAMES = (
    "The Salt Road", "Lanterns of Vell", "Quiet Harbour", "A Thread of Ash", "Moss and Iron",
    "The Glass Orchard", "Counting Tides", "North of Silence", "The Clockmaker's Map", "Small Fires",
    "Paper Comets", "The Last Ferry", "Winter Ledger", "Ravens at Noon", "Hollow Bell",
)
_GENRES = ("fiction", "mystery", "science", "history", "children")


def _library_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 2101)
    branch_rows = [
        (1, f"LB-HS{seed % 6}", "Harborside", 52),
        (2, f"LB-HN{seed % 6}", "Harborside", 40),
        (3, f"LB-UP{seed % 6}", "Uptown", 60),
        (4, f"LB-RB{seed % 6}", "Riverbend", 36),
        (5, f"LB-MF{seed % 6}", "Meadowfield", 24),
    ]
    # Patrons 15 and 16 never borrow and never place a hold.
    patron_rows = [
        (pid, (pid - 1) % 5 + 1, f"LC-{seed % 11}-{pid:04d}", ("adult", "junior", "senior")[pid % 3],
         rand_date(rng, "2018-01-01", "2023-12-31"))
        for pid in range(1, 17)
    ]
    title_rows = [
        (tid, f"978{seed % 7}{tid:09d}", _TITLE_NAMES[tid - 1], _GENRES[(tid - 1) % 5], rng.randint(1975, 2024))
        for tid in range(1, 16)
    ]
    copy_rows = []
    for tid in range(1, 16):
        for _ in range(rng.randint(2, 3)):
            cpid = len(copy_rows) + 1
            copy_rows.append((cpid, tid, rng.randint(1, 4), f"BC{seed % 9}{cpid:05d}", round(rng.uniform(8.5, 46.0), 2)))
    lending_copies = len(copy_rows)
    # Meadowfield (branch 5) closed on 2024-01-14, before every question's date range: its two copies were last
    # borrowed then, so a branch-level LEFT JOIN meets its checkouts but never counts one. It is never a pickup branch.
    for _ in range(2):
        cpid = len(copy_rows) + 1
        copy_rows.append((cpid, rng.randint(1, 15), 5, f"BC{seed % 9}{cpid:05d}", round(rng.uniform(8.5, 46.0), 2)))

    checkout_rows = []
    fine_rows = []

    def add_fine(checkout_id: int, assessed: str, amount: float) -> None:
        fid = len(fine_rows) + 1
        settled = None if fid % 3 == 0 else add_days(assessed, rng.randint(0, 30))
        fine_rows.append((fid, checkout_id, assessed, round(amount, 2), settled))

    def add_checkout(copy_id: int, patron_id: int, cdate: str) -> None:
        coid = len(checkout_rows) + 1
        due = add_days(cdate, 21)
        kept_days = rng.randint(4, 38)
        if rng.random() < 0.12:
            state = "lost"
        elif cdate >= "2025-10-15":
            state = "on_loan"
        else:
            state = "returned"
        returned = add_days(cdate, kept_days) if state == "returned" else None
        checkout_rows.append((coid, copy_id, patron_id, cdate, due, returned, rng.randint(0, 3), state))
        if returned is not None and kept_days > 21:
            add_fine(coid, returned, 0.35 * (kept_days - 21))
        if state == "lost":
            # A lost copy draws an overdue fine and a later replacement charge on the same checkout.
            add_fine(coid, add_days(due, 28), rng.uniform(4.0, 12.0))
            add_fine(coid, add_days(due, 42), rng.uniform(18.0, 45.0))

    for pid in range(1, 15):
        for _ in range(rng.randint(5, 8)):
            add_checkout(rng.randint(1, lending_copies), pid, rand_date(rng, "2024-01-05", "2025-12-05"))
    for cpid in range(lending_copies + 1, len(copy_rows) + 1):
        add_checkout(cpid, rng.randint(1, 14), rand_date(rng, "2024-01-05", "2024-01-14"))

    hold_rows = []
    for pid in range(1, 15):
        for _ in range(rng.randint(2, 4)):
            rdate = rand_date(rng, "2024-01-05", "2025-12-05")
            state = rng.choice(["collected", "collected", "waiting", "expired"])
            ready = None if state == "waiting" else add_days(rdate, rng.randint(1, 24))
            hold_rows.append((len(hold_rows) + 1, rng.randint(1, 15), pid, rng.randint(1, 4), rdate, ready, state))

    return join_inserts([
        make_inserts("library_branches", ["branch_id", "branch_code", "district", "weekly_open_hours"], branch_rows),
        make_inserts("patrons", ["patron_id", "home_branch_id", "card_number", "patron_type", "registered_date"], patron_rows),
        make_inserts("titles", ["title_id", "isbn13", "title_name", "genre", "publication_year"], title_rows),
        make_inserts("copies", ["copy_id", "title_id", "branch_id", "barcode", "purchase_price"], copy_rows),
        make_inserts("checkouts", ["checkout_id", "copy_id", "patron_id", "checkout_date", "due_date", "returned_date", "renewal_count", "loan_state"], checkout_rows),
        make_inserts("holds", ["hold_id", "title_id", "patron_id", "pickup_branch_id", "requested_date", "ready_date", "hold_state"], hold_rows),
        make_inserts("overdue_fines", ["fine_id", "checkout_id", "assessed_date", "fine_amount", "settled_date"], fine_rows),
    ])


def _library_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        min_loans = pick_variant((5, 7, 6, 7), v)
        return RenderedTask(
            question=(
                f"Which genres had at least {min_loans} checkouts with a checkout_date in {w0} to {w1} inclusive, leaving "
                f"out checkouts whose loan_state is 'lost'? Columns, left to right: genre, checkout_count, total_renewals "
                f"(sum of renewal_count). Largest total_renewals first, genre alphabetically on a tie."
            ),
            gold_sql=(
                f"SELECT t.genre, COUNT(c.checkout_id) AS checkout_count, SUM(c.renewal_count) AS total_renewals\n"
                f"FROM titles t\n"
                f"JOIN copies cp ON cp.title_id = t.title_id\n"
                f"JOIN checkouts c ON c.copy_id = cp.copy_id\n"
                f"WHERE c.loan_state != 'lost' AND c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY t.genre\n"
                f"HAVING COUNT(c.checkout_id) >= {min_loans}\n"
                f"ORDER BY total_renewals DESC, t.genre ASC;"
            ),
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Look at checkouts with loan_state 'returned' and a checkout_date in {w0} to {w1} inclusive. For each "
                f"patron_type give returned_loans (how many), avg_loan_days (mean of julianday(returned_date) minus "
                f"julianday(checkout_date)) and avg_days_late (mean of julianday(returned_date) minus julianday(due_date), "
                f"where a copy returned on or before its due_date counts as 0). Round both means to 2 decimal places. "
                f"Columns, left to right: patron_type, returned_loans, avg_loan_days, avg_days_late."
            ),
            gold_sql=(
                f"SELECT p.patron_type, COUNT(c.checkout_id) AS returned_loans,\n"
                f"       ROUND(AVG(julianday(c.returned_date) - julianday(c.checkout_date)), 2) AS avg_loan_days,\n"
                f"       ROUND(AVG(MAX(julianday(c.returned_date) - julianday(c.due_date), 0)), 2) AS avg_days_late\n"
                f"FROM patrons p\n"
                f"JOIN checkouts c ON c.patron_id = p.patron_id\n"
                f"WHERE c.loan_state = 'returned' AND c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY p.patron_type;"
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Summarise overdue_fines whose assessed_date is in {w0} to {w1} inclusive by the patron_type of the "
                f"borrower behind each fine: fine_count, settled_fines (fines that have a settled_date) and total_fined "
                f"(sum of fine_amount rounded to 2 decimal places). "
                f"Columns, left to right: patron_type, fine_count, settled_fines, total_fined."
            ),
            gold_sql=(
                f"SELECT p.patron_type, COUNT(f.fine_id) AS fine_count, COUNT(f.settled_date) AS settled_fines,\n"
                f"       ROUND(SUM(f.fine_amount), 2) AS total_fined\n"
                f"FROM overdue_fines f\n"
                f"JOIN checkouts c ON c.checkout_id = f.checkout_id\n"
                f"JOIN patrons p ON p.patron_id = c.patron_id\n"
                f"WHERE f.assessed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY p.patron_type;"
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Show every patron with fines_total, the fine_amount summed over overdue_fines with an assessed_date in "
                f"{w0} to {w1} inclusive on that patron's checkouts, rounded to 2 decimal places; a patron with no such "
                f"fine shows 0. "
                f"Columns, left to right: patron_id, card_number, fines_total. Order by the rounded fines_total, "
                f"highest first, then lower patron_id first."
            ),
            gold_sql=(
                f"SELECT p.patron_id, p.card_number, ROUND(COALESCE(SUM(f.fine_amount), 0), 2) AS fines_total\n"
                f"FROM patrons p\n"
                f"LEFT JOIN checkouts c ON c.patron_id = p.patron_id\n"
                f"LEFT JOIN overdue_fines f ON f.checkout_id = c.checkout_id AND f.assessed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY p.patron_id, p.card_number\n"
                f"ORDER BY fines_total DESC, p.patron_id ASC;"
            ),
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(FRESH_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Which patrons borrowed nothing in {s0} to {s1} inclusive, meaning they have no checkout of any "
                f"loan_state with a checkout_date in that range? Columns, left to right: patron_id, card_number, patron_type."
            ),
            gold_sql=(
                f"SELECT p.patron_id, p.card_number, p.patron_type\n"
                f"FROM patrons p\n"
                f"LEFT JOIN checkouts c ON c.patron_id = p.patron_id AND c.checkout_date BETWEEN '{s0}' AND '{s1}'\n"
                f"WHERE c.checkout_id IS NULL;"
            ),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For holds with a requested_date in {w0} to {w1} inclusive, give per pickup branch that has such holds: total_holds, expired_holds "
                f"(hold_state 'expired') and expired_pct, which is 100 times expired_holds over total_holds rounded to "
                f"2 decimal places. Columns, left to right: branch_code, total_holds, expired_holds, expired_pct."
            ),
            gold_sql=(
                f"SELECT b.branch_code, COUNT(h.hold_id) AS total_holds,\n"
                f"       SUM(CASE WHEN h.hold_state = 'expired' THEN 1 ELSE 0 END) AS expired_holds,\n"
                f"       ROUND(100.0 * SUM(CASE WHEN h.hold_state = 'expired' THEN 1 ELSE 0 END) / COUNT(h.hold_id), 2) AS expired_pct\n"
                f"FROM library_branches b\n"
                f"JOIN holds h ON h.pickup_branch_id = b.branch_id\n"
                f"WHERE h.requested_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY b.branch_id, b.branch_code;"
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every library branch, take the patrons whose home_branch_id is that branch and give "
                f"total_renewals (renewal_count summed over their checkouts with a checkout_date in {w0} to {w1} "
                f"inclusive) and collected_holds (their holds with hold_state 'collected' and a requested_date in the "
                f"same range). Count each "
                f"checkout and each hold once, and show 0 where a branch has none. "
                f"Columns, left to right: branch_code, total_renewals, collected_holds. Order by branch_code A to Z."
            ),
            gold_sql=(
                f"WITH co AS (\n"
                f"    SELECT p.home_branch_id AS branch_id, SUM(c.renewal_count) AS renewals\n"
                f"    FROM patrons p\n"
                f"    JOIN checkouts c ON c.patron_id = p.patron_id\n"
                f"    WHERE c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY p.home_branch_id\n"
                f"),\n"
                f"ho AS (\n"
                f"    SELECT p.home_branch_id AS branch_id, COUNT(h.hold_id) AS collected\n"
                f"    FROM patrons p\n"
                f"    JOIN holds h ON h.patron_id = p.patron_id\n"
                f"    WHERE h.hold_state = 'collected' AND h.requested_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY p.home_branch_id\n"
                f")\n"
                f"SELECT b.branch_code, COALESCE(co.renewals, 0) AS total_renewals, COALESCE(ho.collected, 0) AS collected_holds\n"
                f"FROM library_branches b\n"
                f"LEFT JOIN co ON co.branch_id = b.branch_id\n"
                f"LEFT JOIN ho ON ho.branch_id = b.branch_id\n"
                f"ORDER BY b.branch_code ASC;"
            ),
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        top_k = pick_variant((1, 2, 1, 2), v)
        return RenderedTask(
            question=(
                f"Inside each genre, rank titles by how many checkouts (any loan_state) they had with a checkout_date in "
                f"{w0} to {w1} inclusive, using DENSE_RANK with the most checkouts as rank 1. Only titles with at least "
                f"one such checkout take part; keep genre_rank <= {top_k}. Columns, left to right: genre, title_id, "
                f"checkout_count, genre_rank. Order by genre, then genre_rank, then title_id, each ascending."
            ),
            gold_sql=(
                f"WITH tc AS (\n"
                f"    SELECT t.genre, t.title_id, COUNT(c.checkout_id) AS checkout_count\n"
                f"    FROM titles t\n"
                f"    JOIN copies cp ON cp.title_id = t.title_id\n"
                f"    JOIN checkouts c ON c.copy_id = cp.copy_id\n"
                f"    WHERE c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY t.genre, t.title_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT genre, title_id, checkout_count,\n"
                f"           DENSE_RANK() OVER (PARTITION BY genre ORDER BY checkout_count DESC) AS genre_rank\n"
                f"    FROM tc\n"
                f")\n"
                f"SELECT genre, title_id, checkout_count, genre_rank\n"
                f"FROM rk\n"
                f"WHERE genre_rank <= {top_k}\n"
                f"ORDER BY genre ASC, genre_rank ASC, title_id ASC;"
            ),
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Count checkouts of any loan_state per checkout month (YYYY-MM of checkout_date) for checkout_date in "
                f"{w0} to {w1} inclusive. Beside each month that has checkouts, give the count of the month listed just "
                f"before it (LAG, NULL on the first row) and a running total from the first month on. "
                f"Columns, left to right: checkout_month, monthly_checkouts, prev_month_checkouts, running_checkouts. "
                f"Earliest month first."
            ),
            gold_sql=(
                f"WITH mc AS (\n"
                f"    SELECT substr(checkout_date, 1, 7) AS checkout_month, COUNT(*) AS monthly_checkouts\n"
                f"    FROM checkouts\n"
                f"    WHERE checkout_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(checkout_date, 1, 7)\n"
                f")\n"
                f"SELECT checkout_month, monthly_checkouts,\n"
                f"       LAG(monthly_checkouts) OVER (ORDER BY checkout_month) AS prev_month_checkouts,\n"
                f"       SUM(monthly_checkouts) OVER (ORDER BY checkout_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_checkouts\n"
                f"FROM mc\n"
                f"ORDER BY checkout_month ASC;"
            ),
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Split the fine_amount of overdue_fines with an assessed_date in {w0} to {w1} inclusive by district, "
                f"crediting each fine "
                f"to the district of the branch that owns the borrowed copy (copies.branch_id). Columns, left to right: "
                f"district, district_fines (rounded to 2 decimal places), fine_share_pct (that district's percent of the "
                f"total across districts, rounded to 2 decimal places). Highest district_fines first, then district A to Z."
            ),
            gold_sql=(
                f"WITH df AS (\n"
                f"    SELECT b.district, SUM(f.fine_amount) AS raw_fines\n"
                f"    FROM overdue_fines f\n"
                f"    JOIN checkouts c ON c.checkout_id = f.checkout_id\n"
                f"    JOIN copies cp ON cp.copy_id = c.copy_id\n"
                f"    JOIN library_branches b ON b.branch_id = cp.branch_id\n"
                f"    WHERE f.assessed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY b.district\n"
                f")\n"
                f"SELECT district, ROUND(raw_fines, 2) AS district_fines,\n"
                f"       ROUND(100.0 * raw_fines / SUM(raw_fines) OVER (), 2) AS fine_share_pct\n"
                f"FROM df\n"
                f"ORDER BY district_fines DESC, district ASC;"
            ),
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT b.branch_id, b.branch_code, COUNT(c.checkout_id) AS loans_in_range\n"
            f"FROM library_branches b\n"
            f"LEFT JOIN copies cp ON cp.branch_id = b.branch_id\n"
            f"LEFT JOIN checkouts c ON c.copy_id = cp.copy_id\n"
            f"WHERE c.loan_state != 'lost' AND c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_id, b.branch_code\n"
            f"ORDER BY b.branch_id ASC;"
        )
        gold = (
            f"SELECT b.branch_id, b.branch_code, COUNT(c.checkout_id) AS loans_in_range\n"
            f"FROM library_branches b\n"
            f"LEFT JOIN copies cp ON cp.branch_id = b.branch_id\n"
            f"LEFT JOIN checkouts c ON c.copy_id = cp.copy_id AND c.loan_state != 'lost' "
            f"AND c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_id, b.branch_code\n"
            f"ORDER BY b.branch_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below. It must list every library branch with loans_in_range, the number of checkouts "
                f"of that branch's copies with a checkout_date in {w0} to {w1} inclusive and a loan_state other than "
                f"'lost', and a branch "
                f"without any must still show 0. Columns, left to right: branch_id, branch_code, loans_in_range. "
                f"Order by branch_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT b.branch_code, SUM(c.renewal_count) AS total_renewals,\n"
            f"       ROUND(COALESCE(SUM(f.fine_amount), 0), 2) AS total_fines\n"
            f"FROM library_branches b\n"
            f"JOIN copies cp ON cp.branch_id = b.branch_id\n"
            f"JOIN checkouts c ON c.copy_id = cp.copy_id\n"
            f"LEFT JOIN overdue_fines f ON f.checkout_id = c.checkout_id\n"
            f"WHERE c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_id, b.branch_code\n"
            f"ORDER BY b.branch_code ASC;"
        )
        gold = (
            f"WITH fc AS (\n"
            f"    SELECT checkout_id, SUM(fine_amount) AS fine_sum FROM overdue_fines GROUP BY checkout_id\n"
            f")\n"
            f"SELECT b.branch_code, SUM(c.renewal_count) AS total_renewals,\n"
            f"       ROUND(COALESCE(SUM(fc.fine_sum), 0), 2) AS total_fines\n"
            f"FROM library_branches b\n"
            f"JOIN copies cp ON cp.branch_id = b.branch_id\n"
            f"JOIN checkouts c ON c.copy_id = cp.copy_id\n"
            f"LEFT JOIN fc ON fc.checkout_id = c.checkout_id\n"
            f"WHERE c.checkout_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_id, b.branch_code\n"
            f"ORDER BY b.branch_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below. For each branch with checkouts of its copies with a checkout_date in {w0} to {w1} "
                f"inclusive, "
                f"total_renewals must add up renewal_count once per checkout, even when a checkout carries several "
                f"overdue_fines, and total_fines must add up all fine_amount on those checkouts (2 decimal places, 0 when "
                f"there is none). Columns, left to right: branch_code, total_renewals, total_fines. Order by branch_code A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT b.branch_code, COUNT(*) AS ready_holds\n"
            f"FROM library_branches b\n"
            f"JOIN holds h ON h.pickup_branch_id = b.branch_id\n"
            f"WHERE h.requested_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_code\n"
            f"ORDER BY b.branch_code ASC;"
        )
        gold = (
            f"SELECT b.branch_code, COUNT(h.ready_date) AS ready_holds\n"
            f"FROM library_branches b\n"
            f"JOIN holds h ON h.pickup_branch_id = b.branch_id\n"
            f"WHERE h.requested_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY b.branch_code\n"
            f"ORDER BY b.branch_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below so that, per pickup branch, ready_holds counts only the holds with a requested_date "
                f"in {w0} to {w1} inclusive that have a ready_date; a hold still waiting has none. "
                f"Columns, left to right: branch_code, ready_holds. Order by branch_code A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_genre_renewals", "moderate", "join_having", True, "Drop lost checkouts before grouping by genre; filter groups with HAVING.", m1),
        TaskSpec("m2_patron_loan_days", "moderate", "date_arithmetic", False, "Use julianday differences and clamp early returns to 0 with MAX(..., 0).", m2),
        TaskSpec("m3_fines_settled", "moderate", "filter_agg", False, "COUNT(f.settled_date) skips unsettled fines.", m3),
        TaskSpec("h1_patron_fines_left", "hard", "left_join_coalesce", True, "Keep the fine date filter in the LEFT JOIN ON clause and COALESCE the sum.", h1),
        TaskSpec("h2_idle_patrons", "hard", "left_join_antijoin", False, "Anti-join patrons against checkouts with the date range in ON.", h2),
        TaskSpec("h3_branch_expired_pct", "hard", "conditional_agg", False, "Compute 100.0 * expired_holds / total_holds.", h3),
        TaskSpec("h4_home_branch_renewals_holds", "hard", "preagg_fanout", True, "Aggregate checkouts and holds per home branch separately, then LEFT JOIN.", h4),
        TaskSpec("x1_genre_title_rank", "extra_hard", "window_cte", True, "Count checkouts per title first, then DENSE_RANK within genre.", x1),
        TaskSpec("x2_monthly_checkouts_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM, then LAG and a running SUM over the months.", x2),
        TaskSpec("x3_district_fine_share", "extra_hard", "share_of_total", True, "Credit fines through the copy's branch; divide by SUM() OVER ().", x3),
        TaskSpec("b1_branch_loans_left_where", "bug_repair", "bug_left_join_where", True, "Move the checkout filters from WHERE into the LEFT JOIN ON.", b1),
        TaskSpec("b2_renewals_fines_fanout", "bug_repair", "bug_fanout", True, "Sum fines per checkout_id before joining to checkouts.", b2),
        TaskSpec("b3_ready_holds_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(h.ready_date) instead of COUNT(*).", b3),
    ]


# =============================================================================
# WILDLIFE SURVEY
# =============================================================================

_WILDLIFE_DDL = """CREATE TABLE survey_regions (
    region_id INTEGER PRIMARY KEY,
    region_code TEXT NOT NULL,
    habitat_type TEXT NOT NULL,
    area_km2 REAL NOT NULL
);

CREATE TABLE transects (
    transect_id INTEGER PRIMARY KEY,
    region_id INTEGER NOT NULL REFERENCES survey_regions(region_id),
    transect_code TEXT NOT NULL,
    length_m REAL NOT NULL
);

CREATE TABLE observers (
    observer_id INTEGER PRIMARY KEY,
    observer_code TEXT NOT NULL,
    skill_level TEXT NOT NULL,
    first_season INTEGER NOT NULL
);

CREATE TABLE species (
    species_id INTEGER PRIMARY KEY,
    scientific_name TEXT NOT NULL,
    taxon_group TEXT NOT NULL,
    iucn_category TEXT NOT NULL
);

CREATE TABLE survey_walks (
    walk_id INTEGER PRIMARY KEY,
    transect_id INTEGER NOT NULL REFERENCES transects(transect_id),
    observer_id INTEGER NOT NULL REFERENCES observers(observer_id),
    walk_date TEXT NOT NULL,
    minutes_walked INTEGER NOT NULL,
    air_temp_c REAL,
    walk_outcome TEXT NOT NULL
);

CREATE TABLE sightings (
    sighting_id INTEGER PRIMARY KEY,
    walk_id INTEGER NOT NULL REFERENCES survey_walks(walk_id),
    species_id INTEGER NOT NULL REFERENCES species(species_id),
    individuals INTEGER NOT NULL,
    perpendicular_dist_m REAL
);

CREATE TABLE camera_deployments (
    deployment_id INTEGER PRIMARY KEY,
    transect_id INTEGER NOT NULL REFERENCES transects(transect_id),
    deployed_date TEXT NOT NULL,
    retrieved_date TEXT,
    trigger_events INTEGER NOT NULL
);"""

_SPECIES = (
    ("Ardea cinerea", "bird", "LC"),
    ("Alcedo atthis", "bird", "VU"),
    ("Emberiza calandra", "bird", "LC"),
    ("Lutra lutra", "mammal", "NT"),
    ("Capreolus capreolus", "mammal", "LC"),
    ("Meles meles", "mammal", "LC"),
    ("Bufo bufo", "amphibian", "LC"),
    ("Triturus cristatus", "amphibian", "LC"),
    ("Rana temporaria", "amphibian", "LC"),
    ("Natrix helvetica", "reptile", "LC"),
    ("Zootoca vivipara", "reptile", "LC"),  # species 11 and 12 are never sighted
    ("Vipera berus", "reptile", "VU"),
)


def _wildlife_inserts(seed: int) -> str:
    rng = seeded_rng(seed, 2202)
    region_rows = [
        (1, f"WR-FEN{seed % 5}", "wetland", 14.2),
        (2, f"WR-MAR{seed % 5}", "wetland", 9.6),
        (3, f"WR-OAK{seed % 5}", "woodland", 21.8),
        (4, f"WR-DWN{seed % 5}", "grassland", 17.3),
    ]
    # Transects 1-8 sit two per region; transect 9 is never walked and never gets a camera.
    transect_rows = []
    for tid in range(1, 10):
        rid = (tid + 1) // 2 if tid <= 8 else 4
        transect_rows.append((tid, rid, f"T{rid}-{tid:02d}-{seed % 8}", round(rng.uniform(600.0, 2400.0), 1)))
    observer_rows = [
        (oid, f"OBS-{seed % 13}-{oid:02d}", ("trainee", "certified", "expert")[(oid - 1) % 3], rng.randint(2012, 2023))
        for oid in range(1, 8)
    ]
    species_rows = [(sid, name, group, iucn) for sid, (name, group, iucn) in enumerate(_SPECIES, start=1)]

    walk_rows = []
    sighting_rows = []
    camera_rows = []

    def add_walk(tid: int, oid: int, outcome: str) -> None:
        wid = len(walk_rows) + 1
        temp = None if wid % 5 == 0 else round(rng.uniform(-4.0, 27.0), 1)
        walk_rows.append((wid, tid, oid, rand_date(rng, "2024-01-05", "2025-12-05"), rng.randint(35, 150), temp, outcome))
        # An abandoned walk keeps the sightings logged before it stopped.
        for _ in range(rng.randint(1, 2) if outcome == "abandoned" else rng.randint(2, 5)):
            sid = len(sighting_rows) + 1
            dist = None if sid % 4 == 0 else round(rng.uniform(0.5, 65.0), 1)
            sighting_rows.append((sid, wid, rng.randint(1, 10), rng.randint(1, 14), dist))

    for tid in range(1, 9):
        for _ in range(rng.randint(6, 9)):
            roll = rng.random()
            add_walk(tid, rng.randint(1, 5), "abandoned" if roll < 0.15 else ("partial" if roll < 0.35 else "complete"))
        for _ in range(rng.randint(3, 5)):
            did = len(camera_rows) + 1
            deployed = rand_date(rng, "2024-01-05", "2025-11-20")
            retrieved = None if did % 4 == 0 else add_days(deployed, rng.randint(9, 48))
            camera_rows.append((did, tid, deployed, retrieved, rng.randint(2, 180)))
    # Observer 6 abandoned both walks they started, so a LEFT JOIN meets their walks but never counts one.
    # Observer 7 never walks.
    for _ in range(2):
        add_walk(rng.randint(1, 8), 6, "abandoned")

    return join_inserts([
        make_inserts("survey_regions", ["region_id", "region_code", "habitat_type", "area_km2"], region_rows),
        make_inserts("transects", ["transect_id", "region_id", "transect_code", "length_m"], transect_rows),
        make_inserts("observers", ["observer_id", "observer_code", "skill_level", "first_season"], observer_rows),
        make_inserts("species", ["species_id", "scientific_name", "taxon_group", "iucn_category"], species_rows),
        make_inserts("survey_walks", ["walk_id", "transect_id", "observer_id", "walk_date", "minutes_walked", "air_temp_c", "walk_outcome"], walk_rows),
        make_inserts("sightings", ["sighting_id", "walk_id", "species_id", "individuals", "perpendicular_dist_m"], sighting_rows),
        make_inserts("camera_deployments", ["deployment_id", "transect_id", "deployed_date", "retrieved_date", "trigger_events"], camera_rows),
    ])


def _wildlife_tasks() -> list[TaskSpec]:
    def m1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        min_walks = pick_variant((7, 6, 7, 6), v)
        return RenderedTask(
            question=(
                f"Which habitat_type values had at least {min_walks} survey walks with a walk_date in {w0} to {w1} "
                f"inclusive, not counting walks whose walk_outcome is 'abandoned'? Columns, left to right: habitat_type, "
                f"walk_count, total_minutes (sum of minutes_walked). Largest total_minutes first, habitat_type "
                f"alphabetically on a tie."
            ),
            gold_sql=(
                f"SELECT r.habitat_type, COUNT(w.walk_id) AS walk_count, SUM(w.minutes_walked) AS total_minutes\n"
                f"FROM survey_regions r\n"
                f"JOIN transects t ON t.region_id = r.region_id\n"
                f"JOIN survey_walks w ON w.transect_id = t.transect_id\n"
                f"WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.habitat_type\n"
                f"HAVING COUNT(w.walk_id) >= {min_walks}\n"
                f"ORDER BY total_minutes DESC, r.habitat_type ASC;"
            ),
            order_sensitive=True,
        )

    def m2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Look at camera_deployments with a deployed_date in {w0} to {w1} inclusive that have a retrieved_date. "
                f"For each habitat_type of the transect's region give retrieved_count, avg_days_out (mean of "
                f"julianday(retrieved_date) minus julianday(deployed_date)) and triggers_per_day (all trigger_events "
                f"divided by all days out), both rounded to 2 decimal places. "
                f"Columns, left to right: habitat_type, retrieved_count, avg_days_out, triggers_per_day."
            ),
            gold_sql=(
                f"SELECT r.habitat_type, COUNT(cd.deployment_id) AS retrieved_count,\n"
                f"       ROUND(AVG(julianday(cd.retrieved_date) - julianday(cd.deployed_date)), 2) AS avg_days_out,\n"
                f"       ROUND(SUM(cd.trigger_events) / SUM(julianday(cd.retrieved_date) - julianday(cd.deployed_date)), 2) AS triggers_per_day\n"
                f"FROM survey_regions r\n"
                f"JOIN transects t ON t.region_id = r.region_id\n"
                f"JOIN camera_deployments cd ON cd.transect_id = t.transect_id\n"
                f"WHERE cd.retrieved_date IS NOT NULL AND cd.deployed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY r.habitat_type;"
            ),
        )

    def m3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Summarise sightings made on walks dated {w0} to {w1} inclusive whose walk_outcome is not 'abandoned', "
                f"by taxon_group: sighting_count, measured_sightings (sightings with a perpendicular_dist_m value) and "
                f"avg_dist_m (mean of the recorded perpendicular_dist_m, rounded to 2 decimal places). "
                f"Columns, left to right: taxon_group, sighting_count, measured_sightings, avg_dist_m."
            ),
            gold_sql=(
                f"SELECT sp.taxon_group, COUNT(si.sighting_id) AS sighting_count,\n"
                f"       COUNT(si.perpendicular_dist_m) AS measured_sightings, ROUND(AVG(si.perpendicular_dist_m), 2) AS avg_dist_m\n"
                f"FROM species sp\n"
                f"JOIN sightings si ON si.species_id = sp.species_id\n"
                f"JOIN survey_walks w ON w.walk_id = si.walk_id\n"
                f"WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY sp.taxon_group;"
            ),
        )

    def h1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Show every observer with individuals_recorded, the individuals summed over sightings on that "
                f"observer's walks dated {w0} to {w1} inclusive with a walk_outcome other than 'abandoned'; an observer "
                f"with no such sighting shows 0. Columns, left to right: observer_id, observer_code, individuals_recorded. "
                f"Highest individuals_recorded first, then lower observer_id first."
            ),
            gold_sql=(
                f"SELECT o.observer_id, o.observer_code, COALESCE(SUM(si.individuals), 0) AS individuals_recorded\n"
                f"FROM observers o\n"
                f"LEFT JOIN survey_walks w ON w.observer_id = o.observer_id AND w.walk_outcome != 'abandoned' "
                f"AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"LEFT JOIN sightings si ON si.walk_id = w.walk_id\n"
                f"GROUP BY o.observer_id, o.observer_code\n"
                f"ORDER BY individuals_recorded DESC, o.observer_id ASC;"
            ),
            order_sensitive=True,
        )

    def h2(v: int) -> RenderedTask:
        s0, s1 = pick_variant(FRESH_SHORT_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Which transects had no walk with walk_outcome 'complete' and a walk_date in {s0} to {s1} inclusive? "
                f"Columns, left to right: transect_id, transect_code, length_m."
            ),
            gold_sql=(
                f"SELECT t.transect_id, t.transect_code, t.length_m\n"
                f"FROM transects t\n"
                f"LEFT JOIN survey_walks w ON w.transect_id = t.transect_id AND w.walk_outcome = 'complete' "
                f"AND w.walk_date BETWEEN '{s0}' AND '{s1}'\n"
                f"WHERE w.walk_id IS NULL;"
            ),
        )

    def h3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For walks dated {w0} to {w1} inclusive, give per observer skill_level: total_walks, incomplete_walks "
                f"(walk_outcome other than 'complete') and incomplete_pct, which is 100 times incomplete_walks over "
                f"total_walks rounded to 2 decimal places. "
                f"Columns, left to right: skill_level, total_walks, incomplete_walks, incomplete_pct."
            ),
            gold_sql=(
                f"SELECT o.skill_level, COUNT(w.walk_id) AS total_walks,\n"
                f"       SUM(CASE WHEN w.walk_outcome != 'complete' THEN 1 ELSE 0 END) AS incomplete_walks,\n"
                f"       ROUND(100.0 * SUM(CASE WHEN w.walk_outcome != 'complete' THEN 1 ELSE 0 END) / COUNT(w.walk_id), 2) AS incomplete_pct\n"
                f"FROM observers o\n"
                f"JOIN survey_walks w ON w.observer_id = o.observer_id\n"
                f"WHERE w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"GROUP BY o.skill_level;"
            ),
        )

    def h4(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"For every transect give individuals_seen (individuals summed over sightings on its walks dated {w0} "
                f"to {w1} inclusive whose walk_outcome is not 'abandoned') and camera_triggers (trigger_events summed "
                f"over its camera_deployments with a deployed_date in the same range). Count each sighting and each "
                f"deployment once, and show 0 where a transect has none. "
                f"Columns, left to right: transect_code, individuals_seen, camera_triggers. Order by transect_code A to Z."
            ),
            gold_sql=(
                f"WITH seen AS (\n"
                f"    SELECT w.transect_id, SUM(si.individuals) AS n_individuals\n"
                f"    FROM survey_walks w\n"
                f"    JOIN sightings si ON si.walk_id = w.walk_id\n"
                f"    WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY w.transect_id\n"
                f"),\n"
                f"cams AS (\n"
                f"    SELECT transect_id, SUM(trigger_events) AS n_triggers\n"
                f"    FROM camera_deployments\n"
                f"    WHERE deployed_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY transect_id\n"
                f")\n"
                f"SELECT t.transect_code, COALESCE(seen.n_individuals, 0) AS individuals_seen,\n"
                f"       COALESCE(cams.n_triggers, 0) AS camera_triggers\n"
                f"FROM transects t\n"
                f"LEFT JOIN seen ON seen.transect_id = t.transect_id\n"
                f"LEFT JOIN cams ON cams.transect_id = t.transect_id\n"
                f"ORDER BY t.transect_code ASC;"
            ),
            order_sensitive=True,
        )

    def x1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        top_k = pick_variant((1, 2, 1, 2), v)
        return RenderedTask(
            question=(
                f"Inside each taxon_group, rank species by how many sightings they had on walks dated {w0} to {w1} "
                f"inclusive whose walk_outcome is not 'abandoned', using DENSE_RANK with the most sightings as rank 1. "
                f"Only species sighted at least once that way take part; keep group_rank <= {top_k}. Columns, left to "
                f"right: taxon_group, species_id, sighting_count, group_rank. Order by taxon_group, then group_rank, then "
                f"species_id, each ascending."
            ),
            gold_sql=(
                f"WITH st AS (\n"
                f"    SELECT sp.taxon_group, sp.species_id, COUNT(si.sighting_id) AS sighting_count\n"
                f"    FROM species sp\n"
                f"    JOIN sightings si ON si.species_id = sp.species_id\n"
                f"    JOIN survey_walks w ON w.walk_id = si.walk_id\n"
                f"    WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY sp.taxon_group, sp.species_id\n"
                f"),\n"
                f"rk AS (\n"
                f"    SELECT taxon_group, species_id, sighting_count,\n"
                f"           DENSE_RANK() OVER (PARTITION BY taxon_group ORDER BY sighting_count DESC) AS group_rank\n"
                f"    FROM st\n"
                f")\n"
                f"SELECT taxon_group, species_id, sighting_count, group_rank\n"
                f"FROM rk\n"
                f"WHERE group_rank <= {top_k}\n"
                f"ORDER BY taxon_group ASC, group_rank ASC, species_id ASC;"
            ),
            order_sensitive=True,
        )

    def x2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Sum individuals per walk month (YYYY-MM of walk_date) over sightings on walks dated {w0} to {w1} "
                f"inclusive whose walk_outcome is not 'abandoned'. Beside each month that has sightings, give the sum of "
                f"the month listed just before it (LAG, NULL on the first row) and a running total from the first month "
                f"on. Columns, left to right: walk_month, monthly_individuals, prev_month_individuals, "
                f"running_individuals. Earliest month first."
            ),
            gold_sql=(
                f"WITH mi AS (\n"
                f"    SELECT substr(w.walk_date, 1, 7) AS walk_month, SUM(si.individuals) AS monthly_individuals\n"
                f"    FROM survey_walks w\n"
                f"    JOIN sightings si ON si.walk_id = w.walk_id\n"
                f"    WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY substr(w.walk_date, 1, 7)\n"
                f")\n"
                f"SELECT walk_month, monthly_individuals,\n"
                f"       LAG(monthly_individuals) OVER (ORDER BY walk_month) AS prev_month_individuals,\n"
                f"       SUM(monthly_individuals) OVER (ORDER BY walk_month ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_individuals\n"
                f"FROM mi\n"
                f"ORDER BY walk_month ASC;"
            ),
            order_sensitive=True,
        )

    def x3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        return RenderedTask(
            question=(
                f"Split the minutes_walked of walks with walk_outcome 'complete' dated {w0} to {w1} inclusive by survey "
                f"region. Columns, left to right: region_code, region_minutes, minutes_share_pct (that region's percent "
                f"of the total across regions, rounded to 2 decimal places). Highest region_minutes first, then "
                f"region_code A to Z."
            ),
            gold_sql=(
                f"WITH rm AS (\n"
                f"    SELECT r.region_code, SUM(w.minutes_walked) AS region_minutes\n"
                f"    FROM survey_regions r\n"
                f"    JOIN transects t ON t.region_id = r.region_id\n"
                f"    JOIN survey_walks w ON w.transect_id = t.transect_id\n"
                f"    WHERE w.walk_outcome = 'complete' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
                f"    GROUP BY r.region_code\n"
                f")\n"
                f"SELECT region_code, region_minutes,\n"
                f"       ROUND(100.0 * region_minutes / SUM(region_minutes) OVER (), 2) AS minutes_share_pct\n"
                f"FROM rm\n"
                f"ORDER BY region_minutes DESC, region_code ASC;"
            ),
            order_sensitive=True,
        )

    def b1(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT o.observer_id, o.observer_code, COUNT(w.walk_id) AS complete_walks\n"
            f"FROM observers o\n"
            f"LEFT JOIN survey_walks w ON w.observer_id = o.observer_id\n"
            f"WHERE w.walk_outcome = 'complete' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY o.observer_id, o.observer_code\n"
            f"ORDER BY o.observer_id ASC;"
        )
        gold = (
            f"SELECT o.observer_id, o.observer_code, COUNT(w.walk_id) AS complete_walks\n"
            f"FROM observers o\n"
            f"LEFT JOIN survey_walks w ON w.observer_id = o.observer_id AND w.walk_outcome = 'complete' "
            f"AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY o.observer_id, o.observer_code\n"
            f"ORDER BY o.observer_id ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below. It must list every observer with complete_walks, the number of walks with "
                f"walk_outcome 'complete' dated {w0} to {w1} inclusive, and an observer without any must still show 0. "
                f"Columns, left to right: observer_id, observer_code, complete_walks. Order by observer_id ascending."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    def b2(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT r.region_code, SUM(w.minutes_walked) AS total_minutes, SUM(si.individuals) AS total_individuals\n"
            f"FROM survey_regions r\n"
            f"JOIN transects t ON t.region_id = r.region_id\n"
            f"JOIN survey_walks w ON w.transect_id = t.transect_id\n"
            f"JOIN sightings si ON si.walk_id = w.walk_id\n"
            f"WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.region_id, r.region_code\n"
            f"ORDER BY r.region_code ASC;"
        )
        gold = (
            f"WITH ws AS (\n"
            f"    SELECT walk_id, SUM(individuals) AS walk_individuals FROM sightings GROUP BY walk_id\n"
            f")\n"
            f"SELECT r.region_code, SUM(w.minutes_walked) AS total_minutes, SUM(ws.walk_individuals) AS total_individuals\n"
            f"FROM survey_regions r\n"
            f"JOIN transects t ON t.region_id = r.region_id\n"
            f"JOIN survey_walks w ON w.transect_id = t.transect_id\n"
            f"JOIN ws ON ws.walk_id = w.walk_id\n"
            f"WHERE w.walk_outcome != 'abandoned' AND w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY r.region_id, r.region_code\n"
            f"ORDER BY r.region_code ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below. Per survey region, over walks dated {w0} to {w1} inclusive that have at least one "
                f"sighting and a walk_outcome other than 'abandoned', total_minutes must add up minutes_walked once per walk however many "
                f"sightings the walk has, and total_individuals must add up individuals over those walks' sightings. "
                f"Columns, left to right: region_code, total_minutes, total_individuals. Order by region_code A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    def b3(v: int) -> RenderedTask:
        w0, w1 = pick_variant(FRESH_WINDOWS, v)
        buggy = (
            f"SELECT o.skill_level, COUNT(*) AS temp_logged_walks, ROUND(AVG(w.air_temp_c), 1) AS mean_temp_c\n"
            f"FROM observers o\n"
            f"JOIN survey_walks w ON w.observer_id = o.observer_id\n"
            f"WHERE w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY o.skill_level\n"
            f"ORDER BY o.skill_level ASC;"
        )
        gold = (
            f"SELECT o.skill_level, COUNT(w.air_temp_c) AS temp_logged_walks, ROUND(AVG(w.air_temp_c), 1) AS mean_temp_c\n"
            f"FROM observers o\n"
            f"JOIN survey_walks w ON w.observer_id = o.observer_id\n"
            f"WHERE w.walk_date BETWEEN '{w0}' AND '{w1}'\n"
            f"GROUP BY o.skill_level\n"
            f"ORDER BY o.skill_level ASC;"
        )
        return RenderedTask(
            question=(
                f"Fix the query below so that, per observer skill_level, temp_logged_walks counts only the walks of any "
                f"walk_outcome dated {w0} to {w1} inclusive that recorded an air_temp_c, while mean_temp_c stays the mean "
                f"recorded air_temp_c rounded to 1 decimal place. Columns, left to right: skill_level, temp_logged_walks, "
                f"mean_temp_c. Order by skill_level A to Z."
            ),
            gold_sql=gold,
            buggy_sql=buggy,
            order_sensitive=True,
        )

    return [
        TaskSpec("m1_habitat_minutes", "moderate", "join_having", True, "Drop abandoned walks before grouping by habitat_type; filter groups with HAVING.", m1),
        TaskSpec("m2_camera_days_out", "moderate", "date_arithmetic", False, "Keep retrieved deployments only and divide summed triggers by summed julianday spans.", m2),
        TaskSpec("m3_taxon_distance", "moderate", "filter_agg", False, "COUNT(si.perpendicular_dist_m) skips unmeasured sightings.", m3),
        TaskSpec("h1_observer_individuals_left", "hard", "left_join_coalesce", True, "Keep the walk filters in the LEFT JOIN ON clause and COALESCE the sum.", h1),
        TaskSpec("h2_unwalked_transects", "hard", "left_join_antijoin", False, "Anti-join transects against complete walks with the date range in ON.", h2),
        TaskSpec("h3_skill_incomplete_pct", "hard", "conditional_agg", False, "Compute 100.0 * incomplete_walks / total_walks.", h3),
        TaskSpec("h4_transect_sightings_cameras", "hard", "preagg_fanout", True, "Aggregate sightings and camera_deployments per transect separately, then LEFT JOIN.", h4),
        TaskSpec("x1_taxon_species_rank", "extra_hard", "window_cte", True, "Count sightings per species first, then DENSE_RANK within taxon_group.", x1),
        TaskSpec("x2_monthly_individuals_lag", "extra_hard", "window_lag_running", True, "Group by YYYY-MM, then LAG and a running SUM over the months.", x2),
        TaskSpec("x3_region_minutes_share", "extra_hard", "share_of_total", True, "Divide region_minutes by SUM(region_minutes) OVER ().", x3),
        TaskSpec("b1_observer_walks_left_where", "bug_repair", "bug_left_join_where", True, "Move the walk filters from WHERE into the LEFT JOIN ON.", b1),
        TaskSpec("b2_minutes_sightings_fanout", "bug_repair", "bug_fanout", True, "Sum individuals per walk_id before joining to survey_walks.", b2),
        TaskSpec("b3_temp_null_count", "bug_repair", "bug_null_count", True, "Use COUNT(w.air_temp_c) instead of COUNT(*).", b3),
    ]


FRESH_DOMAINS: tuple[DomainSchema, ...] = (
    DomainSchema(
        domain="public_library",
        split="fresh",
        description="Public library branches, patrons, titles and copies, checkouts, holds, and overdue fines.",
        tables=("library_branches", "patrons", "titles", "copies", "checkouts", "holds", "overdue_fines"),
        ddl=_LIBRARY_DDL,
        generate_inserts=_library_inserts,
        tasks=tuple(_library_tasks()),
    ),
    DomainSchema(
        domain="wildlife_survey",
        split="fresh",
        description="Field ecology regions, transects, observers, species, survey walks, sightings, and camera traps.",
        tables=("survey_regions", "transects", "observers", "species", "survey_walks", "sightings", "camera_deployments"),
        ddl=_WILDLIFE_DDL,
        generate_inserts=_wildlife_inserts,
        tasks=tuple(_wildlife_tasks()),
    ),
)
