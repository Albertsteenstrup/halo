"""Seeded generator of multi-step math word problems with one numeric answer (experiment 044, math domain).

Training and held-out families are disjoint kinds of problem. Each item keeps its named intermediate values, a short
gold worked solution and its family's pitfall rule, which the hint builder reads. Stdlib only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from datetime import date, timedelta
from fractions import Fraction as F
from typing import NamedTuple

SEED = 44
ITEMS_PER_FAMILY = 50
MAX_TRIES = 5000
LEVELS = ("easy", "medium", "hard")
SYSTEM_PROMPT = (
    "You are a careful math solver. Solve the word problem in short, clear steps. End your reply with the final "
    "answer on its own line as <answer>NUMBER</answer>, where NUMBER is a plain number without units or symbols."
)

NAMES = ["Ava", "Ben", "Chloe", "Diego", "Elena", "Farid", "Grace", "Hiro", "Imani", "Jonas", "Keira", "Liam", "Maya",
         "Nikhil", "Olivia", "Pablo", "Quinn", "Rosa", "Samir", "Tara", "Uma", "Victor", "Wen", "Yusuf", "Zoe"]  # fmt: skip
GOODS = [("jacket", "jackets"), ("desk lamp", "desk lamps"), ("backpack", "backpacks"), ("board game", "board games"),
         ("blender", "blenders"), ("rain coat", "rain coats"), ("headset", "headsets"), ("yoga mat", "yoga mats")]  # fmt: skip
SUPPLIES = ["pencils", "markers", "glue sticks", "notebooks", "erasers", "folders", "rulers"]
DISHES = ["lentil soup", "banana bread", "vegetable lasagna", "pancakes", "apple crumble", "corn muffins"]
RENTALS = ["camper van", "kayak", "cargo trailer", "e-bike", "pressure washer", "canoe"]
TOWNS = [
    "Port Alder",
    "Brenmouth",
    "Calderra",
    "Dunhaven",
    "Eastmere",
    "Farrowgate",
    "Glenrock",
    "Harwick",
    "Lorcaster",
]
LEAGUES = ["chess club", "volleyball league", "darts league", "table tennis club", "quiz league", "futsal league"]
COURSES = ["Biology", "Statistics", "History", "Economics", "Chemistry", "Literature"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
TIMES = {2: "twice", 3: "three times", 4: "four times"}
WHOLE_HOUR_ZONES = [h * 60 for h in range(-8, 10)]
ODD_ZONES = [-210, 270, 330, 345, 390, 570, 630]


class Step(NamedTuple):
    name: str
    expr: str
    value: F
    money: bool = False


class Draft(NamedTuple):
    question: str
    steps: list[Step]
    decimals: int


class Family(NamedTuple):
    name: str
    split: str
    trap: str
    pitfall: str
    draw: Callable[[random.Random, int], Draft | None]


FAMILIES: dict[str, Family] = {}


def family(name: str, split: str, trap: str, pitfall: str) -> Callable:
    def register(draw: Callable[[random.Random, int], Draft | None]) -> Callable:
        FAMILIES[name] = Family(name, split, trap, pitfall, draw)
        return draw

    return register


def show(v: F, money: bool = False) -> str:
    """Integer, two decimals for money, a terminating decimal up to 4 places, else `a/b`."""
    v = F(v)
    sign, v = ("-" if v < 0 else ""), abs(v)
    if money:
        cents = v * 100
        if cents.denominator != 1:
            raise ValueError(f"{v} is not a whole number of cents")
        return f"{sign}{cents.numerator // 100}.{cents.numerator % 100:02d}"
    if v.denominator == 1:
        return f"{sign}{v.numerator}"
    for places in range(1, 5):
        scaled = v * 10**places
        if scaled.denominator == 1:
            n = scaled.numerator
            return f"{sign}{n // 10**places}.{n % 10**places:0{places}d}"
    return f"{sign}{v.numerator}/{v.denominator}"


def usd(v: F) -> str:
    return "$" + show(v, money=True)


def pct(v: F) -> str:
    return show(v) + "%"


def round_cents(v: F) -> F:
    return F(math.floor(v * 100 + F(1, 2)), 100)


def is_cents(v: F) -> bool:
    return (F(v) * 100).denominator == 1


def plural(n: int, word: str, words: str) -> str:
    return f"{n} {word if n == 1 else words}"


def utc(minutes: int) -> str:
    sign, minutes = ("+" if minutes >= 0 else "-"), abs(minutes)
    return f"UTC{sign}{minutes // 60}" + (f":{minutes % 60:02d}" if minutes % 60 else "")


def hhmm(minutes: int) -> str:
    return f"{minutes % 1440 // 60:02d}:{minutes % 60:02d}"


def month_end(day: date) -> int:
    return ((day.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)).day


def day_count_steps(start: date, end: date) -> list[Step]:
    """Steps counting the days from `start` to `end`, both included, month by month (at most two months)."""
    days = (end - start).days + 1
    if start.month == end.month:
        return [Step("Days", f"{end.day} − {start.day} + 1", F(days))]
    first = month_end(start) - start.day + 1
    return [
        Step(f"Days in {start:%B}", f"{month_end(start)} − {start.day} + 1", F(first)),
        Step(f"Days in {end:%B}", f"1 to {end.day}", F(end.day)),
        Step("Days", f"{first} + {end.day}", F(days)),
    ]


# Training families.


@family(
    "stacked_discount", "train", "percent_of_percent",
    "Count free items first, then take each discount off the price that is already reduced; a% off and then b% off "
    "is never (a + b)% off. Check a free-shipping threshold against the amount after every discount, and charge tax on "
    "that amount only.",
)  # fmt: skip
def _stacked_discount(rng: random.Random, level: int) -> Draft | None:
    name, (item, items) = rng.choice(NAMES), rng.choice(GOODS)
    price, qty = F(rng.randrange(60, 400), 4), rng.randint(4, 11)
    d1, d2 = rng.choice([10, 15, 20, 25, 30, 40]), rng.choice([5, 10, 15, 20, 25])
    paid = qty - qty // 4
    full = paid * price
    sale = full * (100 - d1) / 100
    coupon = sale * (100 - d2) / 100
    if not (is_cents(sale) and is_cents(coupon)):
        return None
    lines = [
        f"{name} takes {qty} {items} priced at {usd(price)} each to the register, where a buy-3-get-1-free deal makes "
        f"every fourth {item} in the basket free.",
        f"On top of that everything is {d1}% off this week, and at the register {name} uses a coupon for an extra "
        f"{d2}% off the sale price.",
    ]
    steps = [
        Step("Free items", f"{qty} ÷ 4, whole groups only", F(qty // 4)),
        Step("Items paid for", f"{qty} − {qty // 4}", F(paid)),
        Step("Price before discounts", f"{paid} × {usd(price)}", full, True),
        Step(f"After {d1}% off", f"{usd(full)} × {show(F(100 - d1, 100))}", sale, True),
        Step(f"After the {d2}% coupon", f"{usd(sale)} × {show(F(100 - d2, 100))}", coupon, True),
    ]
    if level == 0:
        lines.append(f"How many dollars does {name} pay?")
        return Draft(" ".join(lines), steps, 2)
    goods, after = coupon, "every discount"
    if level == 2:
        voucher = F(rng.choice([5, 8, 10, 12, 15]))
        lines.insert(1, f"A month ago the same {item} was listed at {usd(price + rng.randint(3, 12))}.")
        lines.append(f"A {usd(voucher)} loyalty voucher is then taken off the reduced price.")
        goods, after = coupon - voucher, "every discount and the voucher"
        steps.append(Step("After the voucher", f"{usd(coupon)} − {usd(voucher)}", goods, True))
    rate = rng.choice([F(5), F(6), F(7), F(15, 2), F(8), F(17, 2)])
    tax = round_cents(goods * rate / 100)
    lo, hi = (int(goods // 10) + 1, int(full // 10)) if rng.random() < 0.7 else (1, int(goods // 10))
    if lo > hi:
        return None
    threshold, ship = F(10 * rng.randint(lo, hi)), F(rng.randrange(599, 1500, 100), 100)
    shipping = ship if goods < threshold else F(0)
    lines.append(f"Sales tax of {pct(rate)} is charged on the amount after {after} and rounded to the nearest cent.")
    lines.append(
        f"Shipping costs {usd(ship)} and is not taxed, but it is free when the amount after {after} is at least "
        f"{usd(threshold)}."
    )
    lines.append(f"How many dollars does {name} pay in all?")
    steps += [
        Step(f"Tax at {pct(rate)}, rounded", f"{usd(goods)} × {show(rate / 100)}", tax, True),
        Step("Shipping", f"{usd(goods)} {'<' if shipping else '≥'} {usd(threshold)}", shipping, True),
        Step("Total paid", f"{usd(goods)} + {usd(tax)} + {usd(shipping)}", goods + tax + shipping, True),
    ]
    return Draft(" ".join(lines), steps, 2)


@family(
    "pipe_rates", "train", "add_rates_not_times",
    "Add the fill rates in tanks per hour and subtract the drain rate; never add or average the times. Fill only the "
    "part of the tank that is still empty, count what fills before a late pipe opens, and convert hours to minutes.",
)  # fmt: skip
def _pipe_rates(rng: random.Random, level: int) -> Draft | None:
    a, b = rng.sample([2, 3, 4, 5, 6, 8, 9, 10, 12, 15], 2)
    drain = rng.choice([3, 4, 5, 6, 8, 9, 10, 12, 15, 18, 20, 24, 30])
    already = rng.choice([F(1, 4), F(1, 3), F(1, 2), F(2, 5), F(1, 6)]) if level >= 1 else F(0)
    net = F(1, a) + F(1, b) - F(1, drain)
    if net <= 0:
        return None
    lines = [
        f"A {rng.choice([500, 750, 900, 1200, 1800, 2400])}-liter water tank has two inlet pipes. Pipe A alone fills "
        f"the empty tank in {a} hours and pipe B alone fills it in {b} hours. An open drain empties a full tank in "
        f"{drain} hours."
    ]
    steps = [
        Step("Pipe A rate (tank per hour)", f"1 ÷ {a}", F(1, a)),
        Step("Pipe B rate (tank per hour)", f"1 ÷ {b}", F(1, b)),
        Step("Drain rate (tank per hour)", f"1 ÷ {drain}", F(1, drain)),
    ]
    empty = 1 - already
    state = f"is already {show(already)} full" if already else "starts empty"
    if level < 2:
        lines.append(f"The tank {state}, and both pipes and the drain are opened at the same moment.")
        lines.append("After how many minutes is the tank full?")
        alone = 0
    else:
        alone = rng.randrange(20, 125, 5)
        early = (F(1, a) - F(1, drain)) * alone / 60
        if early <= 0 or early >= empty:
            return None
        lines.append(
            f"The tank {state}. Pipe A and the drain are opened first, and pipe B is opened {alone} minutes later."
        )
        lines.append("How many minutes after pipe A is opened is the tank full?")
        steps += [
            Step(
                "Pipe A minus drain (tank per hour)", f"{show(F(1, a))} − {show(F(1, drain))}", F(1, a) - F(1, drain)
            ),
            Step(f"Filled in the first {alone} minutes", f"{show(F(1, a) - F(1, drain))} × {alone} ÷ 60", early),
        ]
        empty -= early
    if already or alone:
        steps.append(Step("Part still empty", f"1 − {show(already)}" + (f" − {show(early)}" if alone else ""), empty))
    hours = empty / net
    minutes = alone + hours * 60
    if minutes.denominator != 1 or minutes > 1440:
        return None
    steps += [
        Step("Net rate (tank per hour)", f"{show(F(1, a))} + {show(F(1, b))} − {show(F(1, drain))}", net),
        Step("Hours with every pipe open", f"{show(empty)} ÷ {show(net)}", hours),
        Step("Minutes to full", (f"{alone} + " if alone else "") + f"{show(hours)} × 60", minutes),
    ]
    return Draft(" ".join(lines), steps, 0)


@family(
    "mixture", "train", "pure_amount_concentration",
    "Track liters of pure acid: volume × concentration for each part. Water adds volume but no acid, pouring out "
    "mixture removes acid in proportion, and pure acid added raises both acid and volume. Concentration = acid ÷ "
    "volume × 100.",
)  # fmt: skip
def _mixture(rng: random.Random, level: int) -> Draft | None:
    name = rng.choice(NAMES)
    x, y, water = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, 10)
    a, b = rng.sample(range(10, 90, 5), 2)
    acid1, acid2 = F(x * a, 100), F(y * b, 100)
    acid, vol = acid1 + acid2, F(x + y + water)
    lines = [
        f"{name} mixes {x} liters of a {a}% acid solution with {y} liters of a {b}% acid solution and then stirs in "
        f"{water} liters of pure water."
    ]
    steps = [
        Step("Acid in the first solution (L)", f"{x} × {show(F(a, 100))}", acid1),
        Step("Acid in the second solution (L)", f"{y} × {show(F(b, 100))}", acid2),
        Step("Total acid (L)", f"{show(acid1)} + {show(acid2)}", acid),
        Step("Total volume (L)", f"{x} + {y} + {water}", vol),
    ]
    if level == 1:
        out, add, c = rng.randint(2, int(vol) - 2), rng.randint(1, 8), rng.choice(range(20, 100, 5))
        kept = acid * (vol - out) / vol
        lines.append(
            f"Next {name} pours out {out} liters of the mixture and replaces them with {add} liters of a {c}% acid "
            "solution."
        )
        steps += [
            Step("Acid left after pouring out (L)", f"{show(acid)} × ({show(vol)} − {out}) ÷ {show(vol)}", kept),
            Step("Final acid (L)", f"{show(kept)} + {add} × {show(F(c, 100))}", kept + F(add * c, 100)),
            Step("Final volume (L)", f"{show(vol)} − {out} + {add}", vol - out + add),
        ]
        acid, vol = kept + F(add * c, 100), vol - out + add
    if level < 2:
        conc = acid / vol * 100
        if not is_cents(conc):
            return None
        lines.append("What is the acid concentration of the final mixture, in percent?")
        steps.append(Step("Concentration (%)", f"{show(acid)} ÷ {show(vol)} × 100", conc))
        return Draft(" ".join(lines), steps, 2)
    target = rng.choice(range(20, 95, 5))
    added = (F(target, 100) * vol - acid) / (1 - F(target, 100))
    if added <= 0 or not is_cents(added):
        return None
    lines.append(f"How many liters of pure acid must {name} add to bring the concentration up to exactly {target}%?")
    steps += [
        Step("Concentration now (%)", f"{show(acid)} ÷ {show(vol)} × 100", acid / vol * 100),
        Step("Pure acid to add (L)", f"({show(F(target, 100))} × {show(vol)} − {show(acid)}) ÷ {show(1 - F(target, 100))}",
             added),
    ]  # fmt: skip
    return Draft(" ".join(lines), steps, 2)


@family(
    "ages", "train", "same_moment_ages",
    "Write every age at the same moment: shift each person by the same number of years before using 'times as old' "
    "or a sum, turn 'when A was as old as B is now' into a number of years ago, and answer for the moment asked.",
)  # fmt: skip
def _ages(rng: random.Random, level: int) -> Draft | None:
    p, q, r = rng.sample(NAMES, 3)
    k, j = rng.randint(2, 10), rng.randint(2, 9)
    if level == 0:
        m, b0, y = rng.choice([2, 3, 4]), rng.randint(2, 12), rng.randint(2, 10)
        a0 = m * b0
        total = a0 + b0 + 2 * y + 2 * k
        lines = [
            f"{y} years ago, {p} was {TIMES[m]} as old as {q}.",
            f"In {k} years, the sum of their ages will be {total}.",
            f"How old will {p} be {j} years from now?",
        ]
        steps = [
            Step("Sum of their ages now", f"{total} − 2 × {k}", F(total - 2 * k)),
            Step(f"Sum of their ages {y} years ago", f"{total - 2 * k} − 2 × {y}", F(a0 + b0)),
            Step(f"{q}'s age {y} years ago", f"{a0 + b0} ÷ {m + 1}", F(b0)),
            Step(f"{p}'s age now", f"{m} × {b0} + {y}", F(a0 + y)),
            Step(f"{p}'s age in {j} years", f"{a0 + y} + {j}", F(a0 + y + j)),
        ]
        return Draft(" ".join(lines), steps, 0)
    if level == 1:
        m, b, c = rng.choice([2, 3]), rng.randint(8, 25), rng.randint(3, 7)
        d = (m - 1) * (b + k)
        a = b + d
        target = a + rng.randint(3, 15)
        lines = [
            f"{p} is {d} years older than {q}. In {k} years, {p} will be {TIMES[m]} as old as {q}.",
            f"{r} was born when {q} was {c}.",
            f"How old will {r} be when {p} turns {target}?",
        ]
        steps = [
            Step(f"{q}'s age now", f"({d} − {m - 1} × {k}) ÷ {m - 1}", F(b)),
            Step(f"{p}'s age now", f"{b} + {d}", F(a)),
            Step(f"{r}'s age now", f"{b} − {c}", F(b - c)),
            Step(f"Years until {p} is {target}", f"{target} − {a}", F(target - a)),
            Step(f"{r}'s age then", f"{b - c} + {target - a}", F(b - c + target - a)),
        ]
        return Draft(" ".join(lines), steps, 0)
    m = rng.choice([2, 3])
    b = rng.choice(range(9, 41, 3) if m == 2 else range(10, 41, 2))
    ratio = F(2 * m, m + 1)
    a = ratio * b
    total = a + b + 2 * k
    lines = [
        f"{p} is {TIMES[m]} as old as {q} was when {p} was as old as {q} is now.",
        f"In {k} years, the sum of their ages will be {total}.",
        f"How old will {p} be {j} years from now?",
    ]
    steps = [
        Step(f"{p}'s age ÷ {q}'s age", f"{p} = {m} × (2 × {q} − {p}) gives {2 * m}/{m + 1}", ratio),
        Step("Sum of their ages now", f"{total} − 2 × {k}", F(total - 2 * k)),
        Step(f"{q}'s age now", f"{total - 2 * k} ÷ (1 + {show(ratio)})", F(b)),
        Step(f"{p}'s age now", f"{show(ratio)} × {b}", a),
        Step(f"{q}'s age back then", f"{b} − ({show(a)} − {b})", 2 * b - a),
        Step(f"{p}'s age in {j} years", f"{show(a)} + {j}", a + j),
    ]
    return Draft(" ".join(lines), steps, 0)


@family(
    "bulk_packs", "train", "per_unit_vs_total",
    "Check whether each price is per item, per pack or per box. Buy the largest bundles first, cover the rest with "
    "smaller units, apply a free-pack deal to the packs only, and multiply each paid count by its own price.",
)  # fmt: skip
def _bulk_packs(rng: random.Random, level: int) -> Draft | None:
    name, things = rng.choice(NAMES), rng.choice(SUPPLIES)
    size, single = rng.choice([6, 8, 10, 12]), F(rng.randrange(7, 40), 20)
    pack = F(math.floor(size * single * rng.choice([F(3, 4), F(4, 5), F(17, 20), F(9, 10)]) * 20), 20)
    box = F(math.floor(4 * pack * F(9, 10) * 20), 20)
    need = rng.randint(60, 260)
    boxes = need // (4 * size)
    rest = need - boxes * 4 * size
    packs = rest // size
    singles = rest - packs * size
    if not (boxes and packs >= (3 if level == 2 else 1) and singles):
        return None
    lines = [
        f"A shop sells {things} one at a time for {usd(single)} each, in packs of {size} for {usd(pack)} a pack, or in "
        f"boxes of 4 packs for {usd(box)} a box.",
        f"{name} needs exactly {need} {things} and buys as many boxes as possible, then as many packs as possible, and "
        "the rest one at a time.",
    ]
    paid_packs = packs - packs // 3 if level == 2 else packs
    steps = [
        Step("Boxes", f"{need} ÷ {4 * size}, whole boxes only", F(boxes)),
        Step(f"{things.capitalize()} left after boxes", f"{need} − {boxes} × {4 * size}", F(rest)),
        Step("Packs", f"{rest} ÷ {size}, whole packs only", F(packs)),
        Step(f"Single {things}", f"{rest} − {packs} × {size}", F(singles)),
    ]
    if level == 2:
        lines.insert(
            1, "Packs are on a deal: every third pack at the register is free. Boxes are not part of the deal."
        )
        steps.append(Step("Packs paid for", f"{packs} − {packs} ÷ 3 (whole groups)", F(paid_packs)))
    total = boxes * box + paid_packs * pack + singles * single
    steps.append(
        Step(
            "Total cost", f"{boxes} × {usd(box)} + {paid_packs} × {usd(pack)} + {singles} × {usd(single)}", total, True
        )
    )
    if level == 0:
        lines.append(f"How much does {name} spend, in dollars?")
        return Draft(" ".join(lines), steps, 2)
    other = rng.choice([s for s in SUPPLIES if s != things])
    lines.insert(1, f"The shop also sells {other} at {usd(F(rng.randrange(7, 40), 20))} each.")
    lines.append(f"How much money does {name} save compared with buying all {need} {things} one at a time?")
    steps += [
        Step(f"Cost of {need} single {things}", f"{need} × {usd(single)}", need * single, True),
        Step("Savings", f"{usd(need * single)} − {usd(total)}", need * single - total, True),
    ]
    return Draft(" ".join(lines), steps, 2)


@family(
    "fence_posts", "train", "inclusive_counting",
    "An open line of length L with posts every s meters has L ÷ s + 1 posts; a closed loop has perimeter ÷ s posts. A "
    "gate turns the loop into an open line, and an inside fence that meets the boundary shares its two end posts.",
)  # fmt: skip
def _fence_posts(rng: random.Random, level: int) -> Draft | None:
    s, post = rng.choice([2, 3, 4, 5]), F(rng.randrange(30, 100), 4)
    w, h = s * rng.randint(5, 30), s * rng.randint(5, 30)
    perim, strands, wire = 2 * (w + h), rng.choice([2, 3, 4]), F(rng.randrange(10, 60), 20)
    lines = [
        f"A rectangular paddock measures {w} meters by {h} meters.",
        f"Posts go every {s} meters along the boundary, with a post at every corner.",
    ]
    steps = [Step("Perimeter (m)", f"2 × ({w} + {h})", F(perim))]
    if level == 0:
        fenced, posts = perim, perim // s
        steps.append(Step("Posts", f"{perim} ÷ {s}", F(posts)))
    elif level == 1:
        gate = s * rng.randint(1, 2)
        fenced = perim - gate
        posts = fenced // s + 1
        lines.append(
            f"A {gate}-meter gap is left in one side for a gate, with a post on each side of the gap and no wire across it."
        )
        steps += [
            Step("Fenced length (m)", f"{perim} − {gate}", F(fenced)),
            Step("Posts", f"{fenced} ÷ {s} + 1", F(posts)),
        ]
    else:
        fenced = perim + h
        posts = perim // s + h // s - 1
        lines.append(
            f"A straight inside fence {h} meters long splits the paddock in two, running from one {w}-meter side to "
            f"the other, with posts every {s} meters and its end posts shared with the boundary."
        )
        steps += [
            Step("Boundary posts", f"{perim} ÷ {s}", F(perim // s)),
            Step("Extra posts on the inside fence", f"{h} ÷ {s} − 1", F(h // s - 1)),
            Step("Posts", f"{perim // s} + {h // s - 1}", F(posts)),
            Step("Fenced length (m)", f"{perim} + {h}", F(fenced)),
        ]
    lines.append(
        f"Posts cost {usd(post)} each, and {strands} strands of wire run along every fenced meter at {usd(wire)} per "
        "meter of wire."
    )
    lines.append("How much do the posts and wire cost together, in dollars?")
    steps += [
        Step("Wire (m)", f"{strands} × {fenced}", F(strands * fenced)),
        Step("Cost of posts", f"{posts} × {usd(post)}", posts * post, True),
        Step("Cost of wire", f"{strands * fenced} × {usd(wire)}", strands * fenced * wire, True),
        Step("Total cost", f"{usd(posts * post)} + {usd(strands * fenced * wire)}", posts * post + strands * fenced * wire,
             True),
    ]  # fmt: skip
    return Draft(" ".join(lines), steps, 2)


@family(
    "average_speed", "train", "total_distance_over_total_time",
    "Average speed is total distance ÷ total time, stops included; it is not the mean of the speeds. Convert minutes "
    "to hours, and to find a missing speed, take the time the target average allows and subtract the time already used.",
)  # fmt: skip
def _average_speed(rng: random.Random, level: int) -> Draft | None:
    name = rng.choice(NAMES)
    speeds = [30, 36, 40, 45, 48, 50, 54, 60, 64, 72, 75, 80, 90, 96, 100]
    stop = rng.randrange(10, 50, 5)
    if level == 2:
        dist, v1, target = rng.randrange(30, 200, 5), rng.choice(speeds), rng.choice(range(30, 90, 2))
        allowed, out = F(2 * dist, target), F(dist, v1)
        back = allowed - out - F(stop, 60)
        if back <= 0 or not is_cents(dist / back) or not 20 <= dist / back <= 130:
            return None
        lines = [
            f"{name} drives {dist} km to a lake at {v1} km/h, spends {stop} minutes there and drives the same road back.",
            f"How fast, in km/h, must {name} drive back so that the average speed for the whole outing, including the "
            f"time at the lake, is {target} km/h?",
        ]
        steps = [
            Step("Total time allowed (h)", f"{2 * dist} ÷ {target}", allowed),
            Step("Time out (h)", f"{dist} ÷ {v1}", out),
            Step("Time at the lake (h)", f"{stop} ÷ 60", F(stop, 60)),
            Step("Time left for the way back (h)", f"{show(allowed)} − {show(out)} − {show(F(stop, 60))}", back),
            Step("Speed back (km/h)", f"{dist} ÷ {show(back)}", dist / back),
        ]
        return Draft(" ".join(lines), steps, 2)
    legs = []
    for _ in range(2 if level == 0 else 3):
        v, t = rng.choice(speeds), rng.randrange(15, 125, 5)
        if (v * t) % 60:
            return None
        legs.append((v * t // 60, v, t))
    dist, minutes = sum(d for d, _, _ in legs), sum(t for _, _, t in legs) + stop
    avg = F(dist * 60, minutes)
    if not is_cents(avg):
        return None
    (d1, v1, t1), (d2, v2, t2) = legs[0], legs[1]
    lines = [
        f"The car's fuel tank holds {rng.choice([40, 45, 50, 55, 60])} liters.",
        f"{name} drives {d1} km at a steady {v1} km/h, then stops for {stop} minutes to eat.",
        f"Next {name} covers {d2} km at {v2} km/h.",
    ]
    steps = [
        Step("Time on the first leg (min)", f"{d1} ÷ {v1} × 60", F(t1)),
        Step("Time on the second leg (min)", f"{d2} ÷ {v2} × 60", F(t2)),
    ]
    if level == 1:
        d3, v3, t3 = legs[2]
        lines.append(f"Finally {name} drives {t3} more minutes at {v3} km/h.")
        steps.append(Step("Distance on the last leg (km)", f"{v3} × {t3} ÷ 60", F(d3)))
    lines.append(f"What is {name}'s average speed for the whole trip, including the stop, in km/h?")
    steps += [
        Step("Total distance (km)", " + ".join(str(d) for d, _, _ in legs), F(dist)),
        Step("Total time (min)", " + ".join([str(t) for _, _, t in legs] + [str(stop)]), F(minutes)),
        Step("Average speed (km/h)", f"{dist} ÷ ({minutes} ÷ 60)", avg),
    ]
    return Draft(" ".join(lines), steps, 2)


@family(
    "overtime_pay", "train", "threshold_split",
    "Split the hours at the overtime threshold the problem names (per week or per day) before applying the multiplier; "
    "hours paid separately do not count toward it; take percentage deductions from gross pay.",
)  # fmt: skip
def _overtime_pay(rng: random.Random, level: int) -> Draft | None:
    name, wage, sat = rng.choice(NAMES), F(rng.randrange(56, 120), 4), rng.randint(3, 6)
    hours = [F(rng.randrange(12, 23), 2) if level else F(rng.randint(7, 11)) for _ in WEEKDAYS]
    total = sum(hours)
    if level < 2:
        extra = total - 40
        rule = "weekday hours beyond 40 in a week are paid at 1.5 times that rate"
        extra_step = Step("Overtime hours", f"{show(total)} − 40", extra)
    else:
        extra = sum(max(h - 8, F(0)) for h in hours)
        rule = "weekday hours beyond 8 in a single day are paid at 1.5 times that rate (there is no weekly limit)"
        extra_step = Step("Overtime hours", " + ".join(show(max(h - 8, F(0))) for h in hours), extra)
    regular, overtime = (total - extra) * wage, extra * wage * F(3, 2)
    if extra <= 0 or not (is_cents(overtime) and is_cents(regular)):
        return None
    worked = ", ".join(f"{show(h)} on {d}" for d, h in zip(WEEKDAYS, hours, strict=False))
    lines = [
        f"{name} earns {usd(wage)} per hour, and {rule}.",
        f"A coworker logged {rng.randint(30, 50)} hours this week.",
        f"This week {name} worked these hours: {worked}.",
        f"{name} also worked {sat} hours on Saturday, which are always paid at double the hourly rate and do not count "
        "toward any overtime limit.",
    ]
    gross = regular + overtime + sat * wage * 2
    steps = [
        Step("Weekday hours", " + ".join(show(h) for h in hours), total),
        extra_step,
        Step("Regular pay", f"{show(total - extra)} × {usd(wage)}", regular, True),
        Step("Overtime pay", f"{show(extra)} × {usd(wage)} × 1.5", overtime, True),
        Step("Saturday pay", f"{sat} × {usd(wage)} × 2", sat * wage * 2, True),
        Step("Gross pay", f"{usd(regular)} + {usd(overtime)} + {usd(sat * wage * 2)}", gross, True),
    ]
    if level == 0:
        lines.append(f"What is {name}'s gross pay for the week, in dollars?")
        return Draft(" ".join(lines), steps, 2)
    rate, dues = rng.choice([10, 12, 15, 18, 20]), F(rng.randrange(1000, 3000, 25), 100)
    withheld = round_cents(gross * rate / 100)
    lines.append(
        f"{rate}% of the gross pay is withheld for tax, rounded to the nearest cent, and a flat {usd(dues)} union fee "
        "is deducted."
    )
    lines.append(f"What is {name}'s take-home pay for the week, in dollars?")
    steps += [
        Step(f"Tax withheld at {rate}%, rounded", f"{usd(gross)} × {show(F(rate, 100))}", withheld, True),
        Step("Take-home pay", f"{usd(gross)} − {usd(withheld)} − {usd(dues)}", gross - withheld - dues, True),
    ]
    return Draft(" ".join(lines), steps, 2)


@family(
    "compound_interest", "train", "round_each_period",
    "Each period's interest is earned on the balance at that time, earlier interest included, at the rate for that "
    "period (half the yearly rate for six months). Round the balance to the cent every period when the bank does, "
    "and apply deposits and withdrawals at the times given.",
)  # fmt: skip
def _compound_interest(rng: random.Random, level: int) -> Draft | None:
    name = rng.choice(NAMES)
    balance = F(rng.randrange(1000, 9000, 50))
    rate = rng.choice([F(2), F(5, 2), F(3), F(7, 2), F(4), F(9, 2), F(5), F(11, 2), F(6)])
    deposit = F(rng.randrange(200, 1500, 50)) if level >= 1 else F(0)
    withdraw = F(rng.randrange(300, 1200, 50)) if level == 1 else F(0)
    half = level == 2
    periods, per_rate = (4, rate / 2) if half else (3 + level, rate)
    lines = [
        f"{name} puts {usd(balance)} into a savings account that pays {pct(rate)} interest per year, "
        + ("credited every six months at half that rate." if half else "compounded once a year."),
        "The bank rounds the balance to the nearest cent every time interest is added.",
    ]
    if deposit:
        lines.append(f"At the start of the second year {name} adds {usd(deposit)}.")
    if withdraw:
        lines.append(
            f"Right after the interest is added at the end of the third year, {name} takes out {usd(withdraw)}."
        )
    lines.append(f"What is the balance at the end of year {2 if half else periods}, in dollars?")
    steps = []
    for period in range(1, periods + 1):
        label = f"half-year {period}" if half else f"year {period}"
        if deposit and period == (3 if half else 2):
            steps.append(
                Step("Balance after the deposit", f"{usd(balance)} + {usd(deposit)}", balance + deposit, True)
            )
            balance += deposit
        grown = round_cents(balance * (100 + per_rate) / 100)
        steps.append(Step(f"Balance after {label}", f"{usd(balance)} × {show((100 + per_rate) / 100)}, rounded", grown,
                          True))  # fmt: skip
        balance = grown
        if withdraw and period == 3:
            steps.append(Step("Balance after the withdrawal", f"{usd(balance)} − {usd(withdraw)}", balance - withdraw,
                              True))  # fmt: skip
            balance -= withdraw
    return Draft(" ".join(lines), steps, 2)


@family(
    "recipe_scaling", "train", "round_up_whole_packages",
    "Work out the servings needed, scale each ingredient by servings needed ÷ recipe servings, subtract what is "
    "already at home, then round each package count up and multiply the rounded count by the package price.",
)  # fmt: skip
def _recipe_scaling(rng: random.Random, level: int) -> Draft | None:
    name, dish = rng.choice(NAMES), rng.choice(DISHES)
    serves, guests = rng.choice([4, 6, 8, 10, 12]), rng.randrange(15, 90, 5)
    per = rng.choice([F(3, 2), F(2)]) if level == 2 else F(1)
    servings = guests * per
    flour, eggs, sugar = rng.randrange(150, 650, 25), rng.randint(2, 5), rng.randrange(50, 300, 25)
    scale = servings / serves
    need, home = flour * scale, rng.randrange(100, 900, 50)
    bag, bag_price = rng.choice([500, 1000, 1500, 2000]), F(rng.randrange(150, 600, 5), 100)
    to_buy = need - home
    if scale.denominator == 1 or need.denominator != 1 or to_buy <= 0 or to_buy % bag == 0:
        return None
    bags = math.ceil(to_buy / bag)
    eat = f" and expects each guest to eat {show(per)} servings" if level == 2 else ""
    lines = [
        f"A recipe for {dish} that serves {serves} uses {flour} grams of flour, {sugar} grams of sugar and {eggs} eggs.",
        f"{name} is cooking for {guests} guests{eat}, and scales the recipe exactly.",
        f"{name} already has {home} grams of flour at home. Flour is sold only in {bag}-gram bags at {usd(bag_price)} "
        "per bag.",
    ]
    steps = [Step("Servings needed", f"{guests} × {show(per)}", servings)] if level == 2 else []
    steps += [
        Step("Scale factor", f"{show(servings)} ÷ {serves}", scale),
        Step("Flour needed (g)", f"{flour} × {show(scale)}", need),
        Step("Flour to buy (g)", f"{show(need)} − {home}", to_buy),
        Step("Bags of flour", f"{show(to_buy)} ÷ {bag}, rounded up", F(bags)),
        Step("Cost of flour", f"{bags} × {usd(bag_price)}", bags * bag_price, True),
    ]
    if level == 0:
        lines.append(f"How much does {name} spend on flour, in dollars?")
        return Draft(" ".join(lines), steps, 2)
    egg_need = math.ceil(eggs * scale)
    cartons, carton_price = math.ceil(F(egg_need, 12)), F(rng.randrange(250, 600, 5), 100)
    lines.append(
        f"Eggs come in cartons of 12 at {usd(carton_price)}, and a part of an egg is rounded up to a whole egg."
    )
    lines.append(f"How much does {name} spend on flour and eggs, in dollars?")
    steps += [
        Step("Eggs needed", f"{eggs} × {show(scale)}, rounded up", F(egg_need)),
        Step("Egg cartons", f"{egg_need} ÷ 12, rounded up", F(cartons)),
        Step("Cost of eggs", f"{cartons} × {usd(carton_price)}", cartons * carton_price, True),
        Step("Total cost", f"{usd(bags * bag_price)} + {usd(cartons * carton_price)}",
             bags * bag_price + cartons * carton_price, True),
    ]  # fmt: skip
    return Draft(" ".join(lines), steps, 2)


@family(
    "rental_days", "train", "inclusive_day_count",
    "A rental from one date to another with both days included lasts (difference + 1) days; when the dates cross a "
    "month, use each month's real length. Price whole weeks first when a weekly rate is offered, and count weekend "
    "days from the weekday the rental starts on.",
)  # fmt: skip
def _rental_days(rng: random.Random, level: int) -> Draft | None:
    name, thing = rng.choice(NAMES), rng.choice(RENTALS)
    start = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    days = rng.randint(9, 26)
    end = start + timedelta(days=days - 1)
    if start.month == end.month:
        return None
    daily = F(rng.randrange(1800, 9000, 25), 100)
    when = f"from {start:%A}, {start:%B} {start.day}, 2025" if level == 2 else f"from {start:%B} {start.day}"
    lines = [
        f"{name} rents a {thing} {when} to {end:%B} {end.day}, 2025, and pays for both the first and the last day."
    ]
    steps = day_count_steps(start, end)
    if level == 0:
        later = F(math.floor(daily * F(4, 5) * 4), 4)
        lines.append(f"Each of the first 7 days costs {usd(daily)}, and every later day costs {usd(later)}.")
        steps.append(Step("Rental cost", f"7 × {usd(daily)} + {days - 7} × {usd(later)}", 7 * daily + (days - 7) * later,
                          True))  # fmt: skip
    elif level == 1:
        week = F(math.floor(daily * 6 * 4), 4)
        weeks, extra = divmod(days, 7)
        lines.append(
            f"Each full 7 days costs {usd(week)}, and each leftover day costs {usd(daily)}. A refundable deposit of "
            f"{usd(F(rng.randrange(100, 400, 50)))} is paid back when the {thing} is returned."
        )
        steps += [
            Step("Full weeks", f"{days} ÷ 7, whole weeks only", F(weeks)),
            Step("Leftover days", f"{days} − {weeks} × 7", F(extra)),
            Step("Rental cost", f"{weeks} × {usd(week)} + {extra} × {usd(daily)}", weeks * week + extra * daily, True),
        ]
    else:
        extra = F(rng.randrange(500, 2500, 25), 100)
        weekend = sum((start + timedelta(days=i)).weekday() >= 5 for i in range(days))
        lines.append(f"Every day costs {usd(daily)}, and each Saturday and Sunday costs {usd(extra)} more.")
        steps += [
            Step("Saturdays and Sundays", f"weekend days from {start:%a %b} {start.day} to {end:%a %b} {end.day}",
                 F(weekend)),
            Step("Rental cost", f"{days} × {usd(daily)} + {weekend} × {usd(extra)}", days * daily + weekend * extra, True),
        ]  # fmt: skip
    lines.append(f"How much does the rental itself cost {name}, in dollars?")
    return Draft(" ".join(lines), steps, 2)


@family(
    "tiered_billing", "train", "marginal_tiers",
    "Usage is the end reading minus the start reading, adding the full dial when the meter rolls over. Charge each "
    "tier's rate only on the kWh inside that tier, and apply a percentage only to the part of the bill it names.",
)  # fmt: skip
def _tiered_billing(rng: random.Random, level: int) -> Draft | None:
    name, usage = rng.choice(NAMES), rng.randint(320, 800)
    fixed = F(rng.randrange(800, 2000, 25), 100)
    first = rng.randint(99200, 99950) if level == 2 else rng.randint(10000, 89999)
    last = (first + usage) % 100000
    if (level == 2) != (first + usage >= 100000):
        return None
    rates = [F(c, 100) for c in sorted(rng.sample(range(9, 31), 3))]
    lines = [
        f"Last month {name} used {rng.randint(150, 800)} kWh.",
        f"{name}'s electricity meter read {first:05d} kWh at the start of this month and {last:05d} kWh at the end.",
        f"The utility charges {usd(rates[0])} per kWh for the first 100 kWh, {usd(rates[1])} per kWh for the next 200 "
        f"kWh and {usd(rates[2])} per kWh above 300 kWh, plus a fixed {usd(fixed)} monthly fee.",
    ]
    if level == 2:
        lines.insert(2, "The meter has five digits and rolls over from 99999 to 00000.")
        steps = [Step("Usage (kWh)", f"(100000 − {first}) + {last}", F(usage))]
    else:
        steps = [Step("Usage (kWh)", f"{last} − {first}", F(usage))]
    tiers = [100 * rates[0], 200 * rates[1], (usage - 300) * rates[2]]
    steps += [
        Step("Charge for kWh 1 to 100", f"100 × {usd(rates[0])}", tiers[0], True),
        Step("Charge for kWh 101 to 300", f"200 × {usd(rates[1])}", tiers[1], True),
        Step("Charge for kWh above 300", f"{usage - 300} × {usd(rates[2])}", tiers[2], True),
        Step("Energy charge", " + ".join(usd(t) for t in tiers), sum(tiers), True),
    ]
    parts = [sum(tiers), fixed]
    if level >= 1:
        rate = rng.choice([F(5), F(6), F(8), F(15, 2), F(10)])
        tax = round_cents(sum(tiers) * rate / 100)
        lines.append(
            f"A {pct(rate)} tax applies to the energy charge only, not the fixed fee, rounded to the nearest cent."
        )
        steps.append(Step(f"Tax at {pct(rate)}, rounded", f"{usd(sum(tiers))} × {show(rate / 100)}", tax, True))
        parts.append(tax)
    lines.append(f"What is {name}'s bill for this month, in dollars?")
    steps.append(Step("Bill", " + ".join(usd(p) for p in parts), sum(parts), True))
    return Draft(" ".join(lines), steps, 2)


# Held-out families.


@family(
    "paint_cans", "heldout", "area_minus_openings",
    "Wall area is the room's perimeter × wall height minus every door and window. Multiply by the coats, add the "
    "waste allowance, divide by the coverage, round each product's cans up, then apply any can deal to that product.",
)  # fmt: skip
def _paint_cans(rng: random.Random, level: int) -> Draft | None:
    name = rng.choice(NAMES)
    length, width = F(rng.randint(6, 16), 2), F(rng.randint(6, 14), 2)
    height = rng.choice([F(12, 5), F(5, 2), F(27, 10), F(3)])
    doors, windows, coverage = rng.randint(1, 2), rng.randint(1, 3), rng.choice([8, 10, 12])
    can, price = rng.choice([F(5, 2), F(4), F(5)]), F(rng.randrange(1800, 6000, 25), 100)
    perim = 2 * (length + width)
    walls = perim * height
    openings = doors * F(189, 100) + windows * F(9, 5)
    liters = (walls - openings) * 2 * F(11, 10) / coverage
    if (liters / can).denominator == 1:
        return None
    cans = math.ceil(liters / can)
    lines = [
        f"{name} is painting the walls of a room {show(length)} m long and {show(width)} m wide, with walls "
        f"{show(height)} m high.",
        f"The room has {plural(doors, 'door', 'doors')} of 0.9 m by 2.1 m and {plural(windows, 'window', 'windows')} "
        "of 1.2 m by 1.5 m, and these are not painted.",
        f"The walls get 2 coats. One liter of wall paint covers {coverage} square meters, and {name} buys 10% more "
        f"paint than the exact amount to allow for waste. Wall paint comes in {show(can)}-liter cans"
        + (f" at {usd(price)} per can." if level else "."),
    ]
    steps = [
        Step("Perimeter (m)", f"2 × ({show(length)} + {show(width)})", perim),
        Step("Wall area (m²)", f"{show(perim)} × {show(height)}", walls),
        Step("Door and window area (m²)", f"{doors} × 1.89 + {windows} × 1.8", openings),
        Step("Wall paint with waste (L)", f"({show(walls)} − {show(openings)}) × 2 × 1.1 ÷ {coverage}", liters),
        Step("Wall paint cans", f"{show(liters)} ÷ {show(can)}, rounded up", F(cans)),
    ]
    if level == 0:
        lines.append(f"How many cans of wall paint does {name} buy?")
        return Draft(" ".join(lines), steps, 0)
    paid = cans - cans // 3 if level == 2 else cans
    if level == 2:
        lines.append("Wall paint is on offer: of the wall paint cans bought, every third one costs nothing.")
        steps.append(Step("Wall paint cans paid for", f"{cans} − {cans} ÷ 3 (whole groups)", F(paid)))
    cover2, can2, price2 = rng.choice([6, 8, 9]), rng.choice([F(1), F(5, 2)]), F(rng.randrange(1200, 4000, 25), 100)
    ceiling = length * width * F(11, 10) / cover2
    if (ceiling / can2).denominator == 1:
        return None
    cans2 = math.ceil(ceiling / can2)
    lines.append(
        f"The ceiling gets one coat of ceiling paint, which covers {cover2} square meters per liter, also with 10% "
        f"extra, and comes in {show(can2)}-liter cans at {usd(price2)} per can."
    )
    lines.append(f"How much does {name} spend on paint, in dollars?")
    steps += [
        Step("Ceiling paint with waste (L)", f"{show(length)} × {show(width)} × 1.1 ÷ {cover2}", ceiling),
        Step("Ceiling paint cans", f"{show(ceiling)} ÷ {show(can2)}, rounded up", F(cans2)),
        Step("Total cost", f"{paid} × {usd(price)} + {cans2} × {usd(price2)}", paid * price + cans2 * price2, True),
    ]
    return Draft(" ".join(lines), steps, 2)


@family(
    "round_robin", "heldout", "pair_counting",
    "In a round robin every pair of teams meets once, n(n − 1) ÷ 2 games. Add the knockout games played after it. "
    "Breaks fall between consecutive games, one fewer than the games, and a longer break replaces a regular one.",
)  # fmt: skip
def _round_robin(rng: random.Random, level: int) -> Draft | None:
    league = rng.choice(LEAGUES)
    if level == 0:
        n1, n2 = rng.randint(4, 10), rng.randint(4, 10)
        g1, g2 = n1 * (n1 - 1) // 2, n2 * (n2 - 1) // 2
        lines = [
            f"A {league} tournament splits its teams into a group of {n1} and a group of {n2}, and inside each group "
            "every team plays every other team once.",
            "The top 2 teams of each group then play two semifinals, a final and a match for third place.",
            f"Group games last {rng.choice([30, 40, 45, 60])} minutes.",
            "How many games are played in the whole tournament?",
        ]
        steps = [
            Step("Games in the first group", f"{n1} × {n1 - 1} ÷ 2", F(g1)),
            Step("Games in the second group", f"{n2} × {n2 - 1} ÷ 2", F(g2)),
            Step("Games in total", f"{g1} + {g2} + 4", F(g1 + g2 + 4)),
        ]
        return Draft(" ".join(lines), steps, 0)
    n, length, pause = rng.randint(5, 12), rng.randrange(20, 65, 5), rng.randrange(5, 20)
    long_break = rng.choice([30, 40, 45, 60, 75])
    group = n * (n - 1) // 2
    games = group + (4 if level == 2 else 0)
    lines = [
        f"In a one-day {league} event, {n} teams each meet every other team once, and all games are played one after "
        "another on a single court.",
        f"Each game lasts {length} minutes, with a {pause}-minute pause between one game and the next.",
    ]
    steps = [Step("Round-robin games", f"{n} × {n - 1} ÷ 2", F(group))]
    if level == 1:
        after = rng.randint(2, group - 1)
        lines.append(f"After game {after}, a {long_break}-minute lunch break takes the place of the usual pause.")
    else:
        lines.append(
            "After the round robin, the top 4 teams play two semifinals, a match for third place and then the final "
            "on the same court. The same pause separates every two consecutive games across both stages, except that "
            f"a {long_break}-minute ceremony takes the place of the pause before the final."
        )
        steps.append(Step("Games in total", f"{group} + 4", F(games)))
    lines.append("How many minutes pass from the start of the first game to the end of the last one?")
    total = games * length + (games - 2) * pause + long_break
    steps += [
        Step("Playing time (min)", f"{games} × {length}", F(games * length)),
        Step("Regular pauses", f"{games} − 1 − 1", F(games - 2)),
        Step("Total time (min)", f"{games * length} + {games - 2} × {pause} + {long_break}", F(total)),
    ]
    return Draft(" ".join(lines), steps, 0)


@family(
    "weighted_grade", "heldout", "weighted_average",
    "Drop the lowest score before averaging when the rule says so. The course grade is the sum of weight × category "
    "average; to find a needed score, subtract the known weighted parts and divide by the remaining weight, applying "
    "any replacement rule that the needed score would trigger.",
)  # fmt: skip
def _weighted_grade(rng: random.Random, level: int) -> Draft | None:
    name, course = rng.choice(NAMES), rng.choice(COURSES)
    wh, wm, wf = rng.choice([(20, 30, 50), (25, 35, 40), (15, 35, 50), (30, 30, 40), (10, 40, 50), (20, 25, 55)])
    labs, midterm = [rng.randint(55, 100) for _ in range(5)], rng.randint(45, 90)
    kept = sorted(labs)[1:]
    lab_avg = F(sum(kept), 4)
    lab_part, mid_part = lab_avg * wh / 100, F(midterm * wm, 100)
    lines = [
        f"In {name}'s {course} course, the lab average counts {wh}%, the midterm {wm}% and the final exam {wf}%.",
        f"The lowest lab score is dropped, and {name} missed {rng.randint(1, 6)} lectures, which are not graded.",
        f"{name}'s lab scores are {', '.join(map(str, labs))}, and the midterm score is {midterm}.",
    ]
    steps = [
        Step("Sum of the lab scores kept", f"{sum(labs)} − {min(labs)}", F(sum(kept))),
        Step("Lab average", f"{sum(kept)} ÷ 4", lab_avg),
        Step("Weighted lab part", f"{show(lab_avg)} × {show(F(wh, 100))}", lab_part),
    ]
    if level == 0:
        final = rng.randint(45, 99)
        grade = lab_part + mid_part + F(final * wf, 100)
        if not is_cents(grade):
            return None
        lines.append(f"{name} scores {final} on the final exam. What is {name}'s course grade, in percent?")
        steps += [
            Step("Weighted midterm part", f"{midterm} × {show(F(wm, 100))}", mid_part),
            Step("Weighted final part", f"{final} × {show(F(wf, 100))}", F(final * wf, 100)),
            Step("Course grade", f"{show(lab_part)} + {show(mid_part)} + {show(F(final * wf, 100))}", grade),
        ]
        return Draft(" ".join(lines), steps, 2)
    target = rng.choice([70, 75, 80, 85, 90])
    needed = (target - lab_part - mid_part) / F(wf, 100)
    steps += [
        Step("Weighted midterm part", f"{midterm} × {show(F(wm, 100))}", mid_part),
        Step(
            "Final exam score needed" + (" without the replacement" if level == 2 else ""),
            f"({target} − {show(lab_part)} − {show(mid_part)}) ÷ {show(F(wf, 100))}",
            needed,
        ),
    ]
    if level == 2:
        if needed <= midterm:
            return None
        lines.append(
            "If the final exam score is higher than the midterm score, the final exam score also replaces the midterm "
            "score."
        )
        needed = (target - lab_part) / F(wm + wf, 100)
        steps.append(Step("Needed score with the replacement", f"({target} − {show(lab_part)}) ÷ {show(F(wm + wf, 100))}",
                          needed))  # fmt: skip
    if not (0 < needed <= 100 and is_cents(needed)):
        return None
    lines.append(f"What score does {name} need on the final exam to finish with a course grade of exactly {target}?")
    return Draft(" ".join(lines), steps, 2)


@family(
    "timezone_flight", "heldout", "clock_time_zones",
    "Convert every clock time to one time zone, such as UTC, before subtracting, using half-hour offsets exactly; "
    "shift by 24 hours when a time falls on another date, and leave the layover out of the time in the air.",
)  # fmt: skip
def _timezone_flight(rng: random.Random, level: int) -> Draft | None:
    name = rng.choice(NAMES)
    towns = rng.sample(TOWNS, 3)
    offsets = rng.sample(WHOLE_HOUR_ZONES if level < 2 else WHOLE_HOUR_ZONES + ODD_ZONES * 3, 3)
    if level == 2 and not any(o % 60 for o in offsets):
        return None
    day = date(2025, 1, 1) + timedelta(days=rng.randint(0, 360))
    legs = [rng.randrange(80, 660, 5) for _ in range(1 if level == 0 else 2)]
    start = rng.randrange(0, 1440, 5) - offsets[0]
    times = [start, start + legs[0]]
    if level:
        leave = times[1] + rng.randrange(45, 240, 5)
        times += [leave, leave + legs[1]]
    zones = [0, 1] if level == 0 else [0, 1, 1, 2]
    shifts = [(t + offsets[z]) // 1440 for t, z in zip(times, zones, strict=False)]
    if (level == 0 and shifts[1] == 0) or min(shifts) < -1 or max(shifts) > 1:
        return None

    def stamp(i: int) -> str:
        when = day + timedelta(days=shifts[i])
        return f"{hhmm(times[i] + offsets[zones[i]])} local time on {when:%B} {when.day}"

    def to_utc(i: int, place: str) -> Step:
        local = (times[i] + offsets[zones[i]]) % 1440
        expr = f"{local} + ({shifts[i]}) × 1440 − ({offsets[zones[i]]})"
        return Step(f"{place}, minutes after 00:00 UTC on {day:%B} {day.day}", expr, F(times[i]))

    if level == 0:
        lines = [
            f"{name} flies from {towns[0]} ({utc(offsets[0])}) to {towns[1]} ({utc(offsets[1])}).",
            f"The plane leaves {towns[0]} at {stamp(0)} and lands in {towns[1]} at {stamp(1)}.",
            "How many minutes does the flight take?",
        ]
        steps = [
            to_utc(0, f"Departure from {towns[0]}"),
            to_utc(1, f"Arrival in {towns[1]}"),
            Step("Flight time (min)", f"{times[1]} − ({times[0]})", F(legs[0])),
        ]
        return Draft(" ".join(lines), steps, 0)
    lines = [
        f"{name} flies from {towns[0]} ({utc(offsets[0])}) to {towns[2]} ({utc(offsets[2])}), changing planes in "
        f"{towns[1]} ({utc(offsets[1])}).",
        f"The first plane leaves {towns[0]} at {stamp(0)} and lands in {towns[1]} at {stamp(1)}.",
        f"The second plane leaves {towns[1]} at {stamp(2)} and lands in {towns[2]} at {stamp(3)}.",
        f"How many minutes does {name} spend in the air in total?",
    ]
    steps = [
        to_utc(0, f"Departure from {towns[0]}"),
        to_utc(1, f"Arrival in {towns[1]}"),
        Step("First flight (min)", f"{times[1]} − ({times[0]})", F(legs[0])),
        to_utc(2, f"Departure from {towns[1]}"),
        to_utc(3, f"Arrival in {towns[2]}"),
        Step("Second flight (min)", f"{times[3]} − ({times[2]})", F(legs[1])),
        Step("Time in the air (min)", f"{legs[0]} + {legs[1]}", F(sum(legs))),
    ]
    return Draft(" ".join(lines), steps, 0)


@family(
    "theater_rows", "heldout", "arithmetic_series",
    "Row k holds first + (k − 1) × step seats. A block of rows is an arithmetic series, (first row + last row) × "
    "number of rows ÷ 2, rows a to b count b − a + 1 rows, and closed rows come off before a share is sold.",
)  # fmt: skip
def _theater_rows(rng: random.Random, level: int) -> Draft | None:
    first, step, rows = rng.randint(12, 30), rng.randint(1, 4), rng.randint(16, 32)
    front = rng.randint(3, rows // 3)
    p1, p2 = F(rng.randrange(60, 190), 2), F(rng.randrange(30, 110), 2)

    def seats(k: int) -> int:
        return first + (k - 1) * step

    def block(lo: int, hi: int) -> int:
        return (seats(lo) + seats(hi)) * (hi - lo + 1) // 2

    if p2 >= p1:
        return None
    premium, standard = block(1, front), block(front + 1, rows)
    lines = [
        f"The first row of a concert hall has {first} seats, and each row after it has {step} more "
        f"{'seat' if step == 1 else 'seats'} than the row in front. The hall has {rows} rows.",
        f"Seats in rows 1 to {front} sell for {usd(p1)} each, and seats in the other rows for {usd(p2)} each.",
    ]
    steps = [
        Step(f"Seats in row {front}", f"{first} + {front - 1} × {step}", F(seats(front))),
        Step(f"Seats in rows 1 to {front}", f"({first} + {seats(front)}) × {front} ÷ 2", F(premium)),
        Step(f"Seats in row {front + 1}", f"{first} + {front} × {step}", F(seats(front + 1))),
        Step(f"Seats in row {rows}", f"{first} + {rows - 1} × {step}", F(seats(rows))),
        Step(f"Seats in rows {front + 1} to {rows}", f"({seats(front + 1)} + {seats(rows)}) × {rows - front} ÷ 2",
             F(standard)),
    ]  # fmt: skip
    open_seats = standard
    if level == 2:
        lo = rng.randint(front + 2, rows - 3)
        hi = rng.randint(lo + 1, min(lo + 4, rows - 1))
        open_seats = standard - block(lo, hi)
        lines.append(f"Rows {lo} to {hi} are closed for a camera platform.")
        steps += [
            Step(f"Seats in rows {lo} to {hi}", f"({seats(lo)} + {seats(hi)}) × {hi - lo + 1} ÷ 2", F(block(lo, hi))),
            Step("Other seats on sale", f"{standard} − {block(lo, hi)}", F(open_seats)),
        ]
    sold = open_seats
    if level:
        share = rng.choice([40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95])
        if (open_seats * share) % 100:
            return None
        sold = open_seats * share // 100
        lines.append(f"All seats in rows 1 to {front} are sold, but only {share}% of the other seats on sale are.")
        steps.append(Step("Other seats sold", f"{open_seats} × {show(F(share, 100))}", F(sold)))
    else:
        lines.append("Every seat is sold.")
    lines.append("How much money do the tickets bring in, in dollars?")
    steps.append(Step("Ticket income", f"{premium} × {usd(p1)} + {sold} × {usd(p2)}", premium * p1 + sold * p2, True))
    return Draft(" ".join(lines), steps, 2)


@family(
    "dosage", "heldout", "unit_conversion_per_dose",
    "Turn pounds and ounces into pounds (16 ounces per pound), then into kilograms (divide by 2.2), before using a "
    "per-kilogram dose; cap the daily total, split it into doses, and turn milligrams into milliliters with the "
    "mg-per-5-mL strength.",
)  # fmt: skip
def _dosage(rng: random.Random, level: int) -> Draft | None:
    kg = F(5 * rng.choice([n for n in range(7, 33) if n % 4]), 4)
    pounds = kg * F(11, 5)
    whole, ounces = int(pounds), (pounds - int(pounds)) * 16
    dose, per_day = rng.choice([10, 12, 15, 20, 25, 30, 40, 45, 50]), rng.choice([2, 3, 4])
    strength, daily = rng.choice([100, 120, 125, 160, 200, 250]), kg * dose
    lines = [
        f"A child weighs {whole} pounds {show(ounces)} ounces; 1 pound is 16 ounces and 1 kg is 2.2 pounds.",
        f"The doctor prescribes {dose} mg of a medicine per kilogram of body weight per day, given in {per_day} equal "
        "doses.",
    ]
    steps = [
        Step("Weight (lb)", f"{whole} + {show(ounces)} ÷ 16", pounds),
        Step("Weight (kg)", f"{show(pounds)} ÷ 2.2", kg),
        Step("Daily amount (mg)", f"{show(kg)} × {dose}", daily),
    ]
    if level >= 1:
        cap = int(daily * rng.choice([F(7, 10), F(4, 5), F(9, 10), F(6, 5)])) // 50 * 50
        if cap <= 0:
            return None
        lines.append(f"The daily total must never exceed {cap} mg.")
        steps.append(
            Step("Daily amount after the limit (mg)", f"smaller of {show(daily)} and {cap}", min(daily, F(cap)))
        )
        daily = min(daily, F(cap))
    each = daily / per_day
    steps.append(Step("Each dose (mg)", f"{show(daily)} ÷ {per_day}", each))
    if level == 0:
        if not is_cents(each):
            return None
        lines.append("How many milligrams are in each dose?")
        return Draft(" ".join(lines), steps, 2)
    ml = each / strength * 5
    lines.append(f"The liquid form contains {strength} mg in every 5 mL.")
    steps.append(Step("Each dose (mL)", f"{show(each)} ÷ {strength} × 5", ml))
    if level == 1:
        if not is_cents(ml):
            return None
        lines.append("How many milliliters is each dose?")
        return Draft(" ".join(lines), steps, 2)
    bottle = rng.choice([100, 120, 150, 200, 250])
    days = math.floor(bottle / (ml * per_day))
    if days < 1 or (bottle / (ml * per_day)).denominator == 1:
        return None
    lines.append(f"A bottle holds {bottle} mL. For how many full days of treatment does one bottle last?")
    steps += [
        Step("Milliliters per day", f"{show(ml)} × {per_day}", ml * per_day),
        Step("Full days per bottle", f"{bottle} ÷ {show(ml * per_day)}, rounded down", F(days)),
    ]
    return Draft(" ".join(lines), steps, 0)


def _item(fam: Family, idx: int, level: int, draft: Draft) -> dict:
    *inter, final = draft.steps
    if (final.value * 10**draft.decimals).denominator != 1 or final.value <= 0:
        raise ValueError(f"{fam.name} item {idx}: answer {final.value} has more than {draft.decimals} decimals")
    answer = show(final.value, money=draft.decimals == 2)
    body = "\n".join(f"{s.name}: {s.expr} = {show(s.value, s.money)}" for s in draft.steps)
    return {
        "id": f"math_{fam.name}_{idx:03d}",
        "family": fam.name,
        "split": fam.split,
        "difficulty": LEVELS[level],
        "trap": fam.trap,
        "question": draft.question,
        "answer": answer,
        "decimals": draft.decimals,
        "intermediates": [[s.name, show(s.value, s.money)] for s in inter],
        "solution": f"{body}\n<answer>{answer}</answer>",
        "pitfall": fam.pitfall,
    }


def build_family(fam: Family, n: int = ITEMS_PER_FAMILY) -> list[dict]:
    """`n` distinct items of one family, levels cycling easy, medium, hard; the same seed gives the same items."""
    rng = random.Random(f"{SEED}:{fam.name}")
    items, seen = [], set()
    for idx in range(n):
        level = idx % len(LEVELS)
        for _ in range(MAX_TRIES):
            draft = fam.draw(rng, level)
            if draft is not None and draft.question not in seen:
                break
        else:
            raise RuntimeError(f"{fam.name}: no new valid item at level {LEVELS[level]} in {MAX_TRIES} tries")
        seen.add(draft.question)
        items.append(_item(fam, idx, level, draft))
    return items


def build_items(split: str | None = None) -> list[dict]:
    """Every item of every family (training families first), or only those of `split` ("train" or "heldout")."""
    return [item for fam in FAMILIES.values() if split in (None, fam.split) for item in build_family(fam)]


def prompt_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
