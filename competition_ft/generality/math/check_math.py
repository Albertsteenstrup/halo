"""Decide whether a final answer equals the reference answer of a public math item (GSM8K, MATH), with no judge model.

Both answers are cleaned of LaTeX layout, units and currency, then compared part by part (interval, tuple, list,
matrix). Two parts are equal when their text matches or when they evaluate to the same number: exactly for rationals,
within 1e-9 otherwise. Letters are variables, tried at two fixed points. The score is binary. Stdlib only.
"""

from __future__ import annotations

import cmath
import math
import random
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from competition_ft.generality.math.check import extract_answer

TOLERANCE = 1e-9
TRIALS = 2
MAX_ROOT_DEGREE = 10_000
MAX_POWER_BITS = 100_000
_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\b")
_UNICODE = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "π": "\\pi ",
        "√": "\\sqrt ",
        "∞": "\\infty ",
        "∪": "\\cup ",
        "°": "",
        "²": "^2",
        "³": "^3",
    }
)
_TEXT_RE = re.compile(r"\\(?:text(?:bf|it|rm|normal)?|mbox|math(?:rm|bf))\s*\{([^{}]*)\}(\s*\^\s*(?:\{\d\}|\d))?")
_COMMAND_RE = re.compile(r"\\\\|\\([a-zA-Z]+|[^a-zA-Z])")
_DROPPED = frozenset(
    ["left", "right", "displaystyle", "limits", "degree", "quad", "qquad", "!", ",", ";", ":", " ", "$", "%"]
    + ["(", ")", "[", "]"]
)
_RENAMED = {
    "dfrac": "\\frac",
    "tfrac": "\\frac",
    "cfrac": "\\frac",
    "dbinom": "\\binom",
    "tbinom": "\\binom",
    "cdot": "*",
    "times": "*",
    "div": "/",
}
_FUNCTIONS = {
    "sin": cmath.sin,
    "cos": cmath.cos,
    "tan": cmath.tan,
    "cot": lambda z: 1 / cmath.tan(z),
    "sec": lambda z: 1 / cmath.cos(z),
    "csc": lambda z: 1 / cmath.sin(z),
    "ln": cmath.log,
    "log": cmath.log10,
    "arcsin": cmath.asin,
    "arccos": cmath.acos,
    "arctan": cmath.atan,
}
_NAMES = "|".join(sorted([*_FUNCTIONS, "sqrt", "pi", "infty"], key=len, reverse=True))
_BARE_NAME_RE = re.compile(rf"(?<![\\a-zA-Z])({_NAMES})(?![a-zA-Z])")
_UNIT_WORDS_RE = re.compile(r"(?<=[\d)}])(?:\s+[a-zA-Z]{2,}\.?)+(?:\s*\^\s*\{?\d\}?)?$")
_THOUSANDS_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_ASSIGNMENT_RE = re.compile(r"[a-zA-Z](?:\([a-zA-Z]\))?\s*(?:=|\\in(?![a-zA-Z]))")
_MATRIX_RE = re.compile(r"\\begin\{([pbvBV]?matrix)\}(.*)\\end\{\1\}", re.DOTALL)
_WORD_RE = re.compile(r"\(?\s*[a-zA-Z][a-zA-Z\s]*\)?")
_TOKEN_RE = re.compile(r"(\d+\.\d*|\.\d+|\d+)|\\([a-zA-Z]+)|(\S)")

Number = Fraction | float | complex


def last_boxed(text: str) -> str | None:
    """The content of the last `\\boxed{...}` or `\\fbox{...}` of `text` with its braces matched, or None.

    `\\boxed 7` without braces gives the token up to the next space or `$`.
    """
    found = list(_BOXED_RE.finditer(text))
    if not found:
        return None
    rest = text[found[-1].end() :]
    if not rest.lstrip().startswith("{"):
        token = re.match(r"\s*([^\s$]+)", rest)
        return token.group(1) if token else None
    depth = 0
    start = rest.index("{")
    for pos in range(start, len(rest)):
        depth += {"{": 1, "}": -1}.get(rest[pos], 0)
        if depth == 0:
            return rest[start + 1 : pos].strip()
    return None


def _text_command(match: re.Match) -> str:
    """`\\text{...}` after a value is a unit and goes, with its exponent; elsewhere its content stays."""
    content = match.group(1).strip()
    if content.strip(", ") in ("or", "and"):
        return ","
    before = match.string[: match.start()].rstrip()
    if before and before[-1] not in ",([{=":
        return ""
    return content + (match.group(2) or "")


def _command(match: re.Match) -> str:
    name = match.group(1)
    if name in _DROPPED:
        return " "
    return _RENAMED.get(name, match.group())


def normalize(answer: str) -> str:
    """The answer without `\\boxed`, `$`, layout commands, units, currency, percent, degree and base marks."""
    text = answer.translate(_UNICODE).strip().strip("*`")
    text = last_boxed(text) or text
    text = re.sub(r",\\!\s*|\{,\}", "", text)
    text = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", text)
    text = _COMMAND_RE.sub(_command, _TEXT_RE.sub(_text_command, text))
    text = _BARE_NAME_RE.sub(r"\\\1", text.replace("$", "").replace("%", ""))
    text = re.sub(r",(?:\s*,)+", ",", re.sub(r"\s(?:or|and)\s", ",", text))
    text = _UNIT_WORDS_RE.sub("", text.lstrip(" ,").rstrip(" .,"))
    text = re.sub(r"(?<=\d)_\s*(?:\{\d+\}|\d+)", "", text)
    text = " ".join(text.split())
    return text.replace(",", "") if _THOUSANDS_RE.fullmatch(text) else text


def _split(text: str, separator: str) -> list[str]:
    """Split at `separator` outside every bracket pair."""
    parts, depth, start, pos = [], 0, 0, 0
    while pos < len(text):
        if depth == 0 and text.startswith(separator, pos):
            parts.append(text[start:pos])
            pos = start = pos + len(separator)
            continue
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(text[pos], 0)
        pos += 1
    return [*parts, text[start:]]


def _without_assignment(part: str) -> str:
    """`x = 5` and `x \\in [1,2]` read as `5` and `[1,2]`; an equation with a longer left side stays."""
    match = _ASSIGNMENT_RE.match(part.strip())
    return part.strip()[match.end() :].strip() if match and part.count("=") <= 1 else part.strip()


def _wraps(text: str) -> bool:
    """Whether the bracket that opens `text` closes at its end."""
    depth = 0
    for pos, char in enumerate(text):
        depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(char, 0)
        if depth == 0:
            return pos == len(text) - 1
    return False


def _leaves(text: str) -> tuple[str, list[str]]:
    """The frame of a normalized answer (brackets, union, matrix shape or `set`) and its parts.

    A list without brackets and a `\\{...\\}` set are unordered; `a \\pm b` is the two values.
    """
    text = _without_assignment(text)
    matrix = _MATRIX_RE.fullmatch(text)
    if matrix:
        rows = [row.split("&") for row in matrix.group(2).split("\\\\") if row.strip()]
        cells = [cell.strip() for row in rows for cell in row]
        vector = len(rows) == 1 or all(len(row) == 1 for row in rows)
        return f"vector{len(cells)}" if vector else f"matrix{len(rows)}x{len(rows[0])}", cells
    pieces = _split(text, "\\cup")
    if len(pieces) > 1:
        frames, leaves = zip(*(_leaves(piece) for piece in pieces), strict=True)
        return "U".join(frames), [leaf for group in leaves for leaf in group]
    if text[:1] in ("(", "[") and text[-1:] in (")", "]") and _wraps(text):
        inner = _split(text[1:-1], ",")
        if len(inner) > 1:
            return text[0] + "," * (len(inner) - 1) + text[-1], [_without_assignment(part) for part in inner]
    if text.startswith("\\{") and text.endswith("\\}"):
        text = text[2:-2]
    parts = [_without_assignment(part) for part in _split(text, ",")]
    if len(parts) == 1 and "\\pm" not in text:
        return "", parts
    return "set", [p.replace("\\pm", sign) for p in parts for sign in (("+", "-") if "\\pm" in p else ("",))]


class _Parser:
    """Evaluate one expression; a letter is a variable with a fixed value per trial, `i` the imaginary unit."""

    def __init__(self, text: str, trial: int) -> None:
        self.tokens = [number or (name and "\\" + name) or other for number, name, other in _TOKEN_RE.findall(text)]
        self.pos = 0
        self.trial = trial

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or expected not in (None, token):
            raise ValueError(f"expected {expected or 'a token'}, got {token}")
        self.pos += 1
        return token

    def value(self) -> Number:
        result = self.expression()
        if self.peek() is not None:
            raise ValueError(f"unexpected {self.peek()}")
        return result

    def expression(self) -> Number:
        result = self.term()
        while self.peek() in ("+", "-"):
            result = result + self.term() if self.take() == "+" else result - self.term()
        return result

    def starts_factor(self, token: str | None) -> bool:
        return token is not None and (token[0].isalnum() or token[0] in ".({\\") and token != "\\cup"

    def term(self) -> Number:
        result = self.signed()
        while True:
            token = self.peek()
            if token in ("*", "/"):
                self.take()
                result = result * self.signed() if token == "*" else result / self.signed()
            elif self.starts_factor(token):
                result = result * self.power()
            else:
                return result

    def signed(self) -> Number:
        if self.peek() in ("+", "-"):
            return -self.signed() if self.take() == "-" else self.signed()
        return self.power()

    def power(self) -> Number:
        result = self.atom()
        while self.peek() == "^":
            self.take()
            result = _power(result, self.exponent())
        if self.peek() == "!":
            self.take()
            if not (isinstance(result, Fraction) and result.denominator == 1 and 0 <= result <= 170):
                raise ValueError("factorial of a value that is not a small whole number")
            result = Fraction(math.factorial(int(result)))
        return result

    def exponent(self) -> Number:
        if self.peek() == "{":
            return self.group()
        return -self.atom() if self.peek() == "-" and self.take() else self.atom()

    def group(self) -> Number:
        self.take("{")
        result = self.expression()
        self.take("}")
        return result

    def argument(self) -> Number:
        """A `{...}` group, or one digit or one symbol as LaTeX reads `\\frac12` and `\\sqrt2`."""
        token = self.peek()
        if token == "{":
            return self.group()
        if token and token.isdigit() and len(token) > 1:
            self.tokens[self.pos] = token[1:]
            return Fraction(token[0])
        return self.atom()

    def whole_argument(self) -> int | None:
        """The argument when it is `{digits}` or one digit, else None with nothing consumed."""
        start = self.pos
        try:
            result = self.argument()
        except ValueError:
            result = None
        consumed = self.tokens[start : self.pos]
        if isinstance(result, Fraction) and all(t.isdigit() or t in "{}" for t in consumed):
            return int(result)
        self.pos = start
        return None

    def atom(self) -> Number:
        token = self.take()
        if token[0].isdigit() or token[0] == ".":
            result = Fraction(token)
            if token.isdigit() and self.peek() == "\\frac":
                saved = self.pos, list(self.tokens)
                self.take()
                top, bottom = self.whole_argument(), self.whole_argument()
                if top is not None and bottom:
                    return result + Fraction(top, bottom)
                self.pos, self.tokens = saved
            return result
        if token == "(":
            result = self.expression()
            self.take(")")
            return result
        if token == "{":
            self.pos -= 1
            return self.group()
        if token == "\\frac":
            return self.argument() / self.argument()
        if token == "\\binom":
            top, bottom = self.argument(), self.argument()
            if not all(isinstance(v, Fraction) and v.denominator == 1 and 0 <= v <= 1000 for v in (top, bottom)):
                raise ValueError("binomial of values that are not small whole numbers")
            return Fraction(math.comb(int(top), int(bottom)))
        if token == "\\sqrt":
            degree: Number = Fraction(2)
            if self.peek() == "[":
                self.take()
                degree = self.expression()
                self.take("]")
            return _power(self.argument(), 1 / degree)
        if token == "\\pi":
            return math.pi
        if token == "\\infty":
            return math.inf
        if token[1:] in _FUNCTIONS:
            exponent = self.exponent() if self.peek() == "^" and self.take() else Fraction(1)
            bracketed = self.peek() in ("(", "{")
            inner = self.power()
            while not bracketed and self.starts_factor(self.peek()) and (self.peek() or "")[1:] not in _FUNCTIONS:
                inner = inner * self.power()
            return _power(_FUNCTIONS[token[1:]](complex(inner)), exponent)
        if len(token) == 1 and token.isalpha():
            return 1j if token == "i" else random.Random(f"{token}/{self.trial}").uniform(1.0, 2.0)
        raise ValueError(f"unexpected {token}")


def _exact_root(value: int, degree: int) -> int | None:
    root = math.isqrt(value) if degree == 2 else round(value ** (1 / degree))
    return next((r for r in (root - 1, root, root + 1) if r >= 0 and r**degree == value), None)


def _power(base: Number, exponent: Number) -> Number:
    """Exact for a rational base with a whole exponent or an exact root; an odd root of a negative base is real."""
    if isinstance(base, Fraction) and isinstance(exponent, Fraction):
        if exponent.denominator > MAX_ROOT_DEGREE:
            raise ValueError("root degree too large")
        bits = max(base.numerator.bit_length(), base.denominator.bit_length()) * abs(exponent.numerator)
        if bits > MAX_POWER_BITS:
            raise ValueError("power too large")
        if exponent.denominator == 1:
            return base ** int(exponent)
        if base >= 0 or exponent.denominator % 2:
            sign = -1 if base < 0 and exponent.numerator % 2 else 1
            powered = abs(base) ** exponent.numerator
            top = _exact_root(powered.numerator, exponent.denominator)
            bottom = _exact_root(powered.denominator, exponent.denominator)
            if top is not None and bottom:
                return sign * Fraction(top, bottom)
            return sign * float(powered) ** (1 / exponent.denominator)
    return complex(base) ** complex(exponent)


def _values(text: str) -> list[Number] | None:
    """The value of an expression at each trial point, or None when it does not parse."""
    try:
        return [_Parser(text, trial).value() for trial in range(TRIALS)]
    except (ArithmeticError, ValueError, IndexError, RecursionError):
        return None


def _same_number(left: Number, right: Number) -> bool:
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        return left == right
    try:
        a, b = complex(left), complex(right)
    except OverflowError:
        return False
    if a == b or not (cmath.isfinite(a) and cmath.isfinite(b)):
        return a == b
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def _same(left: str, right: str) -> bool:
    """One part against one part: same text, same word (case and brackets aside), or same value on each side of `=`."""
    if left.replace(" ", "") == right.replace(" ", ""):
        return True
    if _WORD_RE.fullmatch(left) or _WORD_RE.fullmatch(right):
        return re.sub(r"[()\s]", "", left).casefold() == re.sub(r"[()\s]", "", right).casefold()
    sides = left.split("="), right.split("=")
    if len(sides[0]) != len(sides[1]):
        return False
    for a, b in zip(*sides, strict=True):
        values = _values(a), _values(b)
        if None in values or not all(_same_number(x, y) for x, y in zip(*values, strict=True)):
            return False
    return True


def evaluates(answer: str) -> bool:
    """Whether every part of the answer is a word or evaluates to a number; otherwise only its text can match."""
    return all(
        bool(_WORD_RE.fullmatch(leaf)) or all(_values(side) is not None for side in leaf.split("="))
        for leaf in _leaves(normalize(answer))[1]
    )


def _same_frame(left: str, right: str) -> bool:
    """Equal frames; a column or row vector also matches a tuple or a bracketed list of its length."""
    if left == right:
        return True
    vector, other = (left, right) if left.startswith("vector") else (right, left)
    return vector.startswith("vector") and re.fullmatch(r"[(\[],*[)\]]", other) is not None


def equal(answer: str, reference: str) -> bool:
    """Whether the two answers have matching frames and equal parts; the parts of an unordered list in any order."""
    frame, parts = _leaves(normalize(answer))
    reference_frame, reference_parts = _leaves(normalize(reference))
    if not _same_frame(frame, reference_frame) or len(parts) != len(reference_parts):
        return False
    if frame != "set":
        return all(_same(a, b) for a, b in zip(parts, reference_parts, strict=True))
    for part in parts:
        match = next((ref for ref in reference_parts if _same(part, ref)), None)
        if match is None:
            return False
        reference_parts.remove(match)
    return True


def score(item: Mapping[str, Any], completion: str) -> dict[str, Any]:
    """`correct`, `answer` (the text of the last `<answer>` tag or None) and `category`.

    The category is `correct`, `wrong_value` (an answer that differs from `item["answer"]`) or `no_answer`.
    """
    answer = extract_answer(completion)
    if answer is None or not answer.strip():
        category = "no_answer"
    else:
        category = "correct" if equal(answer, str(item["answer"])) else "wrong_value"
    return {"correct": category == "correct", "answer": answer, "category": category}
