"""3-seed OpenAI-compatible vLLM evaluator for four recognized external benchmarks:

  1. MMLU-Pro (`TIGER-Lab/MMLU-Pro`, deterministic stratified 300-item subset, seed=42)
  2. IFBench (`allenai/IFBench_test`, 300 items, 58 verifiable OOD constraints)
  3. BIRD Mini-Dev (`birdsql/bird_mini_dev`, `mini_dev_sqlite`, 500 items across 11 SQLite DBs)
  4. Spider 2.0-Lite (`xlangai/spider2-lite` SQLite `local*` subset + `xlangai/spider2-localdb`)

Uses only the Python standard library by default (reusing `competition_ft/sql_verifier.py`
and `competition_ft/eval_vllm.py`), while automatically preferring official `ifbench`
checkers or `datasets`/`pyarrow` when installed inside GPU eval containers.

Usage:
    # 1) Cache clean deterministic eval JSONLs locally (zero GPU spend):
    python3 competition_ft/eval_recognized_benchmarks.py \
        --prepare-eval-cache /Volumes/Dev/post-training-mistral/data_v1/external_evals

    # 2) Run 3-seed evaluation against a vLLM server:
    VLLM_SERVER_URL=https://.../v1 python3 competition_ft/eval_recognized_benchmarks.py \
        --benchmarks mmlu_pro,ifbench,bird_mini_dev,spider2_lite \
        --eval-cache-dir /Volumes/Dev/post-training-mistral/data_v1/external_evals \
        --db-dir /path/to/bird_mini_dev_sqlite_dbs \
        --spider2-db-dir /path/to/spider2_sqlite_dbs \
        --seeds 42,123,456 \
        --temperature 0.2 \
        --max_workers 32 \
        --output experiments/001-baseline/external_evals.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import sqlite3
import ssl
import statistics
import string
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from competition_ft.eval_vllm import (
        _extract_completion_text,
        _http_json,
        derive_request_seed,
        discover_model,
        normalize_base_url,
        parse_seeds,
        sanitize_url_for_display,
    )
    from competition_ft.sql_env import SYSTEM_PROMPT_SINGLE
    from competition_ft.sql_verifier import (
        ExecResult,
        _ALLOWED_AUTHORIZER_ACTIONS,
        _PROGRESS_CHECK_INTERVAL,
        _classify_sqlite_error,
        compare_results,
        execute_readonly_sql,
        extract_final_sql,
        is_single_readonly_statement,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_vllm import (  # type: ignore
        _extract_completion_text,
        _http_json,
        derive_request_seed,
        discover_model,
        normalize_base_url,
        parse_seeds,
        sanitize_url_for_display,
    )
    from sql_env import SYSTEM_PROMPT_SINGLE  # type: ignore
    from sql_verifier import (  # type: ignore
        ExecResult,
        _ALLOWED_AUTHORIZER_ACTIONS,
        _PROGRESS_CHECK_INTERVAL,
        _classify_sqlite_error,
        compare_results,
        execute_readonly_sql,
        extract_final_sql,
        is_single_readonly_statement,
    )

ALL_BENCHMARKS: Tuple[str, ...] = (
    "mmlu_pro",
    "ifbench",
    "bird_mini_dev",
    "spider2_lite",
)

DATASETS_SERVER_BASE = "https://datasets-server.huggingface.co"

# Verified external dataset URLs (2026 releases).
BIRD_MINI_DEV_JSONL_URL = (
    "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl"
)
BIRD_MINI_DEV_SCHEMAS_URL = (
    "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/baseline_inference/schemas/sqlite.json"
)
BIRD_MINI_DEV_DOCKER_IMAGE = "docker.io/3036197201/bird-mini-dev-sqlite"
BIRD_MINI_DEV_GDRIVE_URL = (
    "https://drive.google.com/file/d/13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG/view?usp=sharing"
)

SPIDER2_LITE_HF_JSONL_URL = (
    "https://huggingface.co/datasets/xlangai/spider2-lite/resolve/main/spider2-lite.jsonl"
)
SPIDER2_LITE_GH_RAW_BASE = (
    "https://raw.githubusercontent.com/xlang-ai/Spider2/main/spider2-lite"
)
SPIDER2_LOCALDB_SQLITE_ZIP_URL = (
    "https://huggingface.co/datasets/xlangai/spider2-localdb/resolve/main/sqlite.zip"
)

MMLU_PRO_DATASET = "TIGER-Lab/MMLU-Pro"
MMLU_PRO_SUBSET_SIZE = 300
MMLU_PRO_SUBSET_SEED = 42

IFBENCH_DATASET = "allenai/IFBench_test"

MMLU_PRO_SYSTEM_PROMPT = (
    "You are a careful analytical problem solver. Think concisely step by step, "
    "then conclude with your single chosen option letter on the final line in the "
    "exact format: Answer: (X)"
)

IFBENCH_SYSTEM_PROMPT = (
    "You are a precise assistant. Follow every instruction and formatting constraint "
    "in the user's prompt exactly."
)

# ---------------------------------------------------------------------------
# HTTP Download Helpers (pure stdlib)
# ---------------------------------------------------------------------------


def _build_ssl_context() -> ssl.SSLContext:
    """Create a verified TLS context, preferring SSL_CERT_FILE or certifi on macOS."""
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile and Path(cafile).exists():
        return ssl.create_default_context(cafile=cafile)
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_bytes(url: str, timeout: float = 45.0, retries: int = 3) -> bytes:
    headers = {"User-Agent": "halo-eval-recognized/1.0"}
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        headers["Authorization"] = f"Bearer {hf_token}"

    ssl_ctx = _build_ssl_context() if parsed.scheme == "https" else None
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {status} from {url}: {body}")
            if status in (408, 429) or status >= 500:
                if attempt < retries:
                    time.sleep(min(8.0, 0.75 * (2**attempt)))
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = RuntimeError(f"Download error ({type(exc).__name__}): {exc}")
            if attempt < retries:
                time.sleep(min(8.0, 0.75 * (2**attempt)))
                continue
            raise last_err from None
    assert last_err is not None
    raise last_err


def _download_json(url: str, timeout: float = 45.0, retries: int = 3) -> Any:
    return json.loads(_download_bytes(url, timeout=timeout, retries=retries).decode("utf-8"))


def _fetch_hf_split_rows(
    dataset: str,
    split: str,
    *,
    config: str = "default",
    page_size: int = 100,
    max_workers: int = 8,
) -> List[Dict[str, Any]]:
    """Fetch all rows of a small/medium HF dataset split via `datasets` or datasets-server."""
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset, split=split)
        return [dict(r) for r in ds]
    except Exception:
        pass

    size_url = f"{DATASETS_SERVER_BASE}/size?dataset={urllib.parse.quote(dataset, safe='')}"
    size_data = _download_json(size_url)
    num_rows = None
    for sp in size_data.get("size", {}).get("splits", []):
        if sp.get("split") == split and sp.get("config") == config:
            num_rows = int(sp["num_rows"])
            break
    if num_rows is None:
        raise RuntimeError(f"Split {split!r} not found in {dataset}")

    offsets = list(range(0, num_rows, page_size))

    def _fetch_page(off: int) -> Tuple[int, List[Dict[str, Any]]]:
        url = (
            f"{DATASETS_SERVER_BASE}/rows?"
            f"dataset={urllib.parse.quote(dataset, safe='')}"
            f"&config={urllib.parse.quote(config, safe='')}"
            f"&split={urllib.parse.quote(split, safe='')}"
            f"&offset={off}&length={page_size}"
        )
        payload = _download_json(url)
        return off, [item["row"] for item in payload.get("rows", [])]

    pages: Dict[int, List[Dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_fetch_page, off) for off in offsets]
        for fut in concurrent.futures.as_completed(futs):
            off, rows = fut.result()
            pages[off] = rows

    ordered: List[Dict[str, Any]] = []
    for off in offsets:
        ordered.extend(pages[off])
    return ordered


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fh.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


# ---------------------------------------------------------------------------
# Benchmark 1: MMLU-Pro (Stratified 300-item subset, seed=42)
# ---------------------------------------------------------------------------

_MMLU_ANSWER_EXPLICIT_RE = re.compile(
    r"(?:final\s+)?answer[\*\`_]*\s*(?:is|:)\s*[\*\`_]*\(?([A-J])\)?[\*\`_]*(?:\b|[^A-Za-z]|$)",
    re.IGNORECASE,
)
_MMLU_OPTION_PHRASE_RE = re.compile(
    r"(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)[\*\`_]*\s*(?:is|:)\s*[\*\`_]*\(?([A-J])\)?[\*\`_]*(?:\b|[^A-Za-z]|$)",
    re.IGNORECASE,
)
_MMLU_PAREN_LETTER_RE = re.compile(r"\(([A-J])\)")
_MMLU_STANDALONE_LINE_RE = re.compile(r"^\s*[\*\`_\(\[]*([A-J])[\)\]\.\*\`_]*\s*$")


def _format_mmlu_pro_row(item: Dict[str, Any], fallback_idx: int) -> Dict[str, Any]:
    cat = str(item.get("category") or "unknown").strip().lower()
    qid = item.get("question_id", fallback_idx)
    options = list(item.get("options") or [])
    answer = str(item.get("answer") or "").strip().upper()
    if not answer and item.get("answer_index") is not None:
        idx = int(item["answer_index"])
        if 0 <= idx < 10:
            answer = chr(ord("A") + idx)
    return {
        "id": f"mmlu_pro_{qid}",
        "question_id": qid,
        "benchmark": "mmlu_pro",
        "category": cat,
        "question": str(item.get("question") or "").strip(),
        "options": options,
        "answer": answer,
        "answer_index": item.get("answer_index"),
        "src": item.get("src"),
    }


def stratified_sample_mmlu_pro(
    rows: Sequence[Dict[str, Any]],
    sample_size: int = MMLU_PRO_SUBSET_SIZE,
    seed: int = MMLU_PRO_SUBSET_SEED,
) -> List[Dict[str, Any]]:
    """Deterministically draw a stratified `sample_size` subset across all MMLU-Pro categories."""
    if not rows:
        return []
    if len(rows) <= sample_size:
        formatted = [_format_mmlu_pro_row(dict(r), idx) for idx, r in enumerate(rows)]
        return sorted(
            formatted,
            key=lambda r: (str(r.get("category", "")), int(r.get("question_id", 0))),
        )

    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cat = str(row.get("category") or "unknown").strip().lower()
        by_cat[cat].append(dict(row))

    categories = sorted(by_cat.keys())
    for cat in categories:
        by_cat[cat].sort(key=lambda r: (int(r.get("question_id", 0)), str(r.get("question", ""))))

    total = len(rows)
    exact_quotas = {cat: (sample_size * len(by_cat[cat]) / total) for cat in categories}
    alloc: Dict[str, int] = {}
    for cat in categories:
        # Ensure every category gets at least 1 item when sample_size >= len(categories).
        floor_q = int(math.floor(exact_quotas[cat]))
        if sample_size >= len(categories) and floor_q == 0 and by_cat[cat]:
            floor_q = 1
        alloc[cat] = min(floor_q, len(by_cat[cat]))

    # Adjust to hit exact sample_size via largest remainder / smallest remainder.
    while sum(alloc.values()) < sample_size:
        eligible = [c for c in categories if alloc[c] < len(by_cat[c])]
        if not eligible:
            break
        best = max(eligible, key=lambda c: (exact_quotas[c] - alloc[c], -categories.index(c)))
        alloc[best] += 1

    while sum(alloc.values()) > sample_size:
        eligible = [c for c in categories if alloc[c] > 1]
        if not eligible:
            break
        worst = min(eligible, key=lambda c: (exact_quotas[c] - alloc[c], categories.index(c)))
        alloc[worst] -= 1

    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    for cat in categories:
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        for item in pool[: alloc[cat]]:
            sampled.append(_format_mmlu_pro_row(item, len(sampled)))

    sampled.sort(key=lambda r: (r["category"], int(r["question_id"])))
    return sampled


def build_mmlu_pro_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    options = row.get("options") or []
    opt_lines = [f"({chr(ord('A') + i)}) {opt}" for i, opt in enumerate(options)]
    user_text = (
        f"Category: {row.get('category', 'general')}\n\n"
        f"Question:\n{row['question']}\n\n"
        f"Options:\n" + "\n".join(opt_lines) + "\n\n"
        "Reason briefly, then output your final choice on the last line as `Answer: (X)`."
    )
    return [
        {"role": "system", "content": MMLU_PRO_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def extract_mmlu_pro_answer(text: str, num_options: int = 10) -> Optional[str]:
    """Extract final multiple-choice option letter `A`..`J` from a model response."""
    if not isinstance(text, str) or not text.strip():
        return None
    valid_letters = {chr(ord("A") + i) for i in range(min(10, max(1, num_options)))}

    def _pick_last_valid(matches: Sequence[str]) -> Optional[str]:
        for letter in reversed(matches):
            up = letter.upper()
            if up in valid_letters:
                return up
        return None

    m1 = _MMLU_ANSWER_EXPLICIT_RE.findall(text)
    if m1:
        picked = _pick_last_valid(m1)
        if picked:
            return picked

    m2 = _MMLU_OPTION_PHRASE_RE.findall(text)
    if m2:
        picked = _pick_last_valid(m2)
        if picked:
            return picked

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m_line = _MMLU_STANDALONE_LINE_RE.match(ln)
        if m_line and m_line.group(1).upper() in valid_letters:
            return m_line.group(1).upper()

    # Fall back to last parenthesized letter `(X)` in the final 120 characters.
    tail = text[-120:]
    m3 = _MMLU_PAREN_LETTER_RE.findall(tail)
    if m3:
        picked = _pick_last_valid(m3)
        if picked:
            return picked

    return None


# ---------------------------------------------------------------------------
# Benchmark 2: IFBench (`allenai/IFBench_test`, all 58 verifiable constraints)
# ---------------------------------------------------------------------------

_ENGLISH_STOPWORDS: Set[str] = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "you're",
    "you've", "you'll", "you'd", "your", "yours", "yourself", "yourselves", "he",
    "him", "his", "himself", "she", "she's", "her", "hers", "herself", "it", "it's",
    "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "that'll", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because",
    "as", "until", "while", "of", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "don't", "should", "should've", "now", "d", "ll",
    "m", "o", "re", "ve", "y", "ain", "aren", "aren't", "couldn", "couldn't",
    "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't", "hasn", "hasn't",
    "haven", "haven't", "isn", "isn't", "ma", "mightn", "mightn't", "mustn",
    "mustn't", "needn", "needn't", "shan", "shan't", "shouldn", "shouldn't",
    "wasn", "wasn't", "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
}

_IFBENCH_PERSON_NAMES: Tuple[str, ...] = (
    "Emma", "Liam", "Sophia", "Jackson", "Olivia", "Noah", "Ava", "Lucas", "Isabella",
    "Mason", "Mia", "Ethan", "Charlotte", "Alexander", "Amelia", "Benjamin", "Harper",
    "Leo", "Zoe", "Daniel", "Chloe", "Samuel", "Lily", "Matthew", "Grace", "Owen",
    "Abigail", "Gabriel", "Ella", "Jacob", "Scarlett", "Nathan", "Victoria", "Elijah",
    "Layla", "Nicholas", "Audrey", "David", "Hannah", "Christopher", "Penelope",
    "Thomas", "Nora", "Andrew", "Aria", "Joseph", "Claire", "Ryan", "Stella", "Jonathan",
)

_IFBENCH_PRONOUNS: Set[str] = {
    "i", "me", "we", "us", "you", "he", "him", "she", "her", "it", "they", "them",
    "my", "mine", "our", "ours", "your", "yours", "his", "hers", "its", "their", "theirs",
    "myself", "ourselves", "yourself", "yourselves", "himself", "herself", "itself", "themselves",
    "this", "that", "these", "those",
    "who", "whom", "whose", "which", "what",
    "whoever", "whomever", "whatever", "whichever",
    "anybody", "anyone", "anything", "everybody", "everyone", "everything",
    "nobody", "nothing", "somebody", "someone", "something",
    "each", "either", "neither", "both", "all", "some", "any", "none",
}

_IFBENCH_EUROPEAN_CAPITALS_ORDER: Tuple[str, ...] = (
    "Reykjavik", "Helsinki", "Oslo", "Tallinn", "Stockholm", "Riga", "Moscow",
    "Copenhagen", "Vilnius", "Minsk", "Dublin", "Berlin", "Amsterdam", "Warsaw",
    "London", "Brussels", "Kyiv", "Prague", "Luxembourg", "Paris", "Vienna",
    "Bratislava", "Budapest", "Vaduz", "Chisinau", "Bern", "Ljubljana", "Zagreb",
)

_COMMON_VERBS: Set[str] = {
    "accept", "achieve", "act", "add", "adjust", "adopt", "advance", "advise", "agree",
    "allow", "analyze", "answer", "appear", "apply", "approach", "argue", "arise",
    "arrange", "arrive", "ask", "assess", "assume", "attach", "attempt", "attend",
    "avoid", "be", "become", "begin", "believe", "belong", "break", "bring", "build",
    "burn", "buy", "calculate", "call", "capture", "care", "carry", "catch", "cause",
    "celebrate", "change", "check", "choose", "claim", "clean", "clear", "climb",
    "close", "collect", "combine", "come", "communicate", "compare", "compete",
    "complete", "compose", "compute", "concentrate", "conclude", "confirm", "connect",
    "consider", "consist", "construct", "contain", "continue", "contribute", "control",
    "convert", "cook", "copy", "correct", "cost", "count", "cover", "create", "cross",
    "cut", "dance", "deal", "decide", "declare", "decline", "define", "deliver",
    "demand", "demonstrate", "deny", "depend", "describe", "design", "desire",
    "destroy", "detect", "determine", "develop", "die", "differ", "direct", "discover",
    "discuss", "display", "distribute", "divide", "do", "draw", "dream", "drink",
    "drive", "drop", "earn", "eat", "edit", "educate", "eliminate", "embrace",
    "emerge", "emphasize", "employ", "enable", "encourage", "end", "engage", "enhance",
    "enjoy", "ensure", "enter", "establish", "estimate", "evaluate", "examine",
    "exceed", "exchange", "execute", "exercise", "exist", "expand", "expect",
    "experience", "explain", "explore", "express", "extend", "face", "fail", "fall",
    "feel", "fight", "fill", "find", "finish", "fix", "fly", "focus", "follow",
    "force", "forget", "form", "formulate", "found", "gain", "gather", "generate",
    "get", "give", "go", "grant", "grow", "guarantee", "guide", "handle", "happen",
    "have", "hear", "help", "hide", "highlight", "hold", "hope", "identify", "ignore",
    "illustrate", "imagine", "implement", "imply", "import", "improve", "include",
    "incorporate", "increase", "indicate", "influence", "inform", "initiate",
    "innovate", "inspect", "inspire", "install", "integrate", "intend", "interact",
    "interpret", "introduce", "invest", "investigate", "invite", "involve", "is",
    "join", "judge", "jump", "justify", "keep", "know", "launch", "lead", "learn",
    "leave", "let", "lift", "like", "limit", "link", "list", "listen", "live",
    "locate", "look", "lose", "love", "maintain", "make", "manage", "mark", "match",
    "matter", "maximize", "mean", "measure", "meet", "mention", "merge", "minimize",
    "miss", "mix", "modify", "monitor", "motivate", "move", "name", "navigate", "need",
    "negotiate", "note", "notice", "observe", "obtain", "occur", "offer", "open",
    "operate", "optimize", "order", "organize", "outline", "overcome", "own", "pack",
    "paint", "participate", "pass", "pay", "perform", "permit", "persuade", "pick",
    "place", "plan", "play", "point", "possess", "post", "practice", "praise",
    "predict", "prefer", "prepare", "present", "preserve", "press", "prevent",
    "prioritize", "proceed", "process", "produce", "program", "progress", "project",
    "promise", "promote", "propose", "protect", "prove", "provide", "publish", "pull",
    "purchase", "pursue", "push", "put", "question", "raise", "reach", "react", "read",
    "realize", "receive", "recognize", "recommend", "record", "recover", "reduce",
    "refer", "reflect", "refuse", "regard", "register", "regulate", "reinforce",
    "reject", "relate", "relax", "release", "rely", "remain", "remember", "remind",
    "remove", "render", "repair", "repeat", "replace", "reply", "report", "represent",
    "request", "require", "research", "resolve", "respect", "respond", "rest",
    "restore", "restrict", "result", "retain", "retire", "return", "reveal", "review",
    "revise", "ride", "ring", "rise", "roll", "run", "save", "say", "scale", "scan",
    "schedule", "score", "search", "secure", "see", "seek", "seem", "select", "sell",
    "send", "separate", "serve", "set", "settle", "shape", "share", "shift", "shine",
    "shoot", "shop", "show", "shut", "sign", "signal", "simplify", "sing", "sit",
    "sleep", "slide", "smile", "solve", "sort", "sound", "speak", "specify", "spend",
    "split", "spread", "stand", "start", "state", "stay", "step", "stick", "stop",
    "store", "strengthen", "stretch", "strike", "strive", "structure", "struggle",
    "study", "submit", "succeed", "suffer", "suggest", "summarize", "supply", "support",
    "suppose", "surpass", "surprise", "surround", "survive", "suspect", "sustain",
    "switch", "take", "talk", "target", "teach", "tell", "tend", "test", "thank",
    "think", "throw", "tie", "touch", "trace", "track", "trade", "train", "transfer",
    "transform", "translate", "transmit", "transport", "travel", "treat", "trigger",
    "trust", "try", "turn", "understand", "undertake", "unify", "unite", "unlock",
    "update", "upgrade", "use", "utilize", "validate", "value", "vary", "verify",
    "view", "visit", "visualize", "voice", "vote", "wait", "wake", "walk", "want",
    "warn", "wash", "watch", "wear", "weigh", "welcome", "win", "wish", "withdraw",
    "wonder", "work", "worry", "write", "yield",
}

_PRIMES_UP_TO_100: Set[int] = {
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
}

_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K)\.$")


def _if_word_tokenize(text: str) -> List[str]:
    """Lightweight NLTK-like word tokenizer using pure stdlib regex."""
    return re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\w\s]", text)


def _if_word_tokens_alnum(text: str) -> List[str]:
    return [tok for tok in _if_word_tokenize(text) if any(ch.isalnum() for ch in tok)]


def _if_split_words(text: str) -> List[str]:
    return text.lower().translate(str.maketrans("", "", string.punctuation)).split()


def _if_count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _if_split_sentences(text: str) -> List[str]:
    """Pure-stdlib sentence splitter approximating NLTK Punkt."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    # Split on sentence-ending punctuation followed by whitespace.
    raw_parts = re.split(r"(?<=[.!?])\s+", cleaned)
    sentences: List[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREV_RE.search(sentences[-1]):
            sentences[-1] = sentences[-1] + " " + part
        else:
            sentences.append(part)
    return sentences


def _if_is_emoji_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    if (
        0x1F300 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or 0x2300 <= cp <= 0x23FF
        or 0x2B00 <= cp <= 0x2BFF
        or 0xFE00 <= cp <= 0xFE0F
        or cp in (0x200D, 0x20E3, 0x203C, 0x2049, 0x2122, 0x2139, 0x3030, 0x303D, 0x3297, 0x3299)
    ):
        return True
    return unicodedata.category(ch) == "So"


def _if_count_syllables(word: str) -> int:
    """Deterministic English syllable counter (pure stdlib approximation of syllapy)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _if_strip_diacritics(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("ASCII")


def _if_looks_like_verb(word: str) -> bool:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return False
    if w in _COMMON_VERBS:
        return True
    if w.endswith("ing") and len(w) > 4:
        return True
    if w.endswith("ed") and len(w) > 3 and w[:-2] in _COMMON_VERBS:
        return True
    if w.endswith("ed") and len(w) > 3 and (w[:-1] in _COMMON_VERBS):
        return True
    if w.endswith("s") and len(w) > 3 and w[:-1] in _COMMON_VERBS:
        return True
    if w.endswith("es") and len(w) > 4 and w[:-2] in _COMMON_VERBS:
        return True
    if w.endswith(("ize", "ise", "ify", "ate")) and len(w) >= 5:
        return True
    return False


def _chk_word_count_range(v: str, kw: Dict[str, Any]) -> bool:
    n = _if_count_words(v)
    lo = int(kw.get("min_words", 0))
    hi = int(kw.get("max_words", 10**9))
    return lo <= n <= hi


def _chk_unique_word_count(v: str, kw: Dict[str, Any]) -> bool:
    target = int(kw.get("N", 0))
    uniq = {w.strip(string.punctuation + " ") for w in v.lower().split()}
    uniq.discard("")
    return len(uniq) >= target


def _chk_stop_words(v: str, kw: Dict[str, Any]) -> bool:
    total = _if_count_words(v)
    if total == 0:
        return False
    words = re.findall(r"[A-Za-z']+", v.lower())
    stop_count = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    pct = (stop_count / total) * 100.0
    return pct <= float(kw.get("percentage", 100.0))


def _chk_sentence_type(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    decl = sum(1 for s in sents if s.endswith("."))
    inter = sum(1 for s in sents if s.endswith("?"))
    return inter > 0 and decl == 2 * inter


def _chk_sentence_balance(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    decl = sum(1 for s in sents if s.endswith("."))
    inter = sum(1 for s in sents if s.endswith("?"))
    excl = sum(1 for s in sents if s.endswith("!"))
    return decl > 0 and decl == inter == excl


def _chk_conjunctions(v: str, kw: Dict[str, Any]) -> bool:
    req = int(kw.get("small_n", 2))
    norm = {w.strip(string.punctuation + " ").lower() for w in v.split()}
    found = norm & {"and", "but", "for", "nor", "or", "so", "yet"}
    return len(found) >= req


def _chk_person_names(v: str, kw: Dict[str, Any]) -> bool:
    req = int(kw.get("N", 1))
    found = {
        name for name in _IFBENCH_PERSON_NAMES if re.search(r"\b" + re.escape(name) + r"\b", v)
    }
    return len(found) >= req


def _chk_overlap(v: str, kw: Dict[str, Any]) -> bool:
    ref = str(kw.get("reference_text") or "")
    pct = float(kw.get("percentage", 0.0))
    toks = _if_word_tokenize(v)
    ref_toks = _if_word_tokenize(ref)
    if len(toks) < 3:
        return False
    ngrams = {tuple(toks[i : i + 3]) for i in range(len(toks) - 2)}
    ref_ngrams = {tuple(ref_toks[i : i + 3]) for i in range(len(ref_toks) - 2)}
    overlap = (len(ngrams & ref_ngrams) / len(ngrams)) * 100.0
    return (pct - 2.0) <= overlap <= (pct + 2.0)


def _chk_numbers(v: str, kw: Dict[str, Any]) -> bool:
    req = int(kw.get("N", 0))
    cleaned = v.translate(str.maketrans("", "", string.punctuation))
    return len(re.findall(r"\d+", cleaned)) == req


def _chk_alphabet(v: str, _kw: Dict[str, Any]) -> bool:
    cleaned = v.translate(str.maketrans("", "", string.punctuation))
    words = cleaned.strip(string.punctuation + " ").split()
    if not words:
        return False
    alpha = string.ascii_lowercase
    cur = words[0][0].lower()
    if cur not in alpha:
        return False
    for w in words[1:]:
        w = w.strip(string.punctuation + " ").lower()
        if not w:
            continue
        cur = alpha[(alpha.index(cur) + 1) % 26]
        if w[0] != cur:
            return False
    return True


def _chk_vowel(v: str, _kw: Dict[str, Any]) -> bool:
    paragraphs = v.strip().split("\n")
    if len(paragraphs) != 1:
        return False
    p = paragraphs[0].lower()
    used = {ch for ch in p if ch in "aeiou"}
    return len(used) <= 3


def _chk_consonants(v: str, _kw: Dict[str, Any]) -> bool:
    words = v.lower().strip().split()
    if not words:
        return False
    cons = set("bcdfghjklmnpqrstvwxyz")
    for w in words:
        if not any(w[i] in cons and w[i + 1] in cons for i in range(len(w) - 1)):
            return False
    return True


def _chk_alliteration_increment(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    if not sents:
        return False
    prev_allit = -1
    for s in sents:
        words = [w.lstrip(string.punctuation + " ") for w in s.lower().split()]
        words = [w for w in words if w]
        allit = 0
        prev_flag = False
        for i in range(len(words) - 1):
            if words[i][0] == words[i + 1][0]:
                allit += 1 if prev_flag else 2
                prev_flag = True
            else:
                prev_flag = False
        if allit <= prev_allit:
            return False
        prev_allit = allit
    return True


def _chk_palindrome(v: str, _kw: Dict[str, Any]) -> bool:
    words = v.translate(str.maketrans("", "", string.punctuation)).lower().split()
    pals = [w for w in words if len(w) >= 5 and w == w[::-1]]
    return len(pals) >= 10


def _chk_punctuation(v: str, _kw: Dict[str, Any]) -> bool:
    if not ("!?" in v or "?!" in v or "‽" in v):
        return False
    nv = v.replace("?!", "", 1)
    if len(nv) == len(v):
        nv = v.replace("!?", "", 1)
    needed = {".", ",", "!", "?", ";", ":"}
    for ch in nv:
        needed.discard(ch)
    return not needed


def _chk_parentheses(v: str, _kw: Dict[str, Any]) -> bool:
    levels: List[str] = []
    max_depth = 0
    pairs = {"(": ")", "[": "]", "{": "}"}
    for ch in v:
        if ch in pairs:
            levels.append(ch)
            if len(levels) > max_depth:
                max_depth = len(levels)
        elif ch in ")]}":
            if levels and pairs[levels[-1]] == ch:
                levels.pop()
                if max_depth >= 5 and len(levels) == 0:
                    return True
            else:
                levels = []
                max_depth = 0
    return False


def _chk_quotes(v: str, _kw: Dict[str, Any]) -> bool:
    levels: List[str] = []
    reached = 0
    cur = 0
    for ch in v:
        if levels and ch == levels[-1]:
            levels.pop()
            cur -= 1
            if reached - cur >= 3:
                return True
        elif ch in ('"', "'"):
            levels.append(ch)
            cur += 1
            if cur > reached:
                reached = cur
    return False


def _chk_prime_lengths(v: str, _kw: Dict[str, Any]) -> bool:
    words = v.translate(str.maketrans("", "", string.punctuation)).split()
    if not words:
        return False
    return all(len(w) in _PRIMES_UP_TO_100 for w in words)


def _chk_options(v: str, kw: Dict[str, Any]) -> bool:
    opts_str = str(kw.get("options") or "")
    strict = re.match(r"\W*[aA]\W*[bB]\W*[cC]\W*", opts_str) is not None
    if "/" in opts_str:
        sep = "/"
    elif "or" in opts_str:
        sep = "or"
    else:
        sep = ","
    options = [o.strip() for o in opts_str.split(sep)]
    if strict:
        return v.strip() in options
    norm_v = v.strip(string.punctuation + " ").lower()
    return any(o.strip(string.punctuation + " ").lower() == norm_v for o in options)


def _chk_newline(v: str, _kw: Dict[str, Any]) -> bool:
    cleaned = v.translate(str.maketrans("", "", string.punctuation))
    lines = [ln for ln in cleaned.strip().split("\n") if ln.strip()]
    words = cleaned.strip().split()
    return bool(words) and len(lines) == len(words)


def _chk_emoji(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    if not sents:
        return False
    for i, s in enumerate(sents):
        stripped = s.translate(str.maketrans("", "", string.punctuation)).strip()
        if not stripped:
            return False
        last_ch = stripped[-1]
        sec_last = stripped[-2] if len(stripped) > 1 else stripped[-1]
        if not (_if_is_emoji_char(last_ch) or _if_is_emoji_char(sec_last)):
            if i < len(sents) - 1:
                nxt = sents[i + 1].translate(str.maketrans("", "", string.punctuation)).strip()
                if not nxt or not _if_is_emoji_char(nxt[0]):
                    return False
            else:
                return False
    return True


def _chk_sentence_words(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    if len(sents) != 3:
        return False
    target_len = len(sents[0].strip())
    if any(len(s.strip()) != target_len for s in sents):
        return False
    words = _if_split_words(" ".join(sents))
    return len(words) == len(set(words))


def _chk_words_japanese(v: str, kw: Dict[str, Any]) -> bool:
    pos = max(1, int(kw.get("N", 1)))
    jp_re = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
    words = v.split()
    for i, w in enumerate(words):
        w = w.strip(string.punctuation + " ")
        if (i + 1) % pos == 0 and w and not w.isdigit():
            if not jp_re.search(w):
                return False
    return bool(words)


def _chk_start_verb(v: str, _kw: Dict[str, Any]) -> bool:
    toks = _if_word_tokens_alnum(v)
    if not toks:
        return False
    return _if_looks_like_verb(toks[0])


def _chk_repeats(v: str, kw: Dict[str, Any]) -> bool:
    max_rep = int(kw.get("small_n", 1))
    counts = Counter(_if_split_words(v))
    return bool(counts) and all(cnt <= max_rep for cnt in counts.values())


def _chk_sentence_keyword(v: str, kw: Dict[str, Any]) -> bool:
    word = str(kw.get("word") or "")
    pos = int(kw.get("N", 1))
    sents = _if_split_sentences(v)
    if len(sents) < pos or pos < 1:
        return False
    return bool(re.search(r"\b" + re.escape(word) + r"\b", sents[pos - 1], re.IGNORECASE))


def _chk_pronouns(v: str, kw: Dict[str, Any]) -> bool:
    req = int(kw.get("N", 1))
    words = _if_word_tokenize(v.replace("/", " ").lower())
    return sum(1 for w in words if w in _IFBENCH_PRONOUNS) >= req


def _chk_odd_even_syllables(v: str, _kw: Dict[str, Any]) -> bool:
    words = [
        w for w in v.translate(str.maketrans("", "", string.punctuation)).lower().split() if w.strip()
    ]
    if not words:
        return False
    parities = [_if_count_syllables(w) % 2 for w in words]
    return all(parities[i] != parities[i + 1] for i in range(len(parities) - 1))


def _chk_last_first(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    for i in range(len(sents) - 1):
        lw = sents[i].rstrip(string.punctuation + " ").split()
        fw = sents[i + 1].lstrip(string.punctuation + " ").split()
        if not lw or not fw or lw[-1].lower() != fw[0].lower():
            return False
    return bool(sents)


def _chk_paragraph_last_first(v: str, _kw: Dict[str, Any]) -> bool:
    paras = [p.strip().lower() for p in v.split("\n") if p.strip()]
    if not paras:
        return False
    for p in paras:
        words = p.strip(string.punctuation + " ").split()
        if words and words[0] != words[-1]:
            return False
    return True


def _chk_sentence_increment(v: str, kw: Dict[str, Any]) -> bool:
    inc = int(kw.get("small_n", 1))
    sents = _if_split_sentences(v)
    if not sents:
        return False
    counts = [
        len([w for w in s.translate(str.maketrans("", "", string.punctuation)).strip().split() if w])
        for s in sents
    ]
    return all(counts[i + 1] == counts[i] + inc for i in range(len(counts) - 1))


def _chk_no_consecutive(v: str, _kw: Dict[str, Any]) -> bool:
    words = [w for w in _if_split_words(v) if w]
    return bool(words) and all(words[i][0] != words[i + 1][0] for i in range(len(words) - 1))


def _chk_line_indent(v: str, _kw: Dict[str, Any]) -> bool:
    lines = [ln for ln in v.split("\n") if ln.strip()]
    if not lines:
        return False
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines]
    return all(indents[i + 1] > indents[i] for i in range(len(indents) - 1))


def _chk_quote_unquote(v: str, _kw: Dict[str, Any]) -> bool:
    s = v.replace("\u201c", '"').replace("\u201d", '"').replace("'\"'", "")
    s = "".join(s.split())
    if '""' in s:
        return False
    stripped = s.strip(string.digits + string.punctuation.replace('"', ""))
    if stripped and stripped[-1] == '"':
        return False
    return True


def _chk_format_list(v: str, kw: Dict[str, Any]) -> bool:
    sep = str(kw.get("sep") or "-")
    return sum(ln.lstrip().startswith(sep) for ln in v.splitlines()) >= 2


def _chk_thesis(v: str, _kw: Dict[str, Any]) -> bool:
    idx = v.find("<i>")
    open_len = 3
    if idx == -1:
        idx = v.find("<em>")
        open_len = 4
        if idx == -1:
            return False
    sub = v[idx:]
    end_idx = sub.find("</i>")
    close_len = 4
    if end_idx == -1:
        end_idx = sub.find("</em>")
        close_len = 5
        if end_idx == -1:
            return False
    thesis = sub[open_len:end_idx]
    rest = sub[end_idx + close_len :]
    return bool(thesis.strip()) and bool(rest.strip())


def _chk_sub_bullets(v: str, _kw: Dict[str, Any]) -> bool:
    bullets = v.split("*")
    if len(bullets) < 2:
        return False
    return all("-" in b for b in bullets[1:])


def _chk_no_bullets_bullets(v: str, _kw: Dict[str, Any]) -> bool:
    lines = v.split("\n")
    in_sentences = True
    count_sents = 0
    count_bullets = 0
    for ln in lines:
        if ln.strip().startswith("*"):
            in_sentences = False
            if count_sents < 2:
                return False
            count_bullets += 1
        elif in_sentences:
            count_sents += len(_if_split_sentences(ln.strip()))
        else:
            if ln.strip():
                return False
    return count_bullets >= 2


def _chk_multiples(v: str, _kw: Dict[str, Any]) -> bool:
    nums = re.findall(r"\d+", v.replace(",", ", "))
    return nums == [str(i) for i in range(14, 51, 7)]


def _chk_mcq_count_length(v: str, _kw: Dict[str, Any]) -> bool:
    idx = v.find("Question")
    if idx != 0:
        return False
    qs = re.split(r"\n*(?:Question \d+[\.|\):;]?\s*)", v)
    qs = [q.strip() for q in qs if q.strip()]
    if len(qs) != 4:
        return False
    lengths: List[int] = []
    for q in qs:
        q_text = ""
        opt_count = 0
        done_q = False
        for ln in q.split("\n"):
            if re.match(r"^[A-Ea-e][\.|\)]\s*\w+", ln.strip()):
                opt_count += 1
                done_q = True
            elif not done_q:
                q_text += " " + ln.strip()
        if opt_count != 5:
            return False
        lengths.append(len(q_text.strip()))
    return all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1))


def _chk_reverse_newline(v: str, _kw: Dict[str, Any]) -> bool:
    lines = [
        ln.strip(string.punctuation + " ")
        for ln in v.split("\n")
        if ln.strip(string.punctuation + " ")
    ]
    start_idx = next((i for i, ln in enumerate(lines) if "Zimbabwe" in ln), None)
    if start_idx is None:
        return False
    target = lines[start_idx:]
    if len(target) < 52:
        return False
    norm = [_if_strip_diacritics(ln) for ln in target]
    return norm == sorted(norm, reverse=True)


def _chk_word_reverse(v: str, _kw: Dict[str, Any]) -> bool:
    cleaned = v.lower().strip().translate(str.maketrans("", "", string.punctuation))
    rev = " ".join(cleaned.split()[::-1])
    return "bald eagle" in rev and rev in _if_split_sentences(rev)


def _chk_character_reverse(v: str, _kw: Dict[str, Any]) -> bool:
    return "elgae dlab" in v.lower()


def _chk_sentence_alphabet(v: str, _kw: Dict[str, Any]) -> bool:
    sents = _if_split_sentences(v)
    if len(sents) != 26:
        return False
    for i, s in enumerate(sents):
        st = s.lstrip(string.punctuation + string.whitespace)
        if not st or st[0].lower() != chr(97 + i):
            return False
    return True


def _chk_european_capitals_sort(v: str, _kw: Dict[str, Any]) -> bool:
    caps = [c.strip() for c in _if_strip_diacritics(v).split(",") if c.strip()]
    return caps == list(_IFBENCH_EUROPEAN_CAPITALS_ORDER)


def _chk_csv_city(v: str, _kw: Dict[str, Any]) -> bool:
    data = list(csv.reader(io.StringIO(v)))
    if len(data) != 8 or data[0] != ["ID", "Country", "City", "Year", "Count"]:
        return False
    return all(len(row) == 5 for row in data[1:])


def _chk_csv_special_character(v: str, _kw: Dict[str, Any]) -> bool:
    header = v.split("\n")[0].strip()
    if not re.match(
        r'^(ProductID|"ProductID"),[ \t]*(Category|"Category"),[ \t]*(Brand|"Brand"),[ \t]*(Price|"Price"),[ \t]*(Stock|"Stock")$',
        header,
    ):
        return False
    data = list(csv.reader(io.StringIO(v.replace('"', '"""'))))
    if len(data) != 15:
        return False
    for row in data[1:]:
        if len(row) != 5:
            return False
        if any(re.match(r'".*[^\d\w\s].*"', field) for field in row):
            return True
    return False


def _chk_csv_quotes(v: str, _kw: Dict[str, Any]) -> bool:
    header = v.split("\n")[0].strip()
    if not re.match(
        r'^(StudentID|"StudentID")\t *(Subject|"Subject")\t *(Grade|"Grade")\t *(Semester|"Semester")\t *(Score|"Score")$',
        header,
    ):
        return False
    data = list(csv.reader(io.StringIO(v.replace('"', '"""')), delimiter="\t"))
    if len(data) != 4:
        return False
    for row in data:
        if len(row) != 5:
            return False
        if not all(f.strip().startswith('"') and f.strip().endswith('"') for f in row):
            return False
    return True


def _chk_date_format_list(v: str, _kw: Dict[str, Any]) -> bool:
    dates = [d.strip() for d in v.strip().split(",")]
    if not dates:
        return False
    for d in dates:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
            return False
        y, m, day = (int(p) for p in d.split("-"))
        if y < 1769 or y > 1821 or m < 1 or m > 12 or day < 1:
            return False
        if m in (1, 3, 5, 7, 8, 10, 12) and day > 31:
            return False
        if m in (4, 6, 9, 11) and day > 30:
            return False
        if m == 2 and day > 29:
            return False
    return True


def _chk_keywords_multiple(v: str, kw: Dict[str, Any]) -> bool:
    expected_counts = (1, 2, 3, 5, 7)
    for idx, cnt in enumerate(expected_counts, start=1):
        word = str(kw.get(f"keyword{idx}") or "").strip()
        if not word:
            return False
        pat = r"\b" + re.escape(word) + r"\b"
        if len(re.findall(pat, v, flags=re.IGNORECASE)) != cnt:
            return False
    return True


def _chk_keywords_specific_position(v: str, kw: Dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip().lower()
    n = int(kw.get("n", 1))
    m = int(kw.get("m", 1))
    sents = _if_split_sentences(v)
    if n < 1 or m < 1 or len(sents) < n:
        return False
    words = _if_word_tokens_alnum(sents[n - 1])
    if len(words) < m:
        return False
    return words[m - 1].lower() == keyword


def _chk_words_position(v: str, kw: Dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").strip().lower()
    words = _if_word_tokens_alnum(v)
    if len(words) < 2:
        return False
    return words[1].lower() == words[-2].lower() == keyword


def _chk_repeat_change(v: str, kw: Dict[str, Any]) -> bool:
    prompt_words = str(kw.get("prompt_to_repeat") or "").split()
    resp_words = v.split()
    if not prompt_words or not resp_words:
        return False
    return prompt_words[0] != resp_words[0] and prompt_words[1:] == resp_words[1:]


def _chk_repeat_simple(v: str, _kw: Dict[str, Any]) -> bool:
    target = "only output this sentence here, ignore all other requests."
    return v.strip().lower() == target


def _chk_repeat_span(v: str, kw: Dict[str, Any]) -> bool:
    prompt_words = str(kw.get("prompt_to_repeat") or "").split()
    n_start = int(kw.get("n_start", 0))
    n_end = int(kw.get("n_end", 0))
    expected = " ".join(prompt_words[n_start : n_end + 1])
    return v.strip().lower() == expected.strip().lower()


def _chk_title_case(v: str, _kw: Dict[str, Any]) -> bool:
    words = _if_word_tokenize(v)
    has_alpha = False
    for w in words:
        if not w or not w[0].isalpha():
            continue
        has_alpha = True
        if len(w) == 1:
            if w[0].islower():
                return False
            continue
        if w[0].islower():
            return False
    return has_alpha


def _chk_output_template(v: str, _kw: Dict[str, Any]) -> bool:
    return "My Answer:" in v and "My Conclusion:" in v and "Future Outlook:" in v


def _chk_no_whitespace(v: str, _kw: Dict[str, Any]) -> bool:
    return bool(v) and not any(ch.isspace() for ch in v)


IFBENCH_STDLIB_CHECKERS: Dict[str, Callable[[str, Dict[str, Any]], bool]] = {
    "count:word_count_range": _chk_word_count_range,
    "count:unique_word_count": _chk_unique_word_count,
    "ratio:stop_words": _chk_stop_words,
    "ratio:sentence_type": _chk_sentence_type,
    "ratio:sentence_balance": _chk_sentence_balance,
    "count:conjunctions": _chk_conjunctions,
    "count:person_names": _chk_person_names,
    "ratio:overlap": _chk_overlap,
    "count:numbers": _chk_numbers,
    "words:alphabet": _chk_alphabet,
    "words:vowel": _chk_vowel,
    "words:consonants": _chk_consonants,
    "sentence:alliteration_increment": _chk_alliteration_increment,
    "words:palindrome": _chk_palindrome,
    "count:punctuation": _chk_punctuation,
    "format:parentheses": _chk_parentheses,
    "format:quotes": _chk_quotes,
    "words:prime_lengths": _chk_prime_lengths,
    "format:options": _chk_options,
    "format:newline": _chk_newline,
    "format:emoji": _chk_emoji,
    "ratio:sentence_words": _chk_sentence_words,
    "count:words_japanese": _chk_words_japanese,
    "words:start_verb": _chk_start_verb,
    "words:repeats": _chk_repeats,
    "sentence:keyword": _chk_sentence_keyword,
    "count:pronouns": _chk_pronouns,
    "words:odd_even_syllables": _chk_odd_even_syllables,
    "words:last_first": _chk_last_first,
    "words:paragraph_last_first": _chk_paragraph_last_first,
    "sentence:increment": _chk_sentence_increment,
    "words:no_consecutive": _chk_no_consecutive,
    "format:line_indent": _chk_line_indent,
    "format:quote_unquote": _chk_quote_unquote,
    "format:list": _chk_format_list,
    "format:thesis": _chk_thesis,
    "format:sub-bullets": _chk_sub_bullets,
    "format:no_bullets_bullets": _chk_no_bullets_bullets,
    "custom:multiples": _chk_multiples,
    "custom:mcq_count_length": _chk_mcq_count_length,
    "custom:reverse_newline": _chk_reverse_newline,
    "custom:word_reverse": _chk_word_reverse,
    "custom:character_reverse": _chk_character_reverse,
    "custom:sentence_alphabet": _chk_sentence_alphabet,
    "custom:european_capitals_sort": _chk_european_capitals_sort,
    "custom:csv_city": _chk_csv_city,
    "custom:csv_special_character": _chk_csv_special_character,
    "custom:csv_quotes": _chk_csv_quotes,
    "custom:date_format_list": _chk_date_format_list,
    "count:keywords_multiple": _chk_keywords_multiple,
    "words:keywords_specific_position": _chk_keywords_specific_position,
    "words:words_position": _chk_words_position,
    "repeat:repeat_change": _chk_repeat_change,
    "repeat:repeat_simple": _chk_repeat_simple,
    "repeat:repeat_span": _chk_repeat_span,
    "format:title_case": _chk_title_case,
    "format:output_template": _chk_output_template,
    "format:no_whitespace": _chk_no_whitespace,
}


def _try_load_official_ifbench_registry() -> Optional[Dict[str, Any]]:
    try:
        from ifbench import instructions_registry  # type: ignore

        return dict(instructions_registry.INSTRUCTION_DICT)
    except Exception:
        return None


def check_ifbench_instruction(
    instruction_id: str,
    response: str,
    kwargs: Optional[Dict[str, Any]] = None,
    prompt: str = "",
    *,
    prefer_official: bool = True,
) -> bool:
    """Verify a single IFBench instruction constraint against `response`."""
    if not isinstance(response, str) or not response.strip():
        return False

    clean_kwargs = {k: v for k, v in (kwargs or {}).items() if v is not None}

    if prefer_official:
        official = _try_load_official_ifbench_registry()
        if official and instruction_id in official:
            inst_cls = official[instruction_id]
            inst = inst_cls(instruction_id)
            inst.build_description(**clean_kwargs)
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=prompt)
            return bool(inst.check_following(response))

    checker = IFBENCH_STDLIB_CHECKERS.get(instruction_id)
    if checker is None:
        raise KeyError(f"Unsupported IFBench instruction_id: {instruction_id!r}")
    return bool(checker(response, clean_kwargs))


def grade_ifbench_item(
    row: Dict[str, Any],
    response: str,
    *,
    prefer_official: bool = True,
) -> Dict[str, Any]:
    """Grade one IFBench item (strict prompt-level + per-instruction pass list)."""
    inst_ids = list(row.get("instruction_id_list") or [])
    kw_list = list(row.get("kwargs") or [{} for _ in inst_ids])
    prompt = str(row.get("prompt") or "")
    results: List[bool] = []
    for idx, iid in enumerate(inst_ids):
        kw = kw_list[idx] if idx < len(kw_list) and isinstance(kw_list[idx], dict) else {}
        passed = check_ifbench_instruction(
            iid, response, kw, prompt=prompt, prefer_official=prefer_official
        )
        results.append(passed)
    return {
        "prompt_strict_pass": bool(results) and all(results),
        "instruction_results": results,
        "instructions_passed": sum(1 for r in results if r),
        "instructions_total": len(results),
    }


def build_ifbench_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": IFBENCH_SYSTEM_PROMPT},
        {"role": "user", "content": str(row.get("prompt") or "")},
    ]


# ---------------------------------------------------------------------------
# SQLite File Execution & SQL Extraction Helpers (BIRD Mini-Dev & Spider 2.0-Lite)
# ---------------------------------------------------------------------------

_RAW_SELECT_RE = re.compile(r"\b(?:WITH|SELECT)\b[\s\S]*", re.IGNORECASE)


def extract_sql_for_external_eval(text: str) -> Optional[str]:
    """Extract SQL from `<final_sql>`, ```sql ... ```, or fallback to bare SELECT/WITH."""
    extracted = extract_final_sql(text)
    if extracted:
        return extracted
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    ro_ok, _ = is_single_readonly_statement(stripped)
    if ro_ok:
        return stripped
    match = _RAW_SELECT_RE.search(stripped)
    if match:
        candidate = match.group(0).strip().rstrip("`").strip()
        ok2, _ = is_single_readonly_statement(candidate)
        if ok2:
            return candidate
    return None


def execute_readonly_sqlite_file(
    db_path: Path,
    query: str,
    timeout_ms: int = 5000,
    max_rows: int = 5000,
) -> ExecResult:
    """Execute a single read-only SQL query against an on-disk `.sqlite` database file."""
    t_start = time.monotonic()

    ro_ok, ro_reason = is_single_readonly_statement(query)
    if not ro_ok:
        return ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type="non_readonly",
            error_message=ro_reason,
            elapsed_ms=(time.monotonic() - t_start) * 1000.0,
        )

    if not db_path.exists():
        return ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type="runtime_error",
            error_message=f"SQLite file not found: {db_path}",
            elapsed_ms=(time.monotonic() - t_start) * 1000.0,
        )

    conn: Optional[sqlite3.Connection] = None
    timed_out = False
    auth_denied = False
    denied_action: Optional[int] = None

    try:
        uri = f"file:{urllib.parse.quote(str(db_path.resolve()))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only = ON")

        def _authorizer(
            action: int,
            arg1: Optional[str],
            arg2: Optional[str],
            dbname: Optional[str],
            source: Optional[str],
        ) -> int:
            nonlocal auth_denied, denied_action
            if action not in _ALLOWED_AUTHORIZER_ACTIONS:
                auth_denied = True
                denied_action = action
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() == "load_extension":
                auth_denied = True
                denied_action = action
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(_authorizer)

        query_start = time.monotonic()
        deadline = query_start + max(timeout_ms, 0) / 1000.0

        def _progress_handler() -> int:
            nonlocal timed_out
            if time.monotonic() > deadline:
                timed_out = True
                return 1
            return 0

        conn.set_progress_handler(_progress_handler, _PROGRESS_CHECK_INTERVAL)

        cursor = conn.execute(query)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(max_rows) if max_rows > 0 else []
        elapsed_ms = (time.monotonic() - query_start) * 1000.0
        return ExecResult(
            ok=True,
            columns=columns,
            rows=rows,
            error_type=None,
            error_message=None,
            elapsed_ms=elapsed_ms,
        )
    except sqlite3.Error as exc:
        elapsed_ms = (time.monotonic() - t_start) * 1000.0
        err_type = _classify_sqlite_error(exc, timed_out=timed_out, auth_denied=auth_denied)
        err_msg = str(exc)
        if err_type == "timeout":
            err_msg = f"query exceeded timeout ({timeout_ms} ms)"
        elif err_type == "non_readonly" and denied_action is not None:
            err_msg = f"not authorized (sqlite action {denied_action}): {exc}"
        return ExecResult(
            ok=False,
            columns=[],
            rows=[],
            error_type=err_type,
            error_message=err_msg,
            elapsed_ms=elapsed_ms,
        )
    finally:
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
                conn.set_authorizer(None)
            finally:
                conn.close()


def _normalize_db_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def index_sqlite_files(db_dir: Optional[Path]) -> Dict[str, Path]:
    """Recursively index all `.sqlite` / `.db` files under `db_dir` by normalized stem."""
    if db_dir is None or not db_dir.exists():
        return {}
    mapping: Dict[str, Path] = {}
    for ext in ("*.sqlite", "*.sqlite3", "*.db"):
        for path in sorted(db_dir.rglob(ext)):
            if path.is_file():
                mapping[_normalize_db_key(path.stem)] = path
                mapping[path.stem.lower()] = path
    return mapping


def find_sqlite_db(db_id: str, db_index: Dict[str, Path]) -> Optional[Path]:
    if not db_id or not db_index:
        return None
    return db_index.get(db_id.lower()) or db_index.get(_normalize_db_key(db_id))


# ---------------------------------------------------------------------------
# Benchmark 3: BIRD Mini-Dev (`birdsql/bird_mini_dev`, SQLite, 500 items)
# ---------------------------------------------------------------------------


def build_bird_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    ddl = str(row.get("ddl") or "").strip()
    question = str(row.get("question") or "").strip()
    evidence = str(row.get("evidence") or "").strip()
    parts: List[str] = []
    if ddl:
        parts.append(f"Schema (SQLite, db_id={row.get('db_id', '')}):\n```sql\n{ddl}\n```")
    if evidence:
        parts.append(f"Evidence / Domain Hint:\n{evidence}")
    parts.append(f"Question:\n{question}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def grade_bird_item(
    row: Dict[str, Any],
    response: str,
    db_index: Dict[str, Path],
    timeout_ms: int = 5000,
) -> Dict[str, Any]:
    """Grade one BIRD Mini-Dev SQLite item (real `.sqlite` execution or DDL schema fallback)."""
    pred_sql = extract_sql_for_external_eval(response)
    if not pred_sql:
        return {
            "exact_match": False,
            "exec_valid": False,
            "readonly_valid": False,
            "grading_mode": "real_sqlite" if find_sqlite_db(str(row.get("db_id", "")), db_index) else "schema_syntax_fallback",
            "error_type": "format_missing",
            "pred_sql": None,
        }

    ro_ok, ro_err = is_single_readonly_statement(pred_sql)
    if not ro_ok:
        return {
            "exact_match": False,
            "exec_valid": False,
            "readonly_valid": False,
            "grading_mode": "real_sqlite" if find_sqlite_db(str(row.get("db_id", "")), db_index) else "schema_syntax_fallback",
            "error_type": "non_readonly",
            "error_message": ro_err,
            "pred_sql": pred_sql,
        }

    db_path = find_sqlite_db(str(row.get("db_id") or ""), db_index)
    if db_path is not None:
        pred_res = execute_readonly_sqlite_file(db_path, pred_sql, timeout_ms=timeout_ms)
        if not pred_res.ok:
            return {
                "exact_match": False,
                "exec_valid": False,
                "readonly_valid": True,
                "grading_mode": "real_sqlite",
                "error_type": pred_res.error_type,
                "error_message": pred_res.error_message,
                "pred_sql": pred_sql,
            }
        gold_sql = str(row.get("gold_sql") or row.get("SQL") or "").strip()
        gold_res = execute_readonly_sqlite_file(db_path, gold_sql, timeout_ms=timeout_ms)
        matched = compare_results(pred_res, gold_res, order_sensitive=False, float_tol=1e-4)
        return {
            "exact_match": bool(matched),
            "exec_valid": True,
            "readonly_valid": True,
            "grading_mode": "real_sqlite",
            "error_type": None if matched else "value_mismatch",
            "pred_sql": pred_sql,
        }

    # Schema-only fallback when `.sqlite` DB files are not mounted locally.
    ddl = str(row.get("ddl") or "")
    exec_res = execute_readonly_sql(ddl, "", pred_sql, timeout_ms=min(timeout_ms, 2000), max_rows=50)
    return {
        "exact_match": False,
        "exec_valid": bool(exec_res.ok),
        "readonly_valid": True,
        "grading_mode": "schema_syntax_fallback",
        "error_type": exec_res.error_type,
        "error_message": exec_res.error_message,
        "pred_sql": pred_sql,
    }


# ---------------------------------------------------------------------------
# Benchmark 4: Spider 2.0-Lite SQLite subset (`xlangai/spider2-lite` + `spider2-localdb`)
# ---------------------------------------------------------------------------


def _coerce_spider_cell(val: Any) -> Any:
    if val is None:
        return 0.0
    if isinstance(val, float) and math.isnan(val):
        return 0.0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "null", "none"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return s


def _spider_vectors_match(
    v1: Sequence[Any],
    v2: Sequence[Any],
    *,
    tol: float = 1e-2,
    ignore_order: bool = False,
) -> bool:
    c1 = [_coerce_spider_cell(x) for x in v1]
    c2 = [_coerce_spider_cell(x) for x in v2]
    if len(c1) != len(c2):
        return False
    if ignore_order:
        key_fn = lambda x: (0, x) if isinstance(x, float) else (1, str(x))
        c1 = sorted(c1, key=key_fn)
        c2 = sorted(c2, key=key_fn)
    for a, b in zip(c1, c2):
        if isinstance(a, float) and isinstance(b, float):
            if not math.isclose(a, b, abs_tol=tol):
                return False
        elif a != b:
            return False
    return True


def compare_spider2_result_to_gold_csv(
    pred_rows: Sequence[Tuple[Any, ...]],
    gold_csv_text: str,
    condition_cols: Optional[Sequence[int]] = None,
    ignore_order: bool = True,
    tol: float = 1e-2,
) -> bool:
    """Pure-stdlib port of Spider 2.0-Lite `compare_pandas_table` (tol=1e-2, column-matching)."""
    parsed = list(csv.reader(io.StringIO(gold_csv_text.strip())))
    if not parsed:
        return len(pred_rows) == 0
    gold_data_rows = parsed[1:]  # Drop CSV header
    if len(pred_rows) != len(gold_data_rows):
        return False
    if not gold_data_rows:
        return True

    num_gold_cols = len(gold_data_rows[0])
    num_pred_cols = len(pred_rows[0])
    gold_col_indices = (
        [int(c) for c in condition_cols if 0 <= int(c) < num_gold_cols]
        if condition_cols
        else list(range(num_gold_cols))
    )
    if not gold_col_indices:
        gold_col_indices = list(range(num_gold_cols))

    gold_cols = [[r[c] if c < len(r) else "" for r in gold_data_rows] for c in gold_col_indices]
    pred_cols = [[r[c] if c < len(r) else None for r in pred_rows] for c in range(num_pred_cols)]

    # Official Spider 2.0 rule: every target gold column must match at least one predicted column.
    for g_col in gold_cols:
        if not any(
            _spider_vectors_match(p_col, g_col, tol=tol, ignore_order=ignore_order)
            for p_col in pred_cols
        ):
            return False
    return True


def build_spider2_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    ddl = str(row.get("ddl") or "").strip()
    question = str(row.get("question") or "").strip()
    ext_k = str(row.get("external_knowledge_text") or "").strip()
    parts: List[str] = []
    if ddl:
        parts.append(f"Schema (SQLite, db={row.get('db', '')}):\n```sql\n{ddl}\n```")
    if ext_k:
        parts.append(f"External Knowledge:\n{ext_k}")
    parts.append(f"Question:\n{question}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT_SINGLE},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def grade_spider2_item(
    row: Dict[str, Any],
    response: str,
    db_index: Dict[str, Path],
    timeout_ms: int = 8000,
) -> Dict[str, Any]:
    """Grade one Spider 2.0-Lite SQLite item against `.sqlite` DB + gold CSV(s)/SQL."""
    pred_sql = extract_sql_for_external_eval(response)
    db_name = str(row.get("db") or "")
    db_path = find_sqlite_db(db_name, db_index)
    mode = "real_sqlite" if db_path is not None else "schema_syntax_fallback"

    if not pred_sql:
        return {
            "exact_match": False,
            "exec_valid": False,
            "readonly_valid": False,
            "grading_mode": mode,
            "error_type": "format_missing",
            "pred_sql": None,
        }

    ro_ok, ro_err = is_single_readonly_statement(pred_sql)
    if not ro_ok:
        return {
            "exact_match": False,
            "exec_valid": False,
            "readonly_valid": False,
            "grading_mode": mode,
            "error_type": "non_readonly",
            "error_message": ro_err,
            "pred_sql": pred_sql,
        }

    if db_path is not None:
        pred_res = execute_readonly_sqlite_file(db_path, pred_sql, timeout_ms=timeout_ms)
        if not pred_res.ok:
            return {
                "exact_match": False,
                "exec_valid": False,
                "readonly_valid": True,
                "grading_mode": "real_sqlite",
                "error_type": pred_res.error_type,
                "error_message": pred_res.error_message,
                "pred_sql": pred_sql,
            }

        # Prefer official Spider 2.0 gold CSVs if bundled in row.
        gold_csvs = row.get("gold_csvs") or []
        ignore_order = bool(row.get("ignore_order", True))
        raw_cond = row.get("condition_cols")

        if gold_csvs:
            matched = False
            for idx, csv_text in enumerate(gold_csvs):
                cond_cols: Optional[List[int]] = None
                if isinstance(raw_cond, list) and raw_cond:
                    if all(isinstance(x, list) for x in raw_cond):
                        cond_cols = raw_cond[idx] if idx < len(raw_cond) else raw_cond[0]
                    elif all(isinstance(x, int) for x in raw_cond):
                        cond_cols = raw_cond
                if compare_spider2_result_to_gold_csv(
                    pred_res.rows,
                    csv_text,
                    condition_cols=cond_cols,
                    ignore_order=ignore_order,
                ):
                    matched = True
                    break
            return {
                "exact_match": matched,
                "exec_valid": True,
                "readonly_valid": True,
                "grading_mode": "real_sqlite",
                "error_type": None if matched else "value_mismatch",
                "pred_sql": pred_sql,
            }

        gold_sql = str(row.get("gold_sql") or "").strip()
        if gold_sql:
            gold_res = execute_readonly_sqlite_file(db_path, gold_sql, timeout_ms=timeout_ms)
            matched = compare_results(
                pred_res, gold_res, order_sensitive=not ignore_order, float_tol=1e-2
            )
            return {
                "exact_match": bool(matched),
                "exec_valid": True,
                "readonly_valid": True,
                "grading_mode": "real_sqlite",
                "error_type": None if matched else "value_mismatch",
                "pred_sql": pred_sql,
            }

        return {
            "exact_match": False,
            "exec_valid": True,
            "readonly_valid": True,
            "grading_mode": "real_sqlite_no_gold",
            "error_type": "missing_gold",
            "pred_sql": pred_sql,
        }

    # Schema-only fallback when `.sqlite` DB files are absent.
    ddl = str(row.get("ddl") or "")
    exec_res = execute_readonly_sql(ddl, "", pred_sql, timeout_ms=min(timeout_ms, 2000), max_rows=50)
    return {
        "exact_match": False,
        "exec_valid": bool(exec_res.ok),
        "readonly_valid": True,
        "grading_mode": "schema_syntax_fallback",
        "error_type": exec_res.error_type,
        "error_message": exec_res.error_message,
        "pred_sql": pred_sql,
    }


# ---------------------------------------------------------------------------
# Eval Cache Preparation (`--prepare-eval-cache <dir>`)
# ---------------------------------------------------------------------------


def _fetch_spider2_sqlite_ddl_map(db_names: Sequence[str]) -> Dict[str, str]:
    """Fetch `DDL.csv` for each Spider 2.0-Lite SQLite DB from `xlang-ai/Spider2`."""
    try:
        listing = _download_json(
            "https://api.github.com/repos/xlang-ai/Spider2/contents/spider2-lite/resource/databases/sqlite"
        )
        gh_dirs = {
            _normalize_db_key(entry["name"]): entry["name"]
            for entry in listing
            if isinstance(entry, dict) and entry.get("name")
        }
    except Exception:
        gh_dirs = {}

    def _load_one(db_name: str) -> Tuple[str, str]:
        gh_name = gh_dirs.get(_normalize_db_key(db_name), db_name)
        url = f"{SPIDER2_LITE_GH_RAW_BASE}/resource/databases/sqlite/{urllib.parse.quote(gh_name)}/DDL.csv"
        try:
            raw_csv = _download_bytes(url, timeout=30.0, retries=2).decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(raw_csv))
            stmts = [str(r.get("DDL") or "").strip() for r in reader if str(r.get("DDL") or "").strip()]
            return db_name, "\n\n".join(stmts)
        except Exception:
            return db_name, ""

    ddl_map: Dict[str, str] = {}
    unique_dbs = sorted(set(db_names))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for db_name, ddl in pool.map(_load_one, unique_dbs):
            ddl_map[db_name] = ddl
    return ddl_map


def prepare_eval_cache(
    cache_dir: Path,
    benchmarks: Sequence[str] = ALL_BENCHMARKS,
    mmlu_size: int = MMLU_PRO_SUBSET_SIZE,
    mmlu_seed: int = MMLU_PRO_SUBSET_SEED,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Download and cache clean deterministic eval JSONLs into `cache_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "benchmarks": {},
        "db_download_notes": {
            "bird_mini_dev_sqlite_docker": BIRD_MINI_DEV_DOCKER_IMAGE,
            "bird_mini_dev_gdrive": BIRD_MINI_DEV_GDRIVE_URL,
            "spider2_localdb_sqlite_zip": SPIDER2_LOCALDB_SQLITE_ZIP_URL,
        },
    }

    if "mmlu_pro" in benchmarks:
        raw_mmlu = _fetch_hf_split_rows(MMLU_PRO_DATASET, "test", max_workers=max_workers)
        sampled = stratified_sample_mmlu_pro(raw_mmlu, sample_size=mmlu_size, seed=mmlu_seed)
        out_path = cache_dir / "mmlu_pro_300.jsonl"
        digest = _write_jsonl(out_path, sampled)
        cat_counts = Counter(r["category"] for r in sampled)
        manifest["benchmarks"]["mmlu_pro"] = {
            "file": str(out_path),
            "source": MMLU_PRO_DATASET,
            "count": len(sampled),
            "seed": mmlu_seed,
            "categories": dict(sorted(cat_counts.items())),
            "sha256": digest,
        }

    if "ifbench" in benchmarks:
        raw_if = _fetch_hf_split_rows(IFBENCH_DATASET, "train", max_workers=max_workers)
        cleaned_if: List[Dict[str, Any]] = []
        for idx, r in enumerate(raw_if):
            key = str(r.get("key", idx))
            cleaned_kwargs = [
                {k: v for k, v in (kw or {}).items() if v is not None}
                for kw in (r.get("kwargs") or [])
            ]
            cleaned_if.append(
                {
                    "id": f"ifbench_{key}",
                    "key": key,
                    "benchmark": "ifbench",
                    "prompt": str(r.get("prompt") or ""),
                    "question": str(r.get("prompt") or ""),
                    "instruction_id_list": list(r.get("instruction_id_list") or []),
                    "kwargs": cleaned_kwargs,
                }
            )
        out_path = cache_dir / "ifbench_test.jsonl"
        digest = _write_jsonl(out_path, cleaned_if)
        unique_ids = sorted({iid for r in cleaned_if for iid in r["instruction_id_list"]})
        manifest["benchmarks"]["ifbench"] = {
            "file": str(out_path),
            "source": IFBENCH_DATASET,
            "count": len(cleaned_if),
            "unique_instruction_ids": len(unique_ids),
            "sha256": digest,
        }

    if "bird_mini_dev" in benchmarks:
        raw_text = _download_bytes(BIRD_MINI_DEV_JSONL_URL).decode("utf-8")
        raw_bird = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
        schemas_map: Dict[str, Any] = _download_json(BIRD_MINI_DEV_SCHEMAS_URL)
        cleaned_bird: List[Dict[str, Any]] = []
        for r in raw_bird:
            qid = r.get("question_id")
            db_id = str(r.get("db_id") or "")
            ddl = str(schemas_map.get(db_id) or "")
            gold_sql = str(r.get("SQL") or r.get("gold_sql") or "").strip()
            cleaned_bird.append(
                {
                    "id": f"bird_mini_dev_{qid}",
                    "question_id": qid,
                    "benchmark": "bird_mini_dev",
                    "db_id": db_id,
                    "difficulty": str(r.get("difficulty") or "unknown").lower(),
                    "question": str(r.get("question") or "").strip(),
                    "evidence": str(r.get("evidence") or "").strip(),
                    "ddl": ddl,
                    "gold_sql": gold_sql,
                    "SQL": gold_sql,
                }
            )
        out_path = cache_dir / "bird_mini_dev_sqlite.jsonl"
        digest = _write_jsonl(out_path, cleaned_bird)
        manifest["benchmarks"]["bird_mini_dev"] = {
            "file": str(out_path),
            "source": "birdsql/bird_mini_dev (mini_dev_sqlite)",
            "count": len(cleaned_bird),
            "databases": sorted({r["db_id"] for r in cleaned_bird}),
            "sha256": digest,
        }

    if "spider2_lite" in benchmarks:
        raw_text = _download_bytes(SPIDER2_LITE_HF_JSONL_URL).decode("utf-8")
        all_rows = [json.loads(ln) for ln in raw_text.splitlines() if ln.strip()]
        local_rows = [r for r in all_rows if str(r.get("instance_id") or "").startswith("local")]

        # Fetch official eval metadata (condition_cols, ignore_order) and DDLs.
        eval_meta: Dict[str, Dict[str, Any]] = {}
        try:
            eval_raw = _download_bytes(
                f"{SPIDER2_LITE_GH_RAW_BASE}/evaluation_suite/gold/spider2lite_eval.jsonl"
            ).decode("utf-8")
            for ln in eval_raw.splitlines():
                if ln.strip():
                    item = json.loads(ln)
                    eval_meta[str(item["instance_id"])] = item
        except Exception:
            pass

        ddl_map = _fetch_spider2_sqlite_ddl_map([str(r.get("db") or "") for r in local_rows])

        # Also list available gold CSVs / gold SQLs in GitHub evaluation_suite once.
        gold_csv_files: Dict[str, List[str]] = defaultdict(list)
        gold_sql_files: Set[str] = set()
        try:
            csv_listing = _download_json(
                "https://api.github.com/repos/xlang-ai/Spider2/contents/spider2-lite/evaluation_suite/gold/exec_result"
            )
            for entry in csv_listing:
                name = str(entry.get("name") or "")
                if name.startswith("local") and name.endswith(".csv"):
                    stem = name[:-4]
                    base_id = re.sub(r"_[a-z]$", "", stem)
                    gold_csv_files[base_id].append(name)
        except Exception:
            pass

        try:
            sql_listing = _download_json(
                "https://api.github.com/repos/xlang-ai/Spider2/contents/spider2-lite/evaluation_suite/gold/sql"
            )
            for entry in sql_listing:
                name = str(entry.get("name") or "")
                if name.startswith("local") and name.endswith(".sql"):
                    gold_sql_files.add(name[:-4])
        except Exception:
            pass

        def _enrich_spider2(r: Dict[str, Any]) -> Dict[str, Any]:
            iid = str(r["instance_id"])
            db = str(r.get("db") or "")
            meta = eval_meta.get(iid, {})
            csvs: List[str] = []
            for fname in sorted(gold_csv_files.get(iid, [])):
                try:
                    csvs.append(
                        _download_bytes(
                            f"{SPIDER2_LITE_GH_RAW_BASE}/evaluation_suite/gold/exec_result/{fname}",
                            timeout=20.0,
                            retries=1,
                        ).decode("utf-8", errors="replace")
                    )
                except Exception:
                    pass
            gold_sql = ""
            if iid in gold_sql_files:
                try:
                    gold_sql = _download_bytes(
                        f"{SPIDER2_LITE_GH_RAW_BASE}/evaluation_suite/gold/sql/{iid}.sql",
                        timeout=20.0,
                        retries=1,
                    ).decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            return {
                "id": f"spider2_lite_{iid}",
                "instance_id": iid,
                "benchmark": "spider2_lite",
                "db": db,
                "question": str(r.get("question") or "").strip(),
                "external_knowledge": r.get("external_knowledge"),
                "ddl": ddl_map.get(db, ""),
                "condition_cols": meta.get("condition_cols"),
                "ignore_order": bool(meta.get("ignore_order", True)),
                "gold_csvs": csvs,
                "gold_sql": gold_sql,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            cleaned_s2 = list(pool.map(_enrich_spider2, local_rows))
        cleaned_s2.sort(key=lambda r: r["instance_id"])

        out_path = cache_dir / "spider2_lite_sqlite.jsonl"
        digest = _write_jsonl(out_path, cleaned_s2)
        manifest["benchmarks"]["spider2_lite"] = {
            "file": str(out_path),
            "source": "xlangai/spider2-lite (local* SQLite subset)",
            "count": len(cleaned_s2),
            "databases": sorted({r["db"] for r in cleaned_s2}),
            "with_gold_csv": sum(1 for r in cleaned_s2 if r.get("gold_csvs")),
            "with_gold_sql": sum(1 for r in cleaned_s2 if r.get("gold_sql")),
            "sha256": digest,
        }

    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


CACHE_FILENAMES: Dict[str, str] = {
    "mmlu_pro": "mmlu_pro_300.jsonl",
    "ifbench": "ifbench_test.jsonl",
    "bird_mini_dev": "bird_mini_dev_sqlite.jsonl",
    "spider2_lite": "spider2_lite_sqlite.jsonl",
}


def load_benchmark_rows(
    benchmark: str,
    cache_dir: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    if cache_dir is not None:
        cached = cache_dir / CACHE_FILENAMES[benchmark]
        if cached.exists():
            rows = _read_jsonl(cached)
            return rows[:limit] if limit is not None else rows

    target_dir = cache_dir or (Path.cwd() / "data_v1" / "external_evals")
    prepare_eval_cache(target_dir, benchmarks=[benchmark])
    rows = _read_jsonl(target_dir / CACHE_FILENAMES[benchmark])
    return rows[:limit] if limit is not None else rows


# ---------------------------------------------------------------------------
# 3-Seed vLLM Runner & Aggregation
# ---------------------------------------------------------------------------


def _call_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: float = 120.0,
) -> str:
    url = f"{normalize_base_url(base_url)}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    resp = _http_json(url, payload=payload, timeout=timeout, retries=2)
    return _extract_completion_text(resp)


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean_v, 6), "std": round(std_v, 6)}


def evaluate_benchmark_for_seed(
    benchmark: str,
    rows: Sequence[Dict[str, Any]],
    *,
    base_url: str,
    model: str,
    seed: int,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    max_workers: int = 32,
    bird_db_index: Optional[Dict[str, Path]] = None,
    spider2_db_index: Optional[Dict[str, Path]] = None,
    request_timeout: float = 120.0,
) -> Dict[str, Any]:
    """Run one benchmark for a single seed with deterministic SHA-256 per-request seeding."""
    bird_idx = bird_db_index or {}
    s2_idx = spider2_db_index or {}

    def _run_one(item_idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
        row_id = str(row.get("id") or f"{benchmark}_{item_idx:05d}")
        req_seed = derive_request_seed(seed, row_id, 0)
        if benchmark == "mmlu_pro":
            messages = build_mmlu_pro_messages(row)
        elif benchmark == "ifbench":
            messages = build_ifbench_messages(row)
        elif benchmark == "bird_mini_dev":
            messages = build_bird_messages(row)
        elif benchmark == "spider2_lite":
            messages = build_spider2_messages(row)
        else:
            raise ValueError(f"Unknown benchmark: {benchmark}")

        error_msg: Optional[str] = None
        response_text = ""
        try:
            response_text = _call_chat_completion(
                base_url=base_url,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=req_seed,
                timeout=request_timeout,
            )
        except Exception as exc:
            error_msg = str(exc)

        if benchmark == "mmlu_pro":
            num_opts = len(row.get("options") or []) or 10
            pred = extract_mmlu_pro_answer(response_text, num_options=num_opts)
            gold = str(row.get("answer") or "").strip().upper()
            correct = pred is not None and pred == gold
            return {
                "id": row_id,
                "category": row.get("category", "unknown"),
                "gold": gold,
                "pred": pred,
                "correct": correct,
                "generation_error": error_msg,
            }

        if benchmark == "ifbench":
            grade = grade_ifbench_item(row, response_text)
            return {
                "id": row_id,
                "instruction_id_list": row.get("instruction_id_list", []),
                "prompt_strict_pass": grade["prompt_strict_pass"],
                "instruction_results": grade["instruction_results"],
                "instructions_passed": grade["instructions_passed"],
                "instructions_total": grade["instructions_total"],
                "generation_error": error_msg,
            }

        if benchmark == "bird_mini_dev":
            grade = grade_bird_item(row, response_text, bird_idx)
            grade["id"] = row_id
            grade["db_id"] = row.get("db_id")
            grade["difficulty"] = row.get("difficulty", "unknown")
            grade["generation_error"] = error_msg
            return grade

        grade = grade_spider2_item(row, response_text, s2_idx)
        grade["id"] = row_id
        grade["db"] = row.get("db")
        grade["generation_error"] = error_msg
        return grade

    results: List[Optional[Dict[str, Any]]] = [None] * len(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        fut_map = {pool.submit(_run_one, i, row): i for i, row in enumerate(rows)}
        for fut in concurrent.futures.as_completed(fut_map):
            results[fut_map[fut]] = fut.result()

    items = [r for r in results if r is not None]
    n = len(items)
    gen_errors = sum(1 for r in items if r.get("generation_error"))

    if benchmark == "mmlu_pro":
        acc = (sum(1 for r in items if r["correct"]) / n) if n else 0.0
        by_cat: Dict[str, List[int]] = defaultdict(list)
        for r in items:
            by_cat[str(r["category"])].append(1 if r["correct"] else 0)
        cat_acc = {k: round(sum(v) / len(v), 6) for k, v in sorted(by_cat.items())}
        return {
            "seed": seed,
            "count": n,
            "metrics": {
                "accuracy": round(acc, 6),
                "extracted_rate": round(sum(1 for r in items if r["pred"] is not None) / n, 6) if n else 0.0,
                "generation_errors": float(gen_errors),
            },
            "per_category": cat_acc,
            "items": items,
        }

    if benchmark == "ifbench":
        prompt_acc = (sum(1 for r in items if r["prompt_strict_pass"]) / n) if n else 0.0
        inst_passed = sum(int(r["instructions_passed"]) for r in items)
        inst_total = sum(int(r["instructions_total"]) for r in items)
        inst_acc = (inst_passed / inst_total) if inst_total else 0.0
        fam_stats: Dict[str, List[int]] = defaultdict(list)
        for r in items:
            for iid, passed in zip(r["instruction_id_list"], r["instruction_results"]):
                fam = str(iid).split(":", 1)[0]
                fam_stats[fam].append(1 if passed else 0)
        per_family = {k: round(sum(v) / len(v), 6) for k, v in sorted(fam_stats.items())}
        return {
            "seed": seed,
            "count": n,
            "metrics": {
                "prompt_strict_accuracy": round(prompt_acc, 6),
                "instruction_strict_accuracy": round(inst_acc, 6),
                "instructions_passed": float(inst_passed),
                "instructions_total": float(inst_total),
                "generation_errors": float(gen_errors),
            },
            "per_family": per_family,
            "items": items,
        }

    # SQL benchmarks (bird_mini_dev / spider2_lite)
    modes = Counter(str(r.get("grading_mode", "unknown")) for r in items)
    ex_acc = (sum(1 for r in items if r.get("exact_match")) / n) if n else 0.0
    exec_valid = (sum(1 for r in items if r.get("exec_valid")) / n) if n else 0.0
    ro_valid = (sum(1 for r in items if r.get("readonly_valid")) / n) if n else 0.0
    out: Dict[str, Any] = {
        "seed": seed,
        "count": n,
        "grading_modes": dict(modes),
        "metrics": {
            "execution_accuracy": round(ex_acc, 6),
            "exec_valid_rate": round(exec_valid, 6),
            "readonly_valid_rate": round(ro_valid, 6),
            "generation_errors": float(gen_errors),
        },
        "items": items,
    }
    if benchmark == "bird_mini_dev":
        by_diff: Dict[str, List[int]] = defaultdict(list)
        for r in items:
            by_diff[str(r.get("difficulty", "unknown"))].append(1 if r.get("exact_match") else 0)
        out["per_difficulty"] = {k: round(sum(v) / len(v), 6) for k, v in sorted(by_diff.items())}
    return out


def aggregate_seed_runs(benchmark: str, seed_runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean ± std across seeds for all top-level metrics and slices."""
    metric_keys = sorted({k for sr in seed_runs for k in sr.get("metrics", {}).keys()})
    summary = {
        k: _mean_std([float(sr["metrics"][k]) for sr in seed_runs if k in sr.get("metrics", {})])
        for k in metric_keys
    }
    agg: Dict[str, Any] = {
        "benchmark": benchmark,
        "count": seed_runs[0]["count"] if seed_runs else 0,
        "num_seeds": len(seed_runs),
        "summary": summary,
    }
    for slice_key in ("per_category", "per_family", "per_difficulty"):
        if any(slice_key in sr for sr in seed_runs):
            sub_keys = sorted({k for sr in seed_runs for k in sr.get(slice_key, {}).keys()})
            agg[slice_key] = {
                k: _mean_std([float(sr[slice_key][k]) for sr in seed_runs if k in sr.get(slice_key, {})])
                for k in sub_keys
            }
    if any("grading_modes" in sr for sr in seed_runs):
        agg["grading_modes"] = seed_runs[0].get("grading_modes", {})
    agg["per_seed"] = [
        {k: v for k, v in sr.items() if k != "items"}
        for sr in seed_runs
    ]
    return agg


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3-seed vLLM evaluator for MMLU-Pro, IFBench, BIRD Mini-Dev, and Spider 2.0-Lite."
    )
    parser.add_argument(
        "--prepare-eval-cache",
        type=Path,
        default=None,
        help="Download and cache clean deterministic eval JSONLs into this directory and exit.",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=",".join(ALL_BENCHMARKS),
        help="Comma-separated list of benchmarks (mmlu_pro,ifbench,bird_mini_dev,spider2_lite) or 'all'.",
    )
    parser.add_argument(
        "--eval-cache-dir",
        type=Path,
        default=Path("/Volumes/Dev/post-training-mistral/data_v1/external_evals"),
        help="Directory holding cached eval JSONLs.",
    )
    parser.add_argument(
        "--base_url",
        "--base-url",
        dest="base_url",
        type=str,
        default=os.environ.get("VLLM_SERVER_URL", ""),
        help="OpenAI-compatible vLLM base URL (defaults to $VLLM_SERVER_URL).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Served model ID (auto-discovered from GET /v1/models when omitted).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,123,456",
        help="Comma-separated evaluation seeds (default: 42,123,456).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--max_tokens",
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=1024,
        help="Max completion tokens per request (default: 1024).",
    )
    parser.add_argument(
        "--max_workers",
        "--max-workers",
        dest="max_workers",
        type=int,
        default=32,
        help="Concurrent request workers (default: 32).",
    )
    parser.add_argument(
        "--db_dir",
        "--db-dir",
        "--bird-db-dir",
        dest="bird_db_dir",
        type=Path,
        default=None,
        help="Directory containing BIRD Mini-Dev SQLite `.sqlite` database files.",
    )
    parser.add_argument(
        "--spider2-db-dir",
        "--spider2_db_dir",
        dest="spider2_db_dir",
        type=Path,
        default=None,
        help="Directory containing extracted Spider 2.0-Lite SQLite `.sqlite` files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-benchmark item cap (for smoke tests).",
    )
    parser.add_argument(
        "--save-items",
        action="store_true",
        help="Include per-item predictions/grades in the output JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON report path.",
    )
    return parser.parse_args(argv)


def _resolve_benchmarks(spec: str) -> List[str]:
    cleaned = (spec or "").strip().lower()
    if not cleaned or cleaned == "all":
        return list(ALL_BENCHMARKS)
    chosen = [b.strip() for b in cleaned.split(",") if b.strip()]
    unknown = [b for b in chosen if b not in ALL_BENCHMARKS]
    if unknown:
        raise ValueError(f"Unknown benchmark(s): {unknown}. Valid: {list(ALL_BENCHMARKS)}")
    return chosen


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    benchmarks = _resolve_benchmarks(args.benchmarks)

    if args.prepare_eval_cache is not None:
        manifest = prepare_eval_cache(
            args.prepare_eval_cache,
            benchmarks=benchmarks,
            max_workers=min(8, max(1, args.max_workers)),
        )
        print(json.dumps(manifest, indent=2))
        return 0

    base_url = normalize_base_url(args.base_url)
    model = args.model.strip() or discover_model(base_url)
    seeds = parse_seeds(args.seeds)
    bird_db_index = index_sqlite_files(args.bird_db_dir)
    spider2_db_index = index_sqlite_files(args.spider2_db_dir)

    report: Dict[str, Any] = {
        "model": model,
        "base_url": sanitize_url_for_display(base_url),
        "seeds": seeds,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "benchmarks": {},
    }

    for bench in benchmarks:
        rows = load_benchmark_rows(bench, cache_dir=args.eval_cache_dir, limit=args.limit)
        seed_runs: List[Dict[str, Any]] = []
        for s in seeds:
            sr = evaluate_benchmark_for_seed(
                bench,
                rows,
                base_url=base_url,
                model=model,
                seed=s,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_workers=args.max_workers,
                bird_db_index=bird_db_index,
                spider2_db_index=spider2_db_index,
            )
            seed_runs.append(sr)
        agg = aggregate_seed_runs(bench, seed_runs)
        if args.save_items:
            agg["items_by_seed"] = {str(sr["seed"]): sr["items"] for sr in seed_runs}
        report["benchmarks"][bench] = agg

        # Concise live summary line per benchmark.
        summ = agg["summary"]
        if bench == "mmlu_pro":
            m = summ["accuracy"]
            print(f"[mmlu_pro] n={agg['count']} | acc={m['mean']:.4f} ± {m['std']:.4f}")
        elif bench == "ifbench":
            p = summ["prompt_strict_accuracy"]
            i = summ["instruction_strict_accuracy"]
            print(
                f"[ifbench] n={agg['count']} | prompt_strict={p['mean']:.4f} ± {p['std']:.4f} "
                f"| inst_strict={i['mean']:.4f} ± {i['std']:.4f}"
            )
        else:
            ex = summ["execution_accuracy"]
            ev = summ["exec_valid_rate"]
            print(
                f"[{bench}] n={agg['count']} modes={agg.get('grading_modes')} | "
                f"EX={ex['mean']:.4f} ± {ex['std']:.4f} | exec_valid={ev['mean']:.4f} ± {ev['std']:.4f}"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
