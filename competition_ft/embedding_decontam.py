"""Multi-layer decontamination auditor & filter (exact hash + 8/13-gram + embedding cosine).

Audits one or more training JSONL/JSON files against one or more evaluation /
blocklist JSONL/JSON files (DualDB-Eval, BIRD Mini-Dev, Spider 2.0-Lite,
IFBench, MMLU-Pro, Global-MMLU-Lite, IFStruct, EnterpriseOps-Gym, HLE).

Four contamination filters are evaluated per training row against every eval
benchmark:
  1. Exact normalized question hash match (`exact_q`)
  2. Exact normalized SQL hash match when gold SQL is present (`exact_sql`)
  3. Word 8-gram AND word 13-gram overlap (`ngram_8_hits`, `ngram_13_hits`)
  4. Embedding cosine similarity (`cosine_hits`, default threshold 0.85):
     - `--backend tfidf` (default on CPU, pure Python stdlib): L2-normalized
       word-unigram + word-bigram + char 3-5gram TF-IDF sparse inverted-index
       dot product.
     - `--backend dense --embed-model BAAI/bge-small-en-v1.5`: dense neural
       embeddings via `sentence_transformers` or `transformers` + `torch`
       (automatically runs on CUDA when available inside GPU containers).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from competition_ft.decontamination import (
        load_records,
        normalize_sql,
        normalize_text,
        sha256_hex,
        tokenize_words,
        word_ngrams,
    )
    from competition_ft.sql_verifier import extract_final_sql
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from decontamination import (  # type: ignore
        load_records,
        normalize_sql,
        normalize_text,
        sha256_hex,
        tokenize_words,
        word_ngrams,
    )
    from sql_verifier import extract_final_sql  # type: ignore


DEFAULT_COSINE_THRESHOLD = 0.85
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

_SQL_START_RE = re.compile(
    r"^\s*(?:WITH\b|SELECT\b|EXPLAIN\b|PRAGMA\b|VALUES\b)",
    re.IGNORECASE,
)
_TASK_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:Task|Question|Prompt)\s*:\s*\n?(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_SCHEMA_FENCE_RE = re.compile(r"Schema[^`]*```sql.*?```", re.IGNORECASE | re.DOTALL)


def _strip_sql_leading_comments(sql: str) -> str:
    s = sql.lstrip()
    while True:
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl == -1 else s[nl + 1 :].lstrip()
        elif s.startswith("/*"):
            end = s.find("*/")
            s = "" if end == -1 else s[end + 2 :].lstrip()
        else:
            break
    return s


def looks_like_sql(text: str) -> bool:
    """Return True if `text` is a plausible SQL query (avoids matching MCQ letters like 'A')."""
    if not isinstance(text, str):
        return False
    cleaned = _strip_sql_leading_comments(text).strip()
    if len(cleaned) < 8:
        return False
    return _SQL_START_RE.match(cleaned) is not None


def _extract_user_text_from_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    user_parts: List[str] = []
    for msg in messages:
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                user_parts.append(content.strip())
    if not user_parts:
        return ""
    joined = "\n".join(user_parts)
    # If the user message wraps a schema DDL + Task/Question, isolate the task text.
    without_schema = _SCHEMA_FENCE_RE.sub("", joined).strip()
    m = _TASK_MARKER_RE.search(without_schema)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return without_schema or joined


def extract_prompt_text(row: Dict[str, Any]) -> str:
    """Extract the primary natural-language question/prompt from heterogeneous benchmark schemas."""
    for key in (
        "question",
        "prompt_question",
        "nl_question",
        "problem",
        "instruction",
        "prompt",
        "input",
        "text",
    ):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    for msg_key in ("prompt", "messages"):
        val = row.get(msg_key)
        if isinstance(val, list):
            extracted = _extract_user_text_from_messages(val)
            if extracted:
                return extracted
    return ""


def extract_gold_sql(row: Dict[str, Any]) -> str:
    """Extract gold SQL when present; ignores non-SQL answer fields (e.g. MMLU-Pro options)."""
    for key in ("gold_sql", "SQL", "sql", "query"):
        val = row.get(key)
        if isinstance(val, str) and val.strip() and looks_like_sql(val):
            return val.strip()

    ans = row.get("answer")
    if isinstance(ans, str) and ans.strip() and looks_like_sql(ans):
        return ans.strip()

    msgs = row.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "assistant":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    extracted = extract_final_sql(content)
                    if extracted and looks_like_sql(extracted):
                        return extracted.strip()
                break
    return ""


def _row_id(row: Dict[str, Any], prefix: str, idx: int) -> str:
    for key in ("id", "question_id", "instance_id", "key", "uid"):
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"{prefix}_{idx:06d}"


# ---------------------------------------------------------------------------
# Fast Stdlib TF-IDF Sparse Vectorizer (word 1-2grams + char 3-5grams)
# ---------------------------------------------------------------------------


def extract_tfidf_features(text: str) -> Counter[str]:
    """Extract word unigrams, word bigrams, and character 3-5grams from normalized text."""
    norm = normalize_text(text)
    if not norm:
        return Counter()

    counts: Counter[str] = Counter()
    words = tokenize_words(norm)
    for w in words:
        counts[f"w:{w}"] += 1
    for i in range(len(words) - 1):
        counts[f"b:{words[i]}_{words[i + 1]}"] += 1

    padded = f" {norm} "
    n_chars = len(padded)
    for k in (3, 4, 5):
        if n_chars >= k:
            prefix = f"c{k}:"
            for i in range(n_chars - k + 1):
                counts[prefix + padded[i : i + k]] += 1
    return counts


def _feature_group_weight(feat: str) -> float:
    if feat.startswith("w:"):
        return 1.0
    if feat.startswith("b:"):
        return 0.5
    return 0.5


def compute_tfidf_max_cosines(
    train_texts: Sequence[str],
    eval_benchmarks: Sequence[Tuple[str, Sequence[str]]],
    *,
    high_df_char_cutoff: float = 0.45,
) -> Tuple[Dict[str, List[float]], Dict[str, List[int]]]:
    """Compute max cosine similarity and argmax eval index per (benchmark, train_row).

    Uses an inverted index over L2-normalized sparse TF-IDF vectors (word 1-2grams
    + char 3-5grams). Runs in <2s for thousands of train x thousands of eval items
    with zero external dependencies.
    """
    n_train = len(train_texts)
    max_cos_by_bench: Dict[str, List[float]] = {}
    best_idx_by_bench: Dict[str, List[int]] = {}

    if n_train == 0:
        for bname, _ in eval_benchmarks:
            max_cos_by_bench[bname] = []
            best_idx_by_bench[bname] = []
        return max_cos_by_bench, best_idx_by_bench

    eval_texts_flat: List[str] = []
    eval_bench_slices: List[Tuple[str, int, int]] = []
    for bname, texts in eval_benchmarks:
        start = len(eval_texts_flat)
        eval_texts_flat.extend(texts)
        end = len(eval_texts_flat)
        eval_bench_slices.append((bname, start, end))
        max_cos_by_bench[bname] = [0.0] * n_train
        best_idx_by_bench[bname] = [-1] * n_train

    n_eval_total = len(eval_texts_flat)
    if n_eval_total == 0:
        return max_cos_by_bench, best_idx_by_bench

    eval_feats = [extract_tfidf_features(t) for t in eval_texts_flat]
    train_feats = [extract_tfidf_features(t) for t in train_texts]

    # Document frequencies across eval + train for smooth IDF.
    df: Counter[str] = Counter()
    eval_df: Counter[str] = Counter()
    for fc in eval_feats:
        for feat in fc:
            df[feat] += 1
            eval_df[feat] += 1
    for fc in train_feats:
        for feat in fc:
            df[feat] += 1

    total_docs = n_eval_total + n_train
    # Prune ultra-common boilerplate char n-grams only on large eval corpora so
    # inverted-index posting lists stay sparse and fast (<2s on thousands x thousands).
    char_df_limit = int(high_df_char_cutoff * n_eval_total) if n_eval_total >= 120 else n_eval_total + 1

    # Compute IDF across the FULL corpus vocabulary so train-only terms properly
    # contribute to each training vector's L2 norm denominator.
    idf_map: Dict[str, float] = {}
    for feat, total_df in df.items():
        if feat[0] == "c" and eval_df.get(feat, 0) > char_df_limit:
            continue
        idf_val = math.log((1.0 + total_docs) / (1.0 + total_df)) + 1.0
        idf_map[feat] = idf_val * _feature_group_weight(feat)

    def _to_unit_sparse(fc: Counter[str], keep_vocab: Optional[Set[str]] = None) -> List[Tuple[str, float]]:
        items: List[Tuple[str, float]] = []
        norm_sq = 0.0
        for feat, cnt in fc.items():
            w_idf = idf_map.get(feat)
            if w_idf is None:
                continue
            val = (1.0 + math.log(cnt)) * w_idf if cnt > 1 else w_idf
            norm_sq += val * val
            if keep_vocab is None or feat in keep_vocab:
                items.append((feat, val))
        if norm_sq <= 0.0 or not items:
            return []
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [(f, v * inv_norm) for f, v in items]

    # Precompute eval unit vectors once, then query per benchmark via inverted index.
    eval_vocab: Set[str] = {feat for feat in eval_df if feat in idf_map}
    train_unit_vecs: List[List[Tuple[str, float]]] = [
        _to_unit_sparse(fc, keep_vocab=eval_vocab) if fc else [] for fc in train_feats
    ]

    for bname, start, end in eval_bench_slices:
        if start == end:
            continue
        postings_ids: Dict[str, List[int]] = defaultdict(list)
        postings_wts: Dict[str, List[float]] = defaultdict(list)
        for local_idx, global_idx in enumerate(range(start, end)):
            vec = _to_unit_sparse(eval_feats[global_idx])
            for feat, wt in vec:
                postings_ids[feat].append(local_idx)
                postings_wts[feat].append(wt)

        bench_max = max_cos_by_bench[bname]
        bench_best = best_idx_by_bench[bname]

        for t_idx, t_vec in enumerate(train_unit_vecs):
            if not t_vec:
                continue
            scores: Dict[int, float] = {}
            for feat, t_wt in t_vec:
                e_ids = postings_ids.get(feat)
                if e_ids is None:
                    continue
                e_wts = postings_wts[feat]
                for e_id, e_wt in zip(e_ids, e_wts):
                    scores[e_id] = scores.get(e_id, 0.0) + t_wt * e_wt
            if scores:
                best_e_id, best_score = max(scores.items(), key=lambda kv: kv[1])
                if best_score > 1.0:
                    best_score = 1.0
                bench_max[t_idx] = best_score
                bench_best[t_idx] = best_e_id

    return max_cos_by_bench, best_idx_by_bench


# ---------------------------------------------------------------------------
# Optional Dense GPU / CPU Embedding Backend (`sentence_transformers` / `transformers`)
# ---------------------------------------------------------------------------


def _dense_backend_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _encode_dense_texts(
    texts: Sequence[str],
    model_name: str,
    batch_size: int = 64,
) -> Any:
    """Encode texts into L2-normalized dense embeddings (torch.Tensor or numpy.ndarray)."""
    cleaned = [t if isinstance(t, str) and t.strip() else " " for t in texts]
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(model_name)
        embs = model.encode(
            cleaned,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_tensor=True,
        )
        return embs
    except ImportError:
        pass

    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Dense embedding backend requires `sentence-transformers` or `transformers` + `torch`. "
            "Use `--backend tfidf` on CPU without external dependencies."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    use_cls = "bge" in model_name.lower()

    chunks = []
    with torch.no_grad():
        for i in range(0, len(cleaned), max(1, batch_size)):
            batch = cleaned[i : i + max(1, batch_size)]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            hidden = out.last_hidden_state
            if use_cls:
                pooled = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = F.normalize(pooled.float(), p=2, dim=-1)
            chunks.append(normed.cpu())

    return torch.cat(chunks, dim=0) if chunks else torch.empty((0, 1))


def compute_dense_max_cosines(
    train_texts: Sequence[str],
    eval_benchmarks: Sequence[Tuple[str, Sequence[str]]],
    *,
    embed_model: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 64,
) -> Tuple[Dict[str, List[float]], Dict[str, List[int]]]:
    """Compute exact dense cosine similarities via `sentence_transformers` or `transformers`."""
    import torch  # type: ignore

    n_train = len(train_texts)
    max_cos_by_bench: Dict[str, List[float]] = {}
    best_idx_by_bench: Dict[str, List[int]] = {}
    if n_train == 0:
        for bname, _ in eval_benchmarks:
            max_cos_by_bench[bname] = []
            best_idx_by_bench[bname] = []
        return max_cos_by_bench, best_idx_by_bench

    non_empty_train = [bool(t and t.strip()) for t in train_texts]
    train_embs = _encode_dense_texts(train_texts, embed_model, batch_size=batch_size)
    if not isinstance(train_embs, torch.Tensor):
        train_embs = torch.as_tensor(train_embs, dtype=torch.float32)
    else:
        train_embs = train_embs.detach().cpu().float()

    for bname, eval_texts in eval_benchmarks:
        if not eval_texts:
            max_cos_by_bench[bname] = [0.0] * n_train
            best_idx_by_bench[bname] = [-1] * n_train
            continue

        non_empty_eval = [bool(t and t.strip()) for t in eval_texts]
        eval_embs = _encode_dense_texts(eval_texts, embed_model, batch_size=batch_size)
        if not isinstance(eval_embs, torch.Tensor):
            eval_embs = torch.as_tensor(eval_embs, dtype=torch.float32)
        else:
            eval_embs = eval_embs.detach().cpu().float()

        # Zero out empty-text embeddings so empty prompts never produce false matches.
        for e_i, valid in enumerate(non_empty_eval):
            if not valid:
                eval_embs[e_i].zero_()

        bench_max = [0.0] * n_train
        bench_best = [-1] * n_train
        chunk_sz = 512
        eval_t = eval_embs.T
        for start in range(0, n_train, chunk_sz):
            end = min(n_train, start + chunk_sz)
            sims = torch.matmul(train_embs[start:end], eval_t)
            vals, idxs = torch.max(sims, dim=1)
            for offset, (v, idx) in enumerate(zip(vals.tolist(), idxs.tolist())):
                t_i = start + offset
                if non_empty_train[t_i] and non_empty_eval[idx]:
                    bench_max[t_i] = min(1.0, max(0.0, float(v)))
                    bench_best[t_i] = int(idx)
        max_cos_by_bench[bname] = bench_max
        best_idx_by_bench[bname] = bench_best

    return max_cos_by_bench, best_idx_by_bench


# ---------------------------------------------------------------------------
# Core Multi-Benchmark Decontamination Audit & Filtering Engine
# ---------------------------------------------------------------------------


def audit_and_filter_rows(
    train_rows: Sequence[Dict[str, Any]],
    eval_benchmarks: Dict[str, Sequence[Dict[str, Any]]],
    *,
    backend: str = "tfidf",
    embed_model: str = DEFAULT_EMBED_MODEL,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    batch_size: int = 64,
    eval_paths_meta: Optional[Dict[str, str]] = None,
    train_paths_meta: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run all 4 contamination filters across all eval benchmarks and return `(clean_rows, report)`."""
    resolved_backend = backend.strip().lower()
    if resolved_backend == "auto":
        resolved_backend = "dense" if _dense_backend_available() else "tfidf"
    if resolved_backend not in ("tfidf", "dense"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'tfidf', 'dense', or 'auto'.")

    n_train = len(train_rows)
    train_ids = [_row_id(r, "train", i) for i, r in enumerate(train_rows)]
    train_texts = [extract_prompt_text(r) for r in train_rows]
    train_norm_q = [normalize_text(t) for t in train_texts]
    train_q_hashes = [sha256_hex(q) if q else "" for q in train_norm_q]
    train_sqls = [extract_gold_sql(r) for r in train_rows]
    train_sql_hashes = [sha256_hex(normalize_sql(s)) if s else "" for s in train_sqls]
    train_ng8 = [word_ngrams(t, 8) for t in train_texts]
    train_ng13 = [word_ngrams(t, 13) for t in train_texts]

    bench_names = list(eval_benchmarks.keys())
    eval_texts_by_bench: List[Tuple[str, List[str]]] = []
    eval_ids_by_bench: Dict[str, List[str]] = {}
    eval_q_hash_map: Dict[str, Dict[str, str]] = {}
    eval_sql_hash_map: Dict[str, Dict[str, str]] = {}
    eval_ng8_map: Dict[str, Dict[Tuple[str, ...], str]] = {}
    eval_ng13_map: Dict[str, Dict[Tuple[str, ...], str]] = {}

    total_eval_count = 0
    for bname in bench_names:
        erows = eval_benchmarks[bname]
        total_eval_count += len(erows)
        e_ids: List[str] = []
        e_texts: List[str] = []
        qh_map: Dict[str, str] = {}
        sh_map: Dict[str, str] = {}
        ng8_map: Dict[Tuple[str, ...], str] = {}
        ng13_map: Dict[Tuple[str, ...], str] = {}

        for e_idx, erow in enumerate(erows):
            eid = _row_id(erow, bname, e_idx)
            e_ids.append(eid)
            etext = extract_prompt_text(erow)
            e_texts.append(etext)

            nq = normalize_text(etext)
            if nq:
                qh_map.setdefault(sha256_hex(nq), eid)

            esql = extract_gold_sql(erow)
            if esql:
                ns = normalize_sql(esql)
                if ns:
                    sh_map.setdefault(sha256_hex(ns), eid)

            for g8 in word_ngrams(etext, 8):
                ng8_map.setdefault(g8, eid)
            for g13 in word_ngrams(etext, 13):
                ng13_map.setdefault(g13, eid)

        eval_ids_by_bench[bname] = e_ids
        eval_texts_by_bench.append((bname, e_texts))
        eval_q_hash_map[bname] = qh_map
        eval_sql_hash_map[bname] = sh_map
        eval_ng8_map[bname] = ng8_map
        eval_ng13_map[bname] = ng13_map

    if resolved_backend == "dense":
        max_cos_by_bench, best_idx_by_bench = compute_dense_max_cosines(
            train_texts,
            eval_texts_by_bench,
            embed_model=embed_model,
            batch_size=batch_size,
        )
    else:
        max_cos_by_bench, best_idx_by_bench = compute_tfidf_max_cosines(
            train_texts,
            eval_texts_by_bench,
        )

    # Evaluate all 4 filters per (benchmark, train_row).
    global_dropped_mask = [False] * n_train
    global_exact_q_mask = [False] * n_train
    global_exact_sql_mask = [False] * n_train
    global_ng8_mask = [False] * n_train
    global_ng13_mask = [False] * n_train
    global_cos_mask = [False] * n_train

    per_bench_raw: Dict[str, Dict[str, Any]] = {}

    for bname in bench_names:
        qh_map = eval_q_hash_map[bname]
        sh_map = eval_sql_hash_map[bname]
        ng8_map = eval_ng8_map[bname]
        ng13_map = eval_ng13_map[bname]
        e_ids = eval_ids_by_bench[bname]
        cos_scores = max_cos_by_bench[bname]
        best_e_idxs = best_idx_by_bench[bname]

        exact_q_cnt = 0
        exact_sql_cnt = 0
        ng8_cnt = 0
        ng13_cnt = 0
        cos_cnt = 0
        bench_dropped_cnt = 0
        sample_flagged: List[Dict[str, Any]] = []

        for t_idx in range(n_train):
            reasons: List[str] = []
            matched_eval_id: Optional[str] = None

            qh = train_q_hashes[t_idx]
            if qh and qh in qh_map:
                exact_q_cnt += 1
                global_exact_q_mask[t_idx] = True
                reasons.append("exact_q")
                matched_eval_id = qh_map[qh]

            sh = train_sql_hashes[t_idx]
            if sh and sh in sh_map:
                exact_sql_cnt += 1
                global_exact_sql_mask[t_idx] = True
                reasons.append("exact_sql")
                if matched_eval_id is None:
                    matched_eval_id = sh_map[sh]

            ng8_hit_eid: Optional[str] = None
            for g8 in train_ng8[t_idx]:
                if g8 in ng8_map:
                    ng8_hit_eid = ng8_map[g8]
                    break
            if ng8_hit_eid is not None:
                ng8_cnt += 1
                global_ng8_mask[t_idx] = True
                reasons.append("ngram_8")
                if matched_eval_id is None:
                    matched_eval_id = ng8_hit_eid

            ng13_hit_eid: Optional[str] = None
            for g13 in train_ng13[t_idx]:
                if g13 in ng13_map:
                    ng13_hit_eid = ng13_map[g13]
                    break
            if ng13_hit_eid is not None:
                ng13_cnt += 1
                global_ng13_mask[t_idx] = True
                reasons.append("ngram_13")
                if matched_eval_id is None:
                    matched_eval_id = ng13_hit_eid

            cos_v = cos_scores[t_idx]
            if cos_v >= cosine_threshold:
                cos_cnt += 1
                global_cos_mask[t_idx] = True
                reasons.append("cosine")
                if matched_eval_id is None and 0 <= best_e_idxs[t_idx] < len(e_ids):
                    matched_eval_id = e_ids[best_e_idxs[t_idx]]

            if reasons:
                bench_dropped_cnt += 1
                global_dropped_mask[t_idx] = True
                if len(sample_flagged) < 10:
                    sample_flagged.append(
                        {
                            "train_id": train_ids[t_idx],
                            "eval_id": matched_eval_id,
                            "reasons": reasons,
                            "cosine": round(cos_v, 6),
                        }
                    )

        per_bench_raw[bname] = {
            "eval_path": (eval_paths_meta or {}).get(bname, bname),
            "eval_count": len(eval_benchmarks[bname]),
            "exact_q": exact_q_cnt,
            "exact_sql": exact_sql_cnt,
            "ngram_8_hits": ng8_cnt,
            "ngram_13_hits": ng13_cnt,
            "cosine_hits": cos_cnt,
            "total_dropped": bench_dropped_cnt,
            "total_kept": n_train - bench_dropped_cnt,
            "sample_flagged": sample_flagged,
        }

    # Compute max_cosine_before and max_cosine_after (over globally kept rows).
    clean_rows = [row for row, dropped in zip(train_rows, global_dropped_mask) if not dropped]
    global_max_before = 0.0
    global_max_after = 0.0

    per_benchmark_report: Dict[str, Dict[str, Any]] = {}
    for bname in bench_names:
        cos_scores = max_cos_by_bench[bname]
        before_val = max(cos_scores) if cos_scores else 0.0
        kept_scores = [c for c, dropped in zip(cos_scores, global_dropped_mask) if not dropped]
        after_val = max(kept_scores) if kept_scores else 0.0
        if before_val > global_max_before:
            global_max_before = before_val
        if after_val > global_max_after:
            global_max_after = after_val

        entry = dict(per_bench_raw[bname])
        entry["max_cosine_before"] = round(before_val, 6)
        entry["max_cosine_after"] = round(after_val, 6)
        per_benchmark_report[bname] = entry

    total_dropped = sum(1 for d in global_dropped_mask if d)
    total_kept = n_train - total_dropped

    summary = {
        "exact_q": sum(1 for x in global_exact_q_mask if x),
        "exact_sql": sum(1 for x in global_exact_sql_mask if x),
        "ngram_8_hits": sum(1 for x in global_ng8_mask if x),
        "ngram_13_hits": sum(1 for x in global_ng13_mask if x),
        "cosine_hits": sum(1 for x in global_cos_mask if x),
        "max_cosine_before": round(global_max_before, 6),
        "max_cosine_after": round(global_max_after, 6),
        "total_dropped": total_dropped,
        "total_kept": total_kept,
    }

    report: Dict[str, Any] = {
        "train_paths": list(train_paths_meta or []),
        "eval_paths": dict(eval_paths_meta or {}),
        "backend": resolved_backend,
        "embed_model": embed_model if resolved_backend == "dense" else None,
        "cosine_threshold": cosine_threshold,
        "train_count": n_train,
        "total_eval_count": total_eval_count,
        "passed": total_dropped == 0,
        "summary": summary,
        "per_benchmark": per_benchmark_report,
    }
    return clean_rows, report


# ---------------------------------------------------------------------------
# File Loading, Report Rendering, and CLI
# ---------------------------------------------------------------------------


def _resolve_eval_specs(specs: Sequence[str]) -> List[Tuple[str, Path]]:
    """Parse `--eval` specs (files, directories, or `name=path` pairs) into `(label, Path)`."""
    resolved: List[Tuple[str, Path]] = []
    seen_labels: Set[str] = set()

    def _unique_label(base: str) -> str:
        lbl = base
        suffix = 2
        while lbl in seen_labels:
            lbl = f"{base}_{suffix}"
            suffix += 1
        seen_labels.add(lbl)
        return lbl

    for spec in specs:
        if "=" in spec and not Path(spec).exists():
            label, raw_path = spec.split("=", 1)
            path = Path(raw_path.strip())
            if path.is_dir():
                for child in sorted(path.iterdir()):
                    if (
                        child.is_file()
                        and child.suffix.lower() in (".jsonl", ".json")
                        and child.name != "manifest.json"
                        and not child.name.endswith(".summary.json")
                    ):
                        resolved.append((_unique_label(f"{label.strip()}_{child.stem}"), child))
            else:
                resolved.append((_unique_label(label.strip() or path.stem), path))
        else:
            path = Path(spec)
            if path.is_dir():
                for child in sorted(path.iterdir()):
                    if (
                        child.is_file()
                        and child.suffix.lower() in (".jsonl", ".json")
                        and child.name != "manifest.json"
                        and not child.name.endswith(".summary.json")
                    ):
                        resolved.append((_unique_label(child.stem), child))
            else:
                resolved.append((_unique_label(path.stem), path))
    return resolved


def audit_and_filter_files(
    train_paths: Sequence[Path],
    eval_specs: Sequence[str],
    *,
    backend: str = "tfidf",
    embed_model: str = DEFAULT_EMBED_MODEL,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    batch_size: int = 64,
    out_clean: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load training and eval/blocklist files, run decontamination, and optionally write clean JSONL."""
    train_rows: List[Dict[str, Any]] = []
    for p in train_paths:
        train_rows.extend(load_records(p))

    resolved_evals = _resolve_eval_specs(eval_specs)
    eval_benchmarks: Dict[str, List[Dict[str, Any]]] = {}
    eval_paths_meta: Dict[str, str] = {}
    for label, path in resolved_evals:
        eval_benchmarks[label] = load_records(path)
        eval_paths_meta[label] = str(path)

    clean_rows, report = audit_and_filter_rows(
        train_rows,
        eval_benchmarks,
        backend=backend,
        embed_model=embed_model,
        cosine_threshold=cosine_threshold,
        batch_size=batch_size,
        eval_paths_meta=eval_paths_meta,
        train_paths_meta=[str(p) for p in train_paths],
    )

    if out_clean is not None:
        out_clean.parent.mkdir(parents=True, exist_ok=True)
        with out_clean.open("w", encoding="utf-8") as fh:
            for row in clean_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        report["out_clean"] = str(out_clean)
    else:
        report["out_clean"] = None

    return clean_rows, report


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render a concise Markdown decontamination audit summary."""
    summ = report["summary"]
    status = "PASS (0 leaks)" if report["passed"] else f"FILTERED ({summ['total_dropped']} dropped)"
    backend_desc = (
        f"dense (`{report['embed_model']}`)"
        if report["backend"] == "dense"
        else "tfidf (word 1-2gram + char 3-5gram)"
    )
    lines = [
        f"# Embedding & N-Gram Decontamination Audit ({status})",
        "",
        f"- **Backend:** {backend_desc}",
        f"- **Cosine threshold:** `{report['cosine_threshold']}`",
        f"- **Train inputs ({report['train_count']} rows):** {', '.join(f'`{p}`' for p in report['train_paths']) or 'in-memory'}",
        f"- **Eval/blocklist total:** {report['total_eval_count']} items across {len(report['per_benchmark'])} benchmarks",
        f"- **Global kept / dropped:** `{summ['total_kept']}` kept / `{summ['total_dropped']}` dropped",
        f"- **Global max cosine (before -> after):** `{summ['max_cosine_before']:.4f}` -> `{summ['max_cosine_after']:.4f}`",
    ]
    if report.get("out_clean"):
        lines.append(f"- **Clean output:** `{report['out_clean']}`")

    lines.extend(
        [
            "",
            "## Per-Benchmark Breakdown",
            "",
            "| Benchmark | Eval Items | exact_q | exact_sql | ngram_8 | ngram_13 | cosine_hits | max_cos_before | max_cos_after | dropped | kept |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, stats in report["per_benchmark"].items():
        lines.append(
            f"| `{bname}` | {stats['eval_count']} | {stats['exact_q']} | {stats['exact_sql']} | "
            f"{stats['ngram_8_hits']} | {stats['ngram_13_hits']} | {stats['cosine_hits']} | "
            f"{stats['max_cosine_before']:.4f} | {stats['max_cosine_after']:.4f} | "
            f"{stats['total_dropped']} | {stats['total_kept']} |"
        )
    lines.append(
        f"| **TOTAL (union)** | {report['total_eval_count']} | {summ['exact_q']} | {summ['exact_sql']} | "
        f"{summ['ngram_8_hits']} | {summ['ngram_13_hits']} | {summ['cosine_hits']} | "
        f"{summ['max_cosine_before']:.4f} | {summ['max_cosine_after']:.4f} | "
        f"{summ['total_dropped']} | {summ['total_kept']} |"
    )

    flagged_lines: List[str] = []
    for bname, stats in report["per_benchmark"].items():
        for ex in stats.get("sample_flagged", [])[:3]:
            flagged_lines.append(
                f"- `{bname}`: train `{ex['train_id']}` vs eval `{ex['eval_id']}` "
                f"(reasons={','.join(ex['reasons'])}, cos={ex['cosine']:.4f})"
            )
    if flagged_lines:
        lines.extend(["", "## Sample Flagged Rows", ""] + flagged_lines)

    return "\n".join(lines) + "\n"


def write_reports(
    report: Dict[str, Any],
    *,
    json_out: Optional[Path] = None,
    md_out: Optional[Path] = None,
) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_markdown_report(report), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and filter training JSONL files against evaluation/blocklist files "
            "using exact hash, word 8/13-gram, and TF-IDF or dense embedding cosine similarity."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        nargs="+",
        required=True,
        help="One or more training JSONL/JSON files to audit/filter.",
    )
    parser.add_argument(
        "--eval",
        "--evals",
        "--blocklist",
        dest="evals",
        type=str,
        nargs="+",
        required=True,
        help="One or more eval/blocklist JSONL/JSON files, directories, or `name=path` pairs.",
    )
    parser.add_argument(
        "--backend",
        choices=("tfidf", "dense", "auto"),
        default="tfidf",
        help="Cosine similarity backend (default: tfidf, zero external deps).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"Dense embedding model when --backend dense (default: {DEFAULT_EMBED_MODEL}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Encoding batch size for dense backend (default: 64).",
    )
    parser.add_argument(
        "--cosine-threshold",
        type=float,
        default=DEFAULT_COSINE_THRESHOLD,
        help=f"Cosine similarity leak threshold (default: {DEFAULT_COSINE_THRESHOLD}).",
    )
    parser.add_argument(
        "--out-clean",
        type=Path,
        default=None,
        help="Write non-flagged clean training rows to this JSONL path.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON report output path.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional Markdown report output path.",
    )
    parser.add_argument(
        "--fail-on-leak",
        action="store_true",
        help="Exit non-zero if any leaks are found when not filtering (--out-clean omitted).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _, report = audit_and_filter_files(
        args.train,
        args.evals,
        backend=args.backend,
        embed_model=args.embed_model,
        cosine_threshold=args.cosine_threshold,
        batch_size=args.batch_size,
        out_clean=args.out_clean,
    )
    write_reports(report, json_out=args.json_out, md_out=args.md_out)

    summ = report["summary"]
    print(
        f"Decontam ({report['backend']}, cos>={report['cosine_threshold']}) | "
        f"train={report['train_count']} kept={summ['total_kept']} dropped={summ['total_dropped']} | "
        f"exact_q={summ['exact_q']} exact_sql={summ['exact_sql']} "
        f"ng8={summ['ngram_8_hits']} ng13={summ['ngram_13_hits']} cos_hits={summ['cosine_hits']} | "
        f"max_cos={summ['max_cosine_before']:.4f}->{summ['max_cosine_after']:.4f}"
    )

    if args.fail_on_leak and args.out_clean is None and summ["total_dropped"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
