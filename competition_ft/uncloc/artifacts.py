"""Where a step finds its data and how it leaves its results: one file per question, each written whole or not at
all, and a progress line at most once a minute. Standard library only, so the sampling step runs beside any server."""

import json
import logging
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

logger = logging.getLogger(__name__)

# The public dataset that holds the files a `--data-dir` would hold, under the same names.
HF_DATASET = "AlbertSteenstrup/dualdb-sql-diag-opsd"
LOG_FORMAT = "%(asctime)s %(message)s"
# A row file (the rows.npz of localize.py, or the output of answer_uncertainty.py in row mode) holds the mean squared
# gradient on each output row of a matrix under the key `<matrix>/<ROW_SCORE>`.
ROW_SCORE = "wrong_branch_squared_gradient"


def data_file(name: str, data_dir: Path | None) -> Path:
    """`name` inside `data_dir`, or, with no `data_dir`, its copy downloaded from `HF_DATASET`."""
    if data_dir is not None:
        return data_dir / name
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  # not needed with --data-dir

    return Path(hf_hub_download(repo_id=HF_DATASET, filename=name, repo_type="dataset"))


def write_atomic(path: Path, write: Callable[[IO[bytes]], Any]) -> None:
    """Let `write` fill a temporary file beside `path`, then rename it, so `path` is never seen half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with partial.open("wb") as handle:
        write(handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def write_json(path: Path, value: Any) -> None:
    write_atomic(path, lambda handle: handle.write(json.dumps(value, ensure_ascii=False).encode("utf-8")))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    write_atomic(path, lambda handle: handle.write(lines.encode("utf-8")))


def question_path(folder: Path, question_id: str, suffix: str) -> Path:
    """The file of one question in `folder`; raises for an id that is not a plain file name."""
    if not re.fullmatch(r"[\w.-]+", question_id):
        raise ValueError(
            f"question id {question_id!r} is used as a file name, so it may hold only letters, digits, '_', '.' "
            f"and '-'. Rename the row's id."
        )
    return folder / f"{question_id}{suffix}"


class Progress:
    """Logs how many of `total` items are done, the rate of this run and the time left, at most once per `every`
    seconds; `done` counts the items a resumed run found finished."""

    def __init__(self, label: str, total: int, done: int = 0, every: float = 60.0) -> None:
        self.label = label
        self.total = total
        self.done = done
        self.every = every
        self._resumed = done
        self._start = self._last = time.monotonic()

    def step(self, count: int = 1) -> None:
        self.done += count
        now = time.monotonic()
        if now - self._last < self.every and self.done < self.total:
            return
        self._last = now
        rate = (self.done - self._resumed) / max(now - self._start, 1e-9)
        left = (self.total - self.done) / rate / 60 if rate > 0 else float("inf")
        logger.info(
            "%s: %d of %d done, %.2f per second, about %.0f minutes left",
            self.label,
            self.done,
            self.total,
            rate,
            left,
        )
