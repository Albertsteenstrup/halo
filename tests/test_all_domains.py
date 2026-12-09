"""Tests for the SQL + math + Python training file of experiment 045 (competition_ft/data_gen/build_all_domains.py)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT.parent / "data_v1"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from competition_ft.data_gen import build_all_domains as m  # noqa: E402

INPUTS = {
    "sql": DATA / "diag_opsd_12dom_rehearse.jsonl",
    "math": DATA / "generality" / "math" / "diag_math_rehearse.jsonl",
    "python": DATA / "generality" / "python" / "diag_python_rehearse.jsonl",
}


@unittest.skipUnless(all(p.is_file() for p in INPUTS.values()), "data_v1 files not present")
class AllDomainsTest(unittest.TestCase):
    def test_rebuilds_the_trained_file(self) -> None:
        data = m.build_all(INPUTS)
        self.assertEqual(m.sha256_hex(data), m.OUTPUT_SHA256)
        self.assertEqual(data.count(b"\n"), 1567 + 562 + 581)

    def test_refuses_a_changed_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "math.jsonl"
            changed.write_bytes(INPUTS["math"].read_bytes()[:-1] + b" \n")
            with self.assertRaises(SystemExit):
                m.build_all({**INPUTS, "math": changed})


if __name__ == "__main__":
    unittest.main()
