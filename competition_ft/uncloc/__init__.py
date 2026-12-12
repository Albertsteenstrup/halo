"""Experiment 051: find the weight matrices that carry the uncertainty behind wrong answers.

Run in order from the repo root, each as `python -m competition_ft.uncloc.<step> --out <folder>`:
traces (server samples), token_stats (per-token uncertainty), forks (wrong-branch tokens),
localize (gradients per matrix, and the row file that train_routed.py reads as ROWS_NPZ).
"""
