"""Testes das ferramentas estatísticas e do juiz (EM/F1, kappa)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memo_exp.analysis import benjamini_hochberg, mcnemar_exact, paired_bootstrap_ci, tost_paired  # noqa: E402
from memo_exp.data import stratified_sample  # noqa: E402
from memo_exp.judge import cohen_kappa, exact_match, f1  # noqa: E402


def test_mcnemar_exact_matches_binomial():
    a = np.array([1] * 10 + [0] * 2 + [1] * 50 + [0] * 38)
    b = np.array([0] * 10 + [1] * 2 + [1] * 50 + [0] * 38)
    m = mcnemar_exact(a, b)
    assert (m["n10"], m["n01"]) == (10, 2)
    assert abs(m["p"] - 0.0386) < 1e-3  # binomial bicaudal 10 de 12


def test_bh_monotone_and_bounded():
    adj = benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    assert all(0 <= x <= 1 for x in adj)
    assert adj[0] <= adj[2] <= adj[1] <= adj[3]
    assert abs(adj[0] - 0.04) < 1e-12


def test_tost_equivalence_and_not():
    rng = np.random.default_rng(0)
    # diferenças pareadas em pontos percentuais: 0 na maioria, ±100 nas discordâncias (10%)
    d = rng.choice([0.0, 100.0, -100.0], size=900, p=[0.9, 0.05, 0.05])
    t = tost_paired(d, 3.0)
    assert t["ci90_hi"] - t["ci90_lo"] < 6
    assert t["equivalent"] == (t["ci90_lo"] > -3 and t["ci90_hi"] < 3)
    big = rng.choice([0.0, 100.0], size=900, p=[0.9, 0.1])  # P4 10 pontos melhor
    assert tost_paired(big, 3.0)["equivalent"] is False


def test_bootstrap_ci_contains_mean():
    d = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1], dtype=float)
    lo, hi = paired_bootstrap_ci(d, 0.95, 2000, 1)
    assert lo <= d.mean() <= hi


def test_stratified_sample_is_proportional_and_deterministic():
    rows = [{"question_no": f"2hop_{i}", "hop": "2hop"} for i in range(600)] + \
           [{"question_no": f"3hop_{i}", "hop": "3hop"} for i in range(300)] + \
           [{"question_no": f"4hop_{i}", "hop": "4hop"} for i in range(100)]
    s1 = stratified_sample(rows, 300, "hop", 42)
    s2 = stratified_sample(rows, 300, "hop", 42)
    assert s1 == s2 and len(s1) == 300
    counts = {h: sum(r["hop"] == h for r in s1) for h in ("2hop", "3hop", "4hop")}
    assert counts == {"2hop": 180, "3hop": 90, "4hop": 30}


def test_em_f1_kappa():
    assert exact_match("The June 1982", ["June 1982"]) == 1
    assert abs(f1("signed in June 1982", ["June 1982"]) - 2 / 3) < 1e-9
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12
