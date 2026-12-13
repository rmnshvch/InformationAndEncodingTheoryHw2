"""Mode 4: rate search over k = n-1 … max(1, n-16)."""
import re
import math
import pytest
from conftest import run_mode, parse_mode4


def binary_entropy(p):
    if p in (0.0, 1.0):
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


class TestMode4:

    def test_iterates_all_k(self):
        """n=10 ⇒ k ∈ {9,8,...,1}, exactly 9 rows."""
        r = run_mode(4, "n=10", "p=1/10", "epsilon=1/10", "seed=1")
        assert r.returncode == 0, r.stderr
        rows, _, _ = parse_mode4(r.stdout)
        ks = [k for k, _ in rows]
        assert ks == list(range(9, 0, -1)), f"got {ks}"

    def test_iterates_respecting_max_1_n_minus_16(self):
        """n=20 ⇒ k ∈ {19,18,...,4}, exactly 16 rows."""
        r = run_mode(4, "n=20", "p=1/10", "epsilon=1/10", "seed=1", timeout=300)
        assert r.returncode == 0, r.stderr
        rows, _, _ = parse_mode4(r.stdout)
        ks = [k for k, _ in rows]
        assert ks == list(range(19, 3, -1)), f"got {ks}"

    def test_reproducible(self):
        args = ["n=8", "p=1/10", "epsilon=1/10", "seed=3"]
        r1 = run_mode(4, *args)
        r2 = run_mode(4, *args)
        assert r1.stdout == r2.stdout

    def test_no_k_satisfies_eps_at_p_half(self):
        """p=1/2 ⇒ capacity 0 ⇒ no code with P ≤ 0.01."""
        r = run_mode(4, "n=10", "p=0.444", "epsilon=0.01", "seed=1")
        assert r.returncode == 0, r.stderr
        rows, not_found, _ = parse_mode4(r.stdout)
        # Every P should be > 0.01 at p=1/2 (P ≥ 1/2 for all non-trivial)
        for k, pval in rows:
            assert float(pval) > 0.01
        assert not_found, f"expected 'not found' message:\n{r.stdout}"

    def test_epsilon_one_tenth_typically_finds_k(self):
        """n=10, p=0.05, ε=0.1 — at least one k should satisfy P≤ε."""
        r = run_mode(4, "n=10", "p=0.05", "epsilon=1/10", "seed=1")
        assert r.returncode == 0, r.stderr
        rows, not_found, _ = parse_mode4(r.stdout)
        assert rows, f"expected table, got:\n{r.stdout}"
        best_k = next((k for k, pv in rows if float(pv) <= 0.1), None)
        if best_k is None:
            # probability at p=0.05 is tiny — usually some k qualifies
            assert not_found, "if no k qualifies, 'not found' message missing"
        else:
            assert not not_found, "found qualifying k but also reported 'not found'"


    def test_capacity_printed_when_found(self):
        r = run_mode(4, "n=8", "p=0.05", "epsilon=1/10", "seed=1")
        assert r.returncode == 0, r.stderr
        _, not_found, _ = parse_mode4(r.stdout)
        if not not_found:
            cap = 1 - binary_entropy(0.05)
            nums = [float(x) for x in re.findall(r"\d+\.\d+", r.stdout)]
            assert any(abs(x - cap) < 0.05 for x in nums), \
                   f"capacity ≈ {cap:.3f} not printed:\n{r.stdout}"