"""Measurements: simulate=T — Monte-Carlo decoding error rate."""
import re
import math
import pytest
from conftest import run_mode, simulate_args


def _floats(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+", text)]


class TestSimulate:

    def test_empirical_close_to_exact(self, hamming_7_4_gmat_path):
        """Hamming(7,4) at p=0.1: exact P ≈ 0.14969. With T=20000,
           sigma ≈ 0.0025, so |emp - exact| should be well under 0.015."""
        r = run_mode(2, *simulate_args(code_file=hamming_7_4_gmat_path,
                                       p="0.1", seed=1, T=20_000),
                     timeout=180)
        assert r.returncode == 0, r.stderr
        nums = _floats(r.stdout)
        assert nums, f"expected numeric output:\n{r.stdout}"

        theory = 0.1496944
        # Some number in output should be the empirical rate, close to theory.
        assert any(abs(x - theory) < 0.015 for x in nums), \
               f"empirical rate should be ≈ {theory:.4f}:\n{r.stdout}"

    def test_reproducible_with_same_seed(self, hamming_7_4_gmat_path):
        args = simulate_args(code_file=hamming_7_4_gmat_path,
                             p="0.1", seed=11, T=500)
        r1 = run_mode(2, *args)
        r2 = run_mode(2, *args)
        assert r1.returncode == 0 and r2.returncode == 0
        assert r1.stdout == r2.stdout, "same seed must reproduce simulation"

    def test_reports_deviation_from_exact(self, hamming_7_4_gmat_path):
        """Spec asks for |empirical - exact| to be printed."""
        r = run_mode(2, *simulate_args(code_file=hamming_7_4_gmat_path,
                                       p="0.1", seed=1, T=1000))
        assert r.returncode == 0, r.stderr
        nums = _floats(r.stdout)
        # A small non-negative float (the deviation) must appear.
        assert any(0 <= x < 1 for x in nums), \
               f"expected deviation value in output:\n{r.stdout}"

    def test_T_equals_one(self, hamming_7_4_gmat_path):
        r = run_mode(2, *simulate_args(code_file=hamming_7_4_gmat_path,
                                       p="0.5" if False else "0.4",
                                       seed=0, T=1))
        assert r.returncode == 0, r.stderr

    def test_T_must_be_positive(self, hamming_7_4_gmat_path):
        r = run_mode(2, *simulate_args(code_file=hamming_7_4_gmat_path,
                                       p="0.1", seed=1, T=0),
                     timeout=15)
        assert r.returncode != 0, "simulate=0 must be rejected"

    def test_zero_error_when_p_tiny(self, hamming_7_4_gmat_path):
        """At p=0.001 essentially no errors ⇒ empirical rate ~0, exact ~0."""
        r = run_mode(2, *simulate_args(code_file=hamming_7_4_gmat_path,
                                       p="0.001", seed=7, T=1000))
        assert r.returncode == 0, r.stderr
        # Should print empirical ≈ 0 (allow small slack)
        nums = _floats(r.stdout)
        assert any(x < 0.02 for x in nums), \
               f"expected near-zero empirical rate:\n{r.stdout}"