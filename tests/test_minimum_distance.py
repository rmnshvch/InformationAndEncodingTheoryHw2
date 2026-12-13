"""
Unit tests for compute_minimum_distance(H) — the standalone BFS over H.
Assumes the function was added to code/functions.py per the refactor.
"""
import pytest
from source.functions import compute_minimum_distance


class TestMinimumDistance:

    def test_even_weight_4_3(self):
        """H = [1,1,1,1]: any pair of columns sums to 0 ⇒ d = 2."""
        H = [[1, 1, 1, 1]]
        assert compute_minimum_distance(H) == 2

    def test_repetition_5_1(self):
        """Systematic H for the (5,1) repetition code ⇒ d = 5."""
        H = [[1, 1, 0, 0, 0],
             [1, 0, 1, 0, 0],
             [1, 0, 0, 1, 0],
             [1, 0, 0, 0, 1]]
        assert compute_minimum_distance(H) == 5

    def test_hamming_7_4(self):
        """H with all 7 nonzero 3-bit columns ⇒ d = 3."""
        H = [[1, 0, 1, 1, 1, 0, 0],
             [1, 1, 0, 1, 0, 1, 0],
             [0, 1, 1, 1, 0, 0, 1]]
        assert compute_minimum_distance(H) == 3

    def test_naive_bfs_trap(self):
        """Columns: 100, 010, 001, 110, 101, 011.
        No two equal; a weight-3 codeword {c0,c1,c3} exists ⇒ d = 3.
        A syndrome-only BFS (no max_idx) would find c0 ⊕ c0 = 0 at depth 2
        and incorrectly report d = 2.  The max_idx-guarded BFS must give 3."""
        H = [[1, 0, 0, 1, 1, 0],
             [0, 1, 0, 1, 0, 1],
             [0, 0, 1, 0, 1, 1]]
        assert compute_minimum_distance(H) == 3

    def test_zero_column_gives_d1(self):
        """A zero column in H ⇒ e_j is a weight-1 codeword ⇒ d = 1."""
        H = [[1, 1, 1, 0],
             [0, 1, 1, 0]]
        assert compute_minimum_distance(H) == 1

    def test_single_check_parity3(self):
        """H = [1,1,1] (parity check of the (3,2) even-weight code) ⇒ d = 2."""
        H = [[1, 1, 1]]
        assert compute_minimum_distance(H) == 2

    def test_larger_code_distinguishes_max_idx_bug(self):
        """Columns: 1000,0100,0010,0001,1001,0110,1111 (r=4,n=7).
        Col 0 + col 1 + col 5 = 1000^0100^0110 = 0000 ⇒ d ≤ 3.
        No weight-2 codeword (all columns distinct); no weight-1 (no zero
        columns). ⇒ d = 3.  Naive BFS would say 2."""
        H = [[1, 0, 0, 0, 1, 0, 1],
             [0, 1, 0, 0, 0, 1, 1],
             [0, 0, 1, 0, 0, 1, 1],
             [0, 0, 0, 1, 1, 0, 1]]
        assert compute_minimum_distance(H) == 3

    def test_rejects_empty_H(self):
        with pytest.raises((ValueError, IndexError, AssertionError)):
            compute_minimum_distance([])

    def test_rejects_empty_row(self):
        with pytest.raises((ValueError, IndexError, AssertionError)):
            compute_minimum_distance([[]])