"""Mode 3: syndrome decoding."""
import re
import pytest
from conftest import (
    run_mode, RE_SYND, RE_LEADER, RE_DECODED, hamming_7_4_gmat_path,
)


class TestMode3:

    def test_zero_received(self, hamming_7_4_gmat_path):
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=0000000")
        assert r.returncode == 0, r.stderr
        assert RE_SYND.search(r.stdout).group(1) == "000"
        assert RE_LEADER.search(r.stdout).group(1) == "0000000"
        assert RE_DECODED.search(r.stdout).group(1) == "0000000"

    def test_single_error_corrected(self, hamming_7_4_gmat_path):
        # y = 1000000 ⇒ syndrome = H·e_0 = col 0 of H = (1,1,0)
        #         leader = e_0 = 1000000, decoded = 0000000
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=1000000")
        assert r.returncode == 0, r.stderr
        assert RE_LEADER.search(r.stdout).group(1) == "1000000"
        assert RE_DECODED.search(r.stdout).group(1) == "0000000"

    def test_weight2_error_picks_leader_not_actual(self, hamming_7_4_gmat_path):
        # y = 1100000 (weight 2 > t=1) ⇒ syndrome = col0 ⊕ col1
        #   col0 = (1,1,0), col1 = (1,0,1) ⇒ syndrome = (0,1,1) = col2
        #   leader = 0010000 (weight 1), decoded = 1110000
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=1100000")
        assert r.returncode == 0, r.stderr
        assert RE_LEADER.search(r.stdout).group(1) == "0010000"
        assert RE_DECODED.search(r.stdout).group(1) == "1110000"

    def test_syndrome_computed_correctly(self, hamming_7_4_gmat_path):
        # y = 0100000 ⇒ syndrome = col 1 = (1,0,1)
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=0100000")
        syn = RE_SYND.search(r.stdout).group(1)
        # Syndrome is printed LSB-first (bit 0 = H[0]·y)
        assert syn == "101", f"expected syndrome 101, got {syn}"

    def test_codeword_yields_zero_syndrome(self, hamming_7_4_gmat_path):
        # y = 1000110 is a codeword
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=1000110")
        assert r.returncode == 0, r.stderr
        assert RE_SYND.search(r.stdout).group(1) == "000"
        assert RE_DECODED.search(r.stdout).group(1) == "1000110"

    def test_y_length_required(self, hamming_7_4_gmat_path):
        r = run_mode(3, f"G={hamming_7_4_gmat_path}", "y=10")
        # depending on your implementation this may either crash or
        # throw; both are OK
        assert r.returncode != 0 or "Traceback" in r.stderr