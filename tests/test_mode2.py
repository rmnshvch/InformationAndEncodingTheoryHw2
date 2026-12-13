"""Mode 2: encode u, apply error channel, print (c, e, y)."""
import re
import pytest
from conftest import (
    run_mode, RE_CT, RE_ERR, RE_RECV, hamming_7_4_gmat_path,
)


class TestMode2:

    def test_no_error(self, hamming_7_4_gmat_path):
        r = run_mode(2, f"G={hamming_7_4_gmat_path}", "u=1000")
        assert r.returncode == 0, r.stderr
        # c = 1000·G = 1000 || 110 = 1000110
        ct = RE_CT.search(r.stdout).group(1)
        err = RE_ERR.search(r.stdout).group(1)
        recv = RE_RECV.search(r.stdout).group(1)
        assert ct == "1000110"
        assert err == "0000000"
        assert recv == ct

    def test_explicit_error_vector(self, hamming_7_4_gmat_path):
        # c = 1000·G = 1000110; e = 1000000 ⇒ y = 0000110
        r = run_mode(2, f"G={hamming_7_4_gmat_path}",
                     "u=1000", "e=1000000")
        assert r.returncode == 0, r.stderr
        assert RE_CT.search(r.stdout).group(1) == "1000110"
        assert RE_ERR.search(r.stdout).group(1) == "1000000"
        assert RE_RECV.search(r.stdout).group(1) == "0000110"

    def test_bsc_seed_reproducible(self, hamming_7_4_gmat_path):
        args = [f"G={hamming_7_4_gmat_path}", "u=1010",
                "p=1/10", "seed=7"]
        r1 = run_mode(2, *args)
        r2 = run_mode(2, *args)
        assert r1.returncode == 0 and r2.returncode == 0
        assert r1.stdout == r2.stdout, "same seed must yield same e"

    def test_message_length_check(self, hamming_7_4_gmat_path):
        """For a systematic code, first k bits of ciphertext equal u."""
        for u in ["0000", "1111", "1010", "0101", "1100"]:
            r = run_mode(2, f"G={hamming_7_4_gmat_path}", f"u={u}")
            assert r.returncode == 0, r.stderr
            ct = RE_CT.search(r.stdout).group(1)
            assert ct[:4] == u, f"ciphertext for u={u} = {ct}"

    def test_requires_seed_with_p(self, hamming_7_4_gmat_path):
        r = run_mode(2, f"G={hamming_7_4_gmat_path}", "u=0000", "p=1/10")
        assert r.returncode != 0, "p without seed must be rejected"

    def test_requires_p_with_seed(self, hamming_7_4_gmat_path):
        r = run_mode(2, f"G={hamming_7_4_gmat_path}", "u=0000", "seed=1")
        assert r.returncode != 0, "seed without p must be rejected"

    def test_e_dimension_mismatch(self, hamming_7_4_gmat_path):
        r = run_mode(2, f"G={hamming_7_4_gmat_path}", "u=0000", "e=10")
        assert r.returncode != 0, "wrong-length e must be rejected"