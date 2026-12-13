"""Mode 1: build code, verify d / spectrum / P / bounds. All hard assertions."""
import re
import pytest
from conftest import run_mode, parse_mode1, write_systematic_gmat


# ────────────────────── (7,4) Hamming ──────────────────────
class TestHamming74:
    """d=3, t=1, spectrum=(1,7,0,...), Σα=8.
       P(1/4)=4547/8192, P(1/3)=179/243.
       Hamming bound=4, Singleton: 3<4 True, GV=3."""

    @pytest.fixture(scope="class")
    @classmethod
    def out(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("ham")
        G0 = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
        G = [[1 if i == j else 0 for j in range(4)] + G0[i] for i in range(4)]
        gmat = write_systematic_gmat(tmp / "hamming_7_4.gmat", G)
        r = run_mode(1, f"G={gmat}", "p=1/4", cwd=tmp)
        assert r.returncode == 0, r.stderr
        return parse_mode1(r.stdout), r.stdout

    def test_distance_and_t(self, out):
        data, _ = out
        assert data["d"] == 3
        assert data["t"] == 1

    def test_spectrum(self, out):
        data, _ = out
        assert data["spectrum"][0] == 1
        assert data["spectrum"][1] == 7
        assert all(v == 0 for v in data["spectrum"][2:])
        assert data["spec_sum"] == 8
        assert data["spec_ok"] is True

    def test_p_one_quarter(self, out):
        _, stdout = out
        assert re.search(r"=\s*4547/8192\s*$", stdout, re.MULTILINE), stdout

    def test_p_one_third(self, tmp_path, hamming_7_4_gmat):
        r = run_mode(1, f"G={hamming_7_4_gmat}", "p=1/3", cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        assert re.search(r"=\s*179/243\s*$", r.stdout, re.MULTILINE), r.stdout

    def test_hamming_bound(self, out):
        data, _ = out
        assert data["hamming"] == 4

    def test_singleton(self, out):
        data, _ = out
        assert data["singleton_l"] == 3
        assert data["singleton_r"] == 4
        assert data["singleton_ok"] is True

    def test_gv_bound(self, out):
        data, _ = out
        assert data["gv"] == 3

    def test_syndrome_table_written(self, tmp_path, hamming_7_4_gmat):
        r = run_mode(1, f"G={hamming_7_4_gmat}", "p=1/4", cwd=tmp_path)
        assert r.returncode == 0, r.stderr
        tbl = tmp_path / "syndrome_table.txt"
        assert tbl.exists()
        lines = [l for l in tbl.read_text().splitlines() if l.strip()]
        assert len(lines) == 8


# ────────────────────── (5,1) repetition ──────────────────────
class TestRepetition51:
    """d=5, t=2, spectrum=(1,5,10,0,0), Σα=16.
       P(1/4)=53/512. Hamming bound=6, GV=5."""

    @pytest.fixture(scope="class")
    @classmethod
    def out(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("rep")
        gmat = write_systematic_gmat(tmp / "rep.gmat", [[1] * 5])
        r = run_mode(1, f"G={gmat}", "p=1/4", cwd=tmp)
        assert r.returncode == 0, r.stderr
        return parse_mode1(r.stdout), r.stdout

    def test_distance_and_t(self, out):
        data, _ = out
        assert data["d"] == 5
        assert data["t"] == 2

    def test_spectrum(self, out):
        data, _ = out
        assert data["spectrum"][:3] == [1, 5, 10]
        assert all(v == 0 for v in data["spectrum"][3:])
        assert data["spec_sum"] == 16

    def test_p_one_quarter(self, out):
        _, stdout = out
        assert re.search(r"=\s*53/512\s*$", stdout, re.MULTILINE), stdout

    def test_hamming_bound(self, out):
        data, _ = out
        assert data["hamming"] == 6

    def test_gv_bound(self, out):
        data, _ = out
        assert data["gv"] == 5


# ────────────────────── (4,3) even weight ──────────────────────
class TestEvenWeight43:
    """d=2, t=0, spectrum=(1,1,0,0), Σα=2.
       P(1/4)=37/64. Hamming=2, Singleton: 2<2 False, GV special case=2."""

    @pytest.fixture(scope="class")
    @classmethod
    def out(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("even")
        gmat = write_systematic_gmat(
            tmp / "even.gmat", [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
        )
        r = run_mode(1, f"G={gmat}", "p=1/4", cwd=tmp)
        assert r.returncode == 0, r.stderr
        return parse_mode1(r.stdout), r.stdout

    def test_distance_and_t(self, out):
        data, _ = out
        assert data["d"] == 2
        assert data["t"] == 0

    def test_spectrum(self, out):
        data, _ = out
        assert data["spectrum"][0] == 1
        assert data["spectrum"][1] == 1
        assert all(v == 0 for v in data["spectrum"][2:])
        assert data["spec_sum"] == 2

    def test_p_one_quarter(self, out):
        _, stdout = out
        assert re.search(r"=\s*37/64\s*$", stdout, re.MULTILINE), stdout

    def test_hamming_bound(self, out):
        data, _ = out
        assert data["hamming"] == 2

    def test_singleton_is_false(self, out):
        data, _ = out
        assert data["singleton_l"] == 2
        assert data["singleton_r"] == 2
        assert data["singleton_ok"] is False

    def test_gv_special_case(self, out):
        data, _ = out
        assert data["gv"] == 2


# ────────────────────── (5,3) duplicate columns ──────────────────────
class TestDuplicateCols53:
    """The fixture that exposed the early-return bug.
       H columns = [10,01,11,10,01], so d=2.
       Spectrum (1,3,0,0,0), Σα=4. P(1/4)=269/512."""

    @pytest.fixture(scope="class")
    @classmethod
    def out(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("dup")
        gmat = write_systematic_gmat(
            tmp / "dup.gmat",
            [[1, 0, 0, 1, 0], [0, 1, 0, 0, 1], [0, 0, 1, 1, 1]],
        )
        r = run_mode(1, f"G={gmat}", "p=1/4", cwd=tmp)
        assert r.returncode == 0, r.stderr
        return parse_mode1(r.stdout), r.stdout

    def test_distance_and_t(self, out):
        data, _ = out
        assert data["d"] == 2
        assert data["t"] == 0

    def test_spectrum(self, out):
        data, _ = out
        assert data["spectrum"][0] == 1
        assert data["spectrum"][1] == 3
        assert all(v == 0 for v in data["spectrum"][2:])
        assert data["spec_sum"] == 4
        assert data["spec_ok"] is True

    def test_p_one_quarter(self, out):
        _, stdout = out
        assert re.search(r"=\s*269/512\s*$", stdout, re.MULTILINE), stdout

    def test_singleton(self, out):
        data, _ = out
        assert data["singleton_l"] == 2
        assert data["singleton_r"] == 3
        assert data["singleton_ok"] is True


# ────────────────────── Edge cases ──────────────────────
class TestMode1EdgeCases:

    def test_n_minus_k_gt_16_rejected(self, tmp_path):
        r = run_mode(1, "p=1/4", "n=20", "k=3", "seed=1",
                     cwd=tmp_path, timeout=30)
        assert r.returncode != 0
        assert not (tmp_path / "syndrome_table.txt").exists()

    def test_seed_determinism(self, tmp_path):
        outs = []
        for i in range(2):
            sub = tmp_path / f"run{i}"; sub.mkdir()
            r = run_mode(1, "p=1/4", "n=10", "k=5", "seed=42", cwd=sub)
            assert r.returncode == 0, r.stderr
            outs.append(r.stdout)
        assert outs[0] == outs[1]

    def test_seed_variation(self, tmp_path):
        a = tmp_path / "a"; a.mkdir()
        b = tmp_path / "b"; b.mkdir()
        r1 = run_mode(1, "p=1/4", "n=12", "k=6", "seed=1", cwd=a)
        r2 = run_mode(1, "p=1/4", "n=12", "k=6", "seed=2", cwd=b)
        assert r1.returncode == 0 and r2.returncode == 0
        assert (a / "syndrome_table.txt").read_text() != \
               (b / "syndrome_table.txt").read_text()

    def test_k_out_of_range_rejected(self, tmp_path):
        for n, k in [(5, 0), (5, 5), (5, 6)]:
            r = run_mode(1, "p=1/4", f"n={n}", f"k={k}", "seed=1",
                         cwd=tmp_path, timeout=15)
            assert r.returncode != 0

    def test_missing_p_rejected(self, tmp_path):
        r = run_mode(1, "n=7", "k=4", "seed=1", cwd=tmp_path, timeout=15)
        assert r.returncode != 0