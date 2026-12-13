"""
Shared helpers / fixtures. Only MODE_SCRIPTS paths need editing.
The sys.path insertion lets `test_minimum_distance.py` import
`code.functions` directly.
"""
import re
import subprocess
import sys
from pathlib import Path
import os

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))          # so `from code.functions import ...` works

# ===================== ADAPT =====================
MODE_SCRIPTS = {
    1: "source.buildcode",
    2: "source.encode",
    3: "source.decode",
    4: "source.speedestim",
}
# =================================================


def run_mode(mode, *args, timeout=180, cwd=None):
    module = MODE_SCRIPTS[mode]                # e.g. "source.mode1"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "-m", module, *map(str, args)]
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        cwd=str(cwd or PROJECT_ROOT), env=env,
    )

def simulate_args(*, code_file, p, seed, T):
    """Build CLI args for mode 2's --simulate T path (key=value style)."""
    return [f"G={code_file}", f"p={p}", f"seed={seed}", f"simulate={T}"]

def write_systematic_gmat(path: Path, G):
    """Matches read_systematic_generator_matrix: each row = contiguous 0/1 string."""
    lines = ["".join(str(b) for b in row) for row in G]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------- Output regexes ----------
RE_DIST      = re.compile(r"Distance is:\s*(\d+)")
RE_TCORR     = re.compile(r"The number of correcting errors is:\s*(\d+)")
RE_SPECTRUM  = re.compile(r"Spectre:\s*\[([^\]]*)\]")
RE_SPEC_SUM  = re.compile(r"Sum:\s*(\d+)\s*=\?\s*2\^\(n-k\)\s*=\s*(\d+):\s*(True|False)")
RE_P         = re.compile(r"P\(C, g\).*=\s*(\S+)\s*$", re.MULTILINE)
RE_HAMMING   = re.compile(r"Hamming distance bound is equal to\s*(\d+)")
RE_SINGLETON = re.compile(r"n - k \+ 1.*?(\d+)\s*<\s*(\d+):\s*(True|False)")
RE_GV        = re.compile(r"existence bound:\s*(\d+)")

RE_CT   = re.compile(r"The ciphertext:\s*([01]+)")
RE_ERR  = re.compile(r"The error vector:\s*([01]+)")
RE_RECV = re.compile(r"The 'received' message:\s*([01]+)")

RE_Y       = re.compile(r"Original message vector:\s*([01]+)")
RE_SYND    = re.compile(r"Message's syndrome:\s*([01]+)")
RE_LEADER  = re.compile(r"Relevant coset leader:\s*([01]+)")
RE_DECODED = re.compile(r"Decoded message:\s*([01]+)")

RE_KROW = re.compile(r"k: P\(C, g\) <=>\s*(\d+):\s*([\d.eE+-]+)")
RE_RATE = re.compile(r"Скорость кода R = k/n = (\d+)/(\d+)")


def parse_mode1(stdout):
    return {
        "d":           int(RE_DIST.search(stdout).group(1)),
        "t":           int(RE_TCORR.search(stdout).group(1)),
        "spectrum":    [int(x) for x in RE_SPECTRUM.search(stdout).group(1).split(",")],
        "spec_sum":    int(RE_SPEC_SUM.search(stdout).group(1)),
        "spec_total":  int(RE_SPEC_SUM.search(stdout).group(2)),
        "spec_ok":     RE_SPEC_SUM.search(stdout).group(3) == "True",
        "P":           RE_P.search(stdout).group(1),
        "hamming":     int(RE_HAMMING.search(stdout).group(1)),
        "singleton_l": int(RE_SINGLETON.search(stdout).group(1)),
        "singleton_r": int(RE_SINGLETON.search(stdout).group(2)),
        "singleton_ok":RE_SINGLETON.search(stdout).group(3) == "True",
        "gv":          int(RE_GV.search(stdout).group(1)),
    }


def parse_mode4(stdout):
    rows = [(int(m.group(1)), m.group(2)) for m in RE_KROW.finditer(stdout)]
    not_found = ("does not exist" in stdout) or ("не сущ" in stdout.lower())
    rate = None
    mr = RE_RATE.search(stdout)
    if mr:
        rate = (int(mr.group(1)), int(mr.group(2)))
    return rows, not_found, rate


# ---------- Code fixtures ----------
@pytest.fixture
def hamming_7_4_gmat(tmp_path):
    G0 = [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
    G = [[1 if i == j else 0 for j in range(4)] + G0[i] for i in range(4)]
    return write_systematic_gmat(tmp_path / "hamming_7_4.gmat", G)


@pytest.fixture
def repetition_5_1_gmat(tmp_path):
    return write_systematic_gmat(tmp_path / "rep_5_1.gmat", [[1] * 5])


@pytest.fixture
def even_weight_4_3_gmat(tmp_path):
    G = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]]
    return write_systematic_gmat(tmp_path / "even_4_3.gmat", G)


@pytest.fixture
def duplicate_cols_5_3_gmat(tmp_path):
    """The (5,3) code that broke the old early-return path.
       H = [P^T | I_2] with columns [10, 01, 11, 10, 01] ⇒ d = 2."""
    G = [[1, 0, 0, 1, 0],
         [0, 1, 0, 0, 1],
         [0, 0, 1, 1, 1]]
    return write_systematic_gmat(tmp_path / "dup_5_3.gmat", G)


@pytest.fixture
def hamming_7_4_gmat_path(hamming_7_4_gmat):
    return str(hamming_7_4_gmat)


@pytest.fixture
def repetition_5_1_gmat_path(repetition_5_1_gmat):
    return str(repetition_5_1_gmat)