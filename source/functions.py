"""Здесь будут вспомогательные функции"""

import random
from collections import deque
from typing import List, Sequence, Tuple
from pathlib import Path
import sys
import math

def printM(M: list, sep: str = " ", align: str = ">"):
    """
    Snugly prints a matrix (double list) M
    """

    if not M:
        print("[]")
        return

    rows = [[str(x) for x in row] for row in M]

    ncols = max(len(r) for r in rows)
    widths = [
        max((len(r[c]) for r in rows if c < len(r)), default=0)
        for c in range(ncols)
    ]

    for r in rows:
        cells = [f"{x:{align}{widths[c]}}" for c, x in enumerate(r)]
        print(sep.join(cells))

def matmul(A, B):
    """
    A,B: lists that represent matrices.
         The number of columns at A must be equal to the number of rows at B
    
    Returns: A @ B 
    """
    return [[sum(a * b for a, b in zip(row, col)) % 2 for col in zip(*B)] for row in A]


def parse(argv):
    """
    Parses arguments from the terminal
    """
    out = {}
    for arg in argv:
        k, sep, v = arg.partition("=")
        if not sep:
            sys.exit(f"bad arg {arg!r}, expected key=value")
        out[k] = v
    return out


def gen_random_bits(seed: int, n: int):
    """
    seed: random seed
    n: number of random values for output
    """

    rng = random.Random(seed)
    x = rng.getrandbits(n)
    bits = [(x >> i) & 1 for i in range(n)]

    return bits



def generate_matrix_G(k, n, seed):
    """
    Builds G = (I_k | G_0), where G_0 is k times (n-k);
               seed controls the random bit generator.
    """

    bits = gen_random_bits(seed, k * (n-k))
    G = [[1 if i == j else 0 if j < k else bits.pop() for j in range(n)] for i in range(k)]

    return G

def build_check_matrix_H(G):
    """
    G: Generative matrix

    Builds H = (G_0^T | I_n-k)
    """


    k = len(G)
    n = len(G[0])

    m = n - k
    return [[G[i][k + j] for i in range(k)] + [int(j == l) for l in range(m)] for j in range(m)]



def compute_coset_leaders(H: Sequence[Sequence[int]], get_dist: bool = False) -> List[int]:
    """
    Computes one minimum-weight coset leader for each of the 2^(n-k) cosets
    of the binary linear code C = ker(H) in O(n * 2^(n-k)) time.

    Args:
        H: An (n - k) x n binary parity-check matrix of full row rank (n - k).

    Returns:
        A list N of 2^(n-k) integers, where each integer is an n-bit bitmask
        representing a canonical coset leader (bit j corresponds to coordinate j).
    """
    if not H or not H[0]:
        raise ValueError("Parity-check matrix H must be non-empty.")

    r = len(H)        # Redundancy: n - k
    n = len(H[0])     # Code length: n
    num_cosets = 1 << r

    # Encode each column j of H as an r-bit integer (syndrome of e_j)
    cols = [0] * n
    for j in range(n):
        col_val = 0
        for i in range(r):
            if H[i][j] & 1:
                col_val |= (1 << i)
        cols[j] = col_val

    # O(1) lookup table for visited syndromes
    syndrome_table: List[Optional[int]] = [None] * num_cosets
    syndrome_table[0] = 0

    # N stores the canonical coset leaders (starting with the zero vector 0)
    d: Optional[int] = None if not get_dist else compute_minimum_distance(H)
    N = [0]
    syndromes = [0]
    if num_cosets == 1:
        return N, syndromes, [0], 1

    # BFS queue storing tuples: (current_syndrome, current_leader_bitmask, max_bit_index)
    queue = deque([(0, 0, -1)])

    while queue:
        syndrome, leader, max_idx = queue.popleft()

        # Expand strictly increasing coordinates k > max_idx (so k ∉ supp(w_r))
        for k in range(max_idx + 1, n):
            next_syndrome = syndrome ^ cols[k]

            # Member[v', S] == false
            if syndrome_table[next_syndrome] is None:
                next_leader = leader | (1 << k)
                syndrome_table[next_syndrome] = next_leader
                N.append(next_leader)
                syndromes.append(next_syndrome)

                if len(N) == num_cosets:
                    return N, syndromes, syndrome_table, d

                queue.append((next_syndrome, next_leader, k))
            

    if len(N) != num_cosets:
        raise ValueError(
            f"Found {len(N)} cosets instead of {num_cosets}; H does not have full row rank."
        )

    return N, syndromes, syndrome_table, d


def bitmask_to_vector(mask: int, n: int) -> Tuple[int, ...]:
    """Helper to convert an n-bit integer bitmask into a binary tuple (x_0, ..., x_{n-1})."""
    return tuple((mask >> i) & 1 for i in range(n))


def get_coset_leaders_vectors_l2s_s2l_dist(H, get_dist: bool = False):
    """
    H: Parity-check matrix
    get_dist: If False the returned distance is None

    Computes coset leaders and returns a dictionary d = {
        idx: [weight (int), binary vector (tuple)]
    } 
    """
    leaders_mask, l2s, s2l, dist = compute_coset_leaders(H, get_dist=get_dist) #l2s = leaders -> syndromes table
    n = len(H[0])

    d = {}

    for idx, mask in enumerate(leaders_mask):
        vec = bitmask_to_vector(mask, n)
        d[idx] = [mask.bit_count(), vec, l2s[idx]]
    return d, l2s, s2l, dist


def writesyndrometable(leaders, filename="syndrome_table"):
    """
    leaders: a dict of idx: weight, leader, syndrome
    filename: a string of the to-be-written file's name
    
    writes out a syndrome table into the file
    """

    with open(f"{filename}.txt", 'w') as f:
        for w,l,s in leaders.values():
            f.write(f"{l}: {s}\n")
        f.close()


def compute_spectre(coset_leader_table, n):
    """
    coset_leader_table: a table received from get_coset_leaders..
    n: an integer s.t. C subset R^n
    """
    wt = {i:0 for i in range(n)}
    for w, _, _ in coset_leader_table.values():
        wt[w] += 1
    return wt


def compute_decoding_error_probability(spectre, p):
    """
    spectre: list = the code's spectre
    p: float = the set probability chance

    Computes an exact decoding error probability
    by the formula of
    P(C, g) = 1 - sum alpha_i p^i (1-p)^(n-i)
    """

    n = len(spectre)
    return 1 - sum([spectre[i] * (p**i) * ((1-p)**(n-i)) for i in range(n)])


def hamming_distance_bound(n: int, k: int) -> int:
    """
    Computes 2 * t_H + 2, where t_H is the largest integer 0 le t' le n
    satisfying sum_{i=0}^{t'} (n -newline- i)^T < 2^(n - k).
    """
    limit = 1 << (n - k) 
    
    if limit <= 1:
        raise ValueError("No t' >= 0 satisfies sum_{i=0}^{t'} comb(n, i) < 2^(n - k) when n == k.")

    binom = 1
    ball_vol = 1
    t_H = 0

    for i in range(1, n + 1):
        binom = binom * (n - i + 1) // i
        if ball_vol + binom <= limit:
            ball_vol += binom
            t_H = i
        else:
            break

    return 2 * t_H + 2


def gilbert_varshamov_existence_bound(n: int, k: int) -> int:
    """
    slop-slop-slop
    """
    if n < 2 or not (0 <= k < n):
        raise ValueError("Требуется n >= 2 и 0 <= k < n (то есть n - k >= 1).")

    limit = 1 << (n - k)  # 2^(n - k)
    
    # При i = 0 (соответствует d' = 2): comb(n - 1, 0) = 1 < 2^(n - k) всегда при n - k >= 1
    binom = 1      # comb(n - 1, 0)
    ball_vol = 1   # sum_{i=0}^0 comb(n - 1, i)
    d_prime = 2    # Гарантированно выполняется при d' = 2

    # Проверяем последующие значения i = d' - 2 (то есть d' = i + 2)
    for i in range(1, n - 1):
        binom = binom * (n - 1 - i + 1) // i  # comb(n - 1, i)
        if ball_vol + binom < limit:
            ball_vol += binom
            d_prime = i + 2
        else:
            break

    return d_prime


def read_systematic_generator_matrix(
    filepath: Union[str, Path],
) -> Tuple[List[List[int]], List[List[int]], int, int]:
    """
    slopslopslop
    """
    raw_lines = Path(filepath).read_text(encoding="utf-8").splitlines()
    G: List[List[int]] = []

    for line_num, line in enumerate(raw_lines, start=1):
        row_str = line.strip()
        if not row_str:
            continue  # Ignore trailing empty lines at EOF

        if not all(ch in ("0", "1") for ch in row_str):
            raise ValueError(
                f"Line {line_num} must be a strict binary string ('0' and '1' only): {row_str!r}"
            )

        G.append([int(ch) for ch in row_str])

    if not G:
        raise ValueError("The matrix file is empty.")

    k = len(G)
    n = len(G[0])

    if any(len(row) != n for row in G):
        raise ValueError("All rows in G must have the exact same length n.")

    if not (1 <= k <= n - 1):
        raise ValueError(f"Invalid dimensions: expected 1 <= k <= n - 1, got k={k}, n={n}.")

    # Verify the left k x k block is the identity matrix I_k
    for i in range(k):
        for j in range(k):
            expected = 1 if i == j else 0
            if G[i][j] != expected:
                raise ValueError(
                    f"Matrix G is not in systematic form (I_k | G_0) at row {i}, col {j}."
                )

    
    return G, n, k


def encode_message(u: str, G: list):
    """
    u: a row of 0 and 1s; the message
    G: generation matrix

    outputs c = uG
    """

    uVector = [list(list(map(int, u)))]
    return matmul(uVector, G)[0]


def generate_error_vector(n: int, p: float, seed: int):
    """
    n (int): the dimension of the code
    p (int): the probability of 1 in the error vector
    seed (int): random seed

    Returns: Error vector
    """

    rng = random.Random(seed)
    return [1 if rng.random() < p else 0 for _ in range(n)]


def bsc_capacity(p: float) -> float:
    """
    slopslopslopslop
    Вычисляет пропускную способность ДСК C(p) = 1 - H_2(p)."""
    if p <= 0.0 or p >= 1.0:
        return 1.0
    if math.isclose(p, 0.5):
        return 0.0
    h2 = -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)
    return 1.0 - h2

def compare_rate_with_capacity(k: int, n: int, p: float) -> None:
    """
    slopslopslopslop
    """
    rate = k / n
    cap = bsc_capacity(p)
    diff = cap - rate

    print(f"Скорость кода R = k/n = {k}/{n} = {rate:.6f}")
    print(f"Пропускная способность ДСК C(p) = {cap:.6f}")
    if rate < cap:
        print(f"Сравнение: R < C(p) (запас до предела Шеннона: C(p) - R = {diff:.6f})")
    elif math.isclose(rate, cap):
        print("Сравнение: R == C(p) (скорость равна пропускной способности)")
    else:
        print(f"Сравнение: R > C(p) (превышение предела Шеннона на {-diff:.6f} за счёт конечной длины n и допуска epsilon)")


def compute_minimum_distance(H):
    """
    Computes d(C) = min wt(c) for c ∈ ker(H), c ≠ 0,
    via BFS over (syndrome, max_idx) states.

    Uses each column of H at most once (the max_idx filter),
    so it can never re-use a column to fake a lighter codeword.

    Complexity: O(n² · 2^(n-k)). Under the spec's n-k ≤ 16 constraint
    this is bounded, since Singleton gives d ≤ n-k+1 ≤ 17 and BFS
    terminates as soon as the zero syndrome is revisited.
    """
    from collections import deque

    if not H or not H[0]:
        raise ValueError("Parity-check matrix H must be non-empty.")

    r = len(H)
    n = len(H[0])

    cols = [0] * n
    for j in range(n):
        for i in range(r):
            if H[i][j] & 1:
                cols[j] |= (1 << i)

    if any(c == 0 for c in cols):
        return 1                    # zero column ⇒ weight-1 codeword e_j

    # BFS from the empty subset. A state (s, m) means "some subset of
    # columns {0, ..., m} sums to syndrome s". Because m strictly increases
    # along each path, each column is added at most once.
    visited = {(0, -1)}
    queue   = deque([(0, -1, 0)])   # (syndrome, max_idx, depth)

    while queue:
        s, m, depth = queue.popleft()

        if depth > 0 and s == 0:
            return depth            # first non-trivial return to 0 ⇒ d

        for k in range(m + 1, n):
            ns = s ^ cols[k]
            if (ns, k) not in visited:
                visited.add((ns, k))
                queue.append((ns, k, depth + 1))

    return n                        # defensive; full-rank H always finds d ≤ n-k+1