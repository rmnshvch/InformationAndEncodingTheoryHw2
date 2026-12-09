"""Здесь будут вспомогательные функции"""

import random
from collections import deque
from typing import List, Sequence, Tuple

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
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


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



def compute_coset_leaders(H: Sequence[Sequence[int]]) -> List[int]:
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
    visited = bytearray(num_cosets)
    visited[0] = 1

    # N stores the canonical coset leaders (starting with the zero vector 0)
    N = [0]
    if num_cosets == 1:
        return N

    # BFS queue storing tuples: (current_syndrome, current_leader_bitmask, max_bit_index)
    queue = deque([(0, 0, -1)])

    while queue:
        syndrome, leader, max_idx = queue.popleft()

        # Expand strictly increasing coordinates k > max_idx (so k ∉ supp(w_r))
        for k in range(max_idx + 1, n):
            next_syndrome = syndrome ^ cols[k]

            # Member[v', S] == false
            if not visited[next_syndrome]:
                visited[next_syndrome] = 1
                next_leader = leader | (1 << k)
                N.append(next_leader)

                if len(N) == num_cosets:
                    return N

                queue.append((next_syndrome, next_leader, k))

    if len(N) != num_cosets:
        raise ValueError(
            f"Found {len(N)} cosets instead of {num_cosets}; H does not have full row rank."
        )

    return N


def bitmask_to_vector(mask: int, n: int) -> Tuple[int, ...]:
    """Helper to convert an n-bit integer bitmask into a binary tuple (x_0, ..., x_{n-1})."""
    return tuple((mask >> i) & 1 for i in range(n))


def get_coset_leaders_vectors(H):
    """
    H: Parity-check matrix

    Computes coset leaders and returns a dictionary d = {
        idx: [weight (int), binary vector (tuple)]
    } 
    """
    leaders_mask = compute_coset_leaders(H)
    n = len(H[0])

    d = {}

    for idx, mask in enumerate(leaders_mask):
        vec = bitmask_to_vector(mask, n)
        d[idx] = [mask.bit_count(), vec]
    return d