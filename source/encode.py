import sys
from source.functions import parse, read_systematic_generator_matrix, printM, encode_message, generate_error_vector
from fractions import Fraction


def _simulate(args):
    """Handle simulate=T: transmit T random messages through BSC, report
       empirical error rate and |empirical - exact|."""
    import random
    from fractions import Fraction
    from source.functions import (
        read_systematic_generator_matrix, build_check_matrix_H,
        get_coset_leaders_vectors_l2s_s2l_dist, compute_spectre,
        compute_decoding_error_probability, encode_message, matmul,
    )

    # ---- Parse and validate ----
    assert "G" in args, "simulate requires G=[filename]"
    G, n, k = read_systematic_generator_matrix(args['G'])

    assert "p" in args, "simulate requires p=[probability]"
    try:
        p = float(args['p'])
    except ValueError:
        p = float(Fraction(args['p']))
    assert 0 < p < 0.5, f"p must be in (0,0.5), got {p}"

    assert "seed" in args, "simulate requires seed=[non-negative integer]"
    try:
        seed = int(args['seed'])
    except (ValueError, TypeError):
        raise AssertionError(f"seed must be an integer, got {args['seed']!r}")
    assert seed >= 0, f"seed must be non-negative, got {seed}"

    try:
        T = int(args['simulate'])
    except (ValueError, TypeError):
        raise AssertionError(
            f"simulate must be a positive integer, got {args['simulate']!r}"
        )
    assert T >= 1, f"simulate must be >= 1, got {T}"

    # ---- Build decoder + exact error once ----
    H = build_check_matrix_H(G)
    coset_leaders, _, s2l, _ = get_coset_leaders_vectors_l2s_s2l_dist(H)
    spectre = compute_spectre(coset_leaders, n)
    exact = float(compute_decoding_error_probability(list(spectre.values()), p))

    # ---- Monte-Carlo loop ----
    rng = random.Random(seed)
    n_errors = 0

    for _ in range(T):
        # Uniform random message
        u_vec = [rng.randint(0, 1) for _ in range(k)]

        # Encode: c = u·G
        c_vec = encode_message("".join(map(str, u_vec)), G)

        # BSC noise
        e_vec = [1 if rng.random() < p else 0 for _ in range(n)]

        # Received
        y_vec = [(c_vec[i] + e_vec[i]) % 2 for i in range(n)]

        # Syndrome decode
        syn_col = matmul(H, [[b] for b in y_vec])
        s_int = sum(syn_col[i][0] << i for i in range(len(syn_col)))
        leader = [(s2l[s_int] >> i) & 1 for i in range(n)]
        c_hat = [(y_vec[i] + leader[i]) % 2 for i in range(n)]

        # Error if decoded codeword differs from transmitted
        if c_hat != c_vec:
            n_errors += 1

    empirical = n_errors / T
    deviation = abs(empirical - exact)

    print(f"Simulation: T={T}, p={p}, seed={seed}")
    print(f"Empirical error rate:   {empirical:.6f}  ({n_errors}/{T})")
    print(f"Exact error probability:{exact:.6f}")
    print(f"|Empirical - Exact|:    {deviation:.6f}")

def w(G: str = None,
      u: str = None,
      e: list = None,
      p: float = None,
      seed: float = None,
      simulate: int = None):
    """
    G: 
    """
    
    args = parse(sys.argv[1:])

    if "simulate" in args:
        _simulate(args)
        return

    assert "u" in args, "Must forward u=[message string]"
    u = args['u']
    u = u.replace("0", "")
    u = u.replace("1", "")
    assert u == "", "the message u must consist of binary symbols: 0 and 1"
    u = args['u']

    assert "G" in args, "Must foward G=[filename] in arguments to this function"
    G,n,k = read_systematic_generator_matrix(args['G'])

    if 'e' in args:
        e = list(map(int, args['e']))
        assert len(e) == n, "Incompatible dimensions of the code and provided error vector."

    elif 'seed' in args or 'p' in args:
        assert 'seed' in args, "You have forwarded p=[probability] in args, but not seed. Both are required to generate an error vector."
        assert 'p' in args, "You have forwarded seed=[random_seed] in args, but not p=[probability]. Both are required to generate an error vector."

        assert int(args['seed']), 'seed must be an integer!!'
        assert Fraction(args['p']), "p must be a rational fraction or a decimal floating point. The current value is imparseable."
        assert 0.0 < Fraction(args['p']) < 0.5, "p must be in (0, 0.5)"

        e = generate_error_vector(n, Fraction(args['p']), int(args['seed']))
    else:
        e = [0 for i in range(n)]

    encoded_message = encode_message(u, G)
    received_message = [(encoded_message[i] + e[i]) % 2 for i in range(n)]

    print("The ciphertext:", "".join(map(str, encoded_message)))
    print("The error vector:", "".join(map(str, e)))
    print("The 'received' message:", "".join(map(str, received_message)))

if __name__ == "__main__":
    w()