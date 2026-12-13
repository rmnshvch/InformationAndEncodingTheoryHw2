import sys
from source.functions import parse, generate_matrix_G, build_check_matrix_H, get_coset_leaders_vectors_l2s_s2l_dist, compute_spectre, compute_decoding_error_probability, compare_rate_with_capacity
from fractions import Fraction

def w(n: int = None,
      p: Fraction = None,
      epsilon: Fraction = None,
      seed: int = None):
    """
    n (int): a number greater or equal to 2
    p (float / Fraction): a value in (0, 0.5)
    epsilon (float / Fraction): a value in (0, 1)
    seed (int): a random seed

    ...
    """

    args = parse(sys.argv[1:])

    assert "n" in args, "You must forward n, p, epsilon, seed; n is missing"
    assert int(args['n']), "n must be an integer (decimal tail is always ignored). Current value is imparseable"
    assert 2 <= int(args['n']) <= 63, f"n must be no smaller than 2 and no greater than 64. Currently received value is {int(args['n'])}"

    assert "p" in args, "You must forward n, p, epsilon, seed; p is missing"
        
    try:
        assert float(args['p']), "p must be a number. Current value is imparseable"
        p = float(args['p'])
    except ValueError:
        assert Fraction(args['p']), "p must be a number. Current value is imparseable."
        p = Fraction(args['p'])
    assert 0 < p < 0.5, "p must be in (0,0.5)"

    assert "epsilon" in args, "You must forward n, p, epsilon, seed; epsilon is missing"
    assert Fraction(args['epsilon']), "epsilon must be a number. Current value is imparseable."
    assert 0 < Fraction(args['epsilon']) < 1, "epsilon must be in (0, 1)."

    assert "seed" in args, "You must forward n, p, epsilon, seed; seed is missing"
    assert int(args['seed']), "seed must be an integer (decimal tail is always ignored). Current value is imparseable"

    n = int(args['n'])
    seed = int(args['seed'])
    epsilon = Fraction(args['epsilon'])

    ks = [n - i - 1 for i in range(min(16, n-1))]
    competent_k = None

    for k in ks:
        G = generate_matrix_G(k, n, seed)
        H = build_check_matrix_H(G)
        coset_leaders, l2s, s2l, dist = get_coset_leaders_vectors_l2s_s2l_dist(H)
        spectre = compute_spectre(coset_leaders, n)
        spectre_vals = [v for v in spectre.values()]
        decoding_probability = compute_decoding_error_probability(spectre_vals, p)
        if not competent_k:
            if decoding_probability <= epsilon:
                competent_k = k


        print(f"k: P(C, g) <=> {k}: {decoding_probability:.4f}")
    
    if competent_k:
        compare_rate_with_capacity(competent_k, n, p)
    else:
        print(f"k s.t. P(C, g) <= epsilon does not exist :wilted_flower:")



if __name__ == "__main__":
    w()
