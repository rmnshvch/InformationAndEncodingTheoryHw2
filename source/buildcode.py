import sys
from source.functions import parse, generate_matrix_G, build_check_matrix_H, printM, get_coset_leaders_vectors_l2s_s2l_dist, writesyndrometable, compute_spectre, compute_decoding_error_probability, hamming_distance_bound, gilbert_varshamov_existence_bound, read_systematic_generator_matrix
from fractions import Fraction

def w(p: int = None,
      n: int = None,
      k: int = None,
      seed: int = None,
      G: str = None):
    """
    Input:
        - p in (0, 0.5)
        - n, k, seed -- respectivelly code-length, message-length, seed,
          OR path to a .txt file with G -- generating matrix
    Output:
        Code distance d and floor[ (d-1)/2 ] -- a number of correctable errors
        Spectre of leaders and inequality assertion sum(spec(..)) = 2^{n-k}
        ...
    """

    args = parse(sys.argv[1:])
    
    if not ("G" in args):
        assert "p" in args, "You are missing G=[filepath] p=[value]; in which case you must forward p, n, k, seed; p is missing"
        
        try:
            assert float(args['p']), "p must be a number. Current value is imparseable"
            p = float(args['p'])
        except ValueError:
            assert Fraction(args['p']), "p must be a number. Current value is imparseable."
            p = Fraction(args['p'])
        assert 0 < p < 0.5, "p must be in (0,0.5)"
        
        assert "n" in args, "You are missing G=[filepath] p=[value];, in which case you must forward p, n, k, seed; n is missing"
        assert int(args['n']), "n must be an integer (decimal tail is always ignored). Current value is imparseable"
        assert 2 <= int(args['n']) <= 63, f"n must be no smaller than 2 and no greater than 64. Currently received value is {int(args['n'])}"

        assert "k" in args, "You are missing G=[filepath] p=[value];, in which case you must forward p, n, k, seed; k is missing"
        assert int(args['k']), "k must be an integer (decimal tail is always ignored). Current value is imparseable"
        assert 1 <= int(args['k']) <= int(args['n']) - 1, f"k must be no smaller than 1 and no greater than n - 1. Currently received value is {int(args['k'])}"
        

        assert int(args['n']) - int(args['k']) <= 16, "n - k > 16 and my bitbrain will break against it; please pick a smaller difference."


        assert "seed" in args, "You are missing G=[filepath] p=[value];, in which case you must forward p, n, k, seed; seed is missing"
        assert type(int(args['seed'])) is int, "seed must be an integer (decimal tail is always ignored). Current value is imparseable"

        n,k,seed = int(args['n']), int(args['k']), int(args['seed'])
        G = generate_matrix_G(k, n, seed)

    else:
        assert "p" in args, "You have forward G=[filename], but you are missing p=[value]; a probability in (0,0.5)"
        try:
            assert float(args['p']), "p must be a number. Current value is imparseable"
            p = float(args['p'])
        except ValueError:
            assert Fraction(args['p']), "p must be a number. Current value is imparseable."
            p = Fraction(args['p'])
        assert 0 < p < 0.5, "p must be in (0,0.5)"
        G, n, k = read_systematic_generator_matrix(args['G'])

    H = build_check_matrix_H(G)
    coset_leaders, l2s, s2l, dist = get_coset_leaders_vectors_l2s_s2l_dist(H, get_dist=True)
    
    writesyndrometable(coset_leaders)
    spectre = compute_spectre(coset_leaders, n)
    spectre_vals = [v for v in spectre.values()]
    spectre_sum = sum(spectre_vals)
    coset_number = 2**(n-k)

    print(f"Distance is: {dist}\nThe number of correcting errors is: {(dist-1) // 2}")
    print(f"Spectre: {spectre_vals}. Sum: {spectre_sum} =? 2^(n-k) = {coset_number}: {spectre_sum == coset_number}")
    print(f"P(C, g) := 1 - sum alpha_i p^i (1-p)^(n-i) = {compute_decoding_error_probability(spectre_vals, p)}")
    print(f"Hamming distance bound is equal to {hamming_distance_bound(n,k)}")
    print(f"d <? n - k + 1 iff {dist} < {n - k + 1}: {dist < n-k+1}")
    print(f"existence bound: {gilbert_varshamov_existence_bound(n,k)}")


if __name__ == "__main__":
    w()
     