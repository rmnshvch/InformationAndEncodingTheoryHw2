import sys
from source.functions import parse, read_systematic_generator_matrix, printM, encode_message, generate_error_vector
from fractions import Fraction


def w(G: str = None,
      u: str = None,
      e: list = None,
      p: float = None,
      seed: float = None,):
    """
    G: 
    """
    
    args = parse(sys.argv[1:])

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