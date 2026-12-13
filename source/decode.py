import sys
from source.functions import matmul, build_check_matrix_H, get_coset_leaders_vectors_l2s_s2l_dist, parse, read_systematic_generator_matrix

def w(G: str = None,
      y: int = None):
    """
    G [str]: filename of the .txt with the generating matrix
    y [int]: a received message vector
    """

    args = parse(sys.argv[1:])

    assert "G" in args, "Must foward G=[filename] in arguments to this function"
    G,n,k = read_systematic_generator_matrix(args['G'])

    assert "y" in args, "Must forward u=[message string]"
    y = args['y']
    y = y.replace("0", "")
    y = y.replace("1", "")
    assert y == "", "the message u must consist of binary symbols: 0 and 1"
    y = [list(map(int, args['y']))]

    assert len(y[0]) == n, f"the message does not match the code's dimension: {len(y)} vs {n}"

    H = build_check_matrix_H(G)
    coset_leaders, l2s, s2l, dist = get_coset_leaders_vectors_l2s_s2l_dist(H)

    message_syndrome = matmul(H, [[i] for i in y[0]])

    s_int = sum(message_syndrome[i][0] << i for i in range(len(message_syndrome)))
    cosetleader = [(s2l[s_int] >> i) & 1 for i in range(n)]
    decoded_message = [(a+b)%2 for a,b in zip(y[0], cosetleader)]
    
    

    print(f"Original message vector: {"".join(map(str, y[0]))}")
    print(f"Message's syndrome: {"".join(map(str, [i[0] for i in message_syndrome]))}")
    print(f"Relevant coset leader: {"".join(map(str, cosetleader))}")
    print(f"Decoded message: {"".join(map(str, decoded_message))}")

if __name__ == "__main__":
    w()