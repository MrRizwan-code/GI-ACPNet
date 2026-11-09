"""
Two INDEPENDENT Smith-Waterman local-alignment implementations.

They exist so that every reported identity can be computed twice, by
different code following different bookkeeping, and cross-checked. A bug
in one is unlikely to be mirrored in the other.

Identity convention follows the manuscript (Results 3.1.2):
    identity = (identical residues in the local alignment)
               / (length of the SHORTER sequence)
which is the convention CD-HIT uses.

Implementation A: numpy score matrix, row-wise DP, numpy traceback arrays.
Implementation B: pure Python lists, explicit pointer matrix, no numpy.
"""
import numpy as np

AA = "ARNDCQEGHILKMFPSTWYVBZX*"
_IDX = {c: i for i, c in enumerate(AA)}

# BLOSUM62, standard order above
_B62_RAW = """
4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
-4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
"""
BLOSUM62 = np.array([[int(x) for x in row.split()]
                     for row in _B62_RAW.strip().split("\n")], dtype=np.int32)


def make_scorer(scheme):
    """
    scheme: ('simple', match, mismatch) or ('blosum62',)
    Returns a 24x24 int score matrix indexed by _IDX.
    """
    if scheme[0] == "blosum62":
        return BLOSUM62.copy()
    _, m, mm = scheme[1], scheme[2], scheme[3]
    S = np.full((len(AA), len(AA)), mm, dtype=np.int32)
    np.fill_diagonal(S, m)
    return S


def encode(seq):
    return np.array([_IDX.get(c, _IDX["X"]) for c in seq], dtype=np.int16)


# ====================================================================
# IMPLEMENTATION A — numpy arrays, row-wise DP, numpy traceback
# ====================================================================
def sw_identity_A(a, b, S, gap):
    """
    Local alignment, linear gap penalty `gap` (positive number).
    Returns (n_identical, aligned_len, score).
    """
    ea, eb = encode(a), encode(b)
    n, m = len(ea), len(eb)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    # pointer: 0 stop, 1 diag, 2 up (gap in b), 3 left (gap in a)
    P = np.zeros((n + 1, m + 1), dtype=np.int8)
    srow = S[ea]                      # n x 24, score of each a-residue vs any
    for i in range(1, n + 1):
        sr = srow[i - 1][eb]          # vectorised substitution scores vs all of b
        Hprev = H[i - 1]
        Hi = H[i]
        Pi = P[i]
        for j in range(1, m + 1):
            d = Hprev[j - 1] + sr[j - 1]
            u = Hprev[j] - gap
            l = Hi[j - 1] - gap
            best = 0
            ptr = 0
            if d > best:
                best = d; ptr = 1
            if u > best:
                best = u; ptr = 2
            if l > best:
                best = l; ptr = 3
            Hi[j] = best
            Pi[j] = ptr
    k = int(H.argmax())
    i, j = divmod(k, m + 1)
    score = int(H[i, j])
    ident = 0
    alen = 0
    while i > 0 and j > 0 and P[i, j] != 0:
        p = P[i, j]
        if p == 1:
            alen += 1
            if ea[i - 1] == eb[j - 1]:
                ident += 1
            i -= 1; j -= 1
        elif p == 2:
            alen += 1
            i -= 1
        else:
            alen += 1
            j -= 1
    return ident, alen, score


# ====================================================================
# IMPLEMENTATION B — pure Python, independent bookkeeping, no numpy
# ====================================================================
def sw_identity_B(a, b, S, gap):
    """
    Same computation, written independently: Python lists, scores looked up
    per residue pair, traceback by re-deriving the winning move from H
    rather than from a stored pointer matrix.
    """
    Sl = S.tolist()
    ia = [_IDX.get(c, _IDX["X"]) for c in a]
    ib = [_IDX.get(c, _IDX["X"]) for c in b]
    n, m = len(ia), len(ib)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    best_val = 0
    best_pos = (0, 0)
    for i in range(1, n + 1):
        Srow = Sl[ia[i - 1]]
        Hi = H[i]
        Hm = H[i - 1]
        for j in range(1, m + 1):
            v = Hm[j - 1] + Srow[ib[j - 1]]
            t = Hm[j] - gap
            if t > v:
                v = t
            t = Hi[j - 1] - gap
            if t > v:
                v = t
            if v < 0:
                v = 0
            Hi[j] = v
            if v > best_val:
                best_val = v
                best_pos = (i, j)
    i, j = best_pos
    ident = 0
    alen = 0
    while i > 0 and j > 0 and H[i][j] > 0:
        cur = H[i][j]
        sub = Sl[ia[i - 1]][ib[j - 1]]
        if cur == H[i - 1][j - 1] + sub:
            alen += 1
            if ia[i - 1] == ib[j - 1]:
                ident += 1
            i -= 1; j -= 1
        elif cur == H[i - 1][j] - gap:
            alen += 1
            i -= 1
        elif cur == H[i][j - 1] - gap:
            alen += 1
            j -= 1
        else:
            break
    return ident, alen, best_val


def identity_shorter(a, b, S, gap, impl="A"):
    """Identity = identical residues / len(shorter sequence)."""
    f = sw_identity_A if impl == "A" else sw_identity_B
    ident, alen, score = f(a, b, S, gap)
    return ident / min(len(a), len(b))
