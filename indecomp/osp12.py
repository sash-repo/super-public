"""Deformations of the irreducible osp(1|2)-modules L^m, m < p, in characteristic p > 2.

For every prime p in the list and every m < p: the dimensions of H^1(osp(1|2); End L^m) in the integer
weights 0, p, -p, from the values (F, E) = (c(x_1), c(y_1)) of a cocycle on the generators; and, for
m = (p-1)/2, the representation in V (x) Lambda(mu_1, mu_2) with its term b.
Usage: python3 osp12.py [maxp]
"""
import sys
def rk(M, p):
    M = [[v % p for v in r] for r in M]; r = 0
    for c in range(len(M[0]) if M else 0):
        q = next((i for i in range(r, len(M)) if M[i][c]), None)
        if q is None: continue
        M[r], M[q] = M[q], M[r]; iv = pow(M[r][c], -1, p); M[r] = [v*iv % p for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]: f = M[i][c]; M[i] = [(a-f*b) % p for a, b in zip(M[i], M[r])]
        r += 1
    return r
def mm(A, B, p): return [[sum(a*b for a, b in zip(r, c)) % p for c in zip(*B)] for r in A]
def lc(p, *t):
    n = len(t[0][1]); return [[sum(c*M[i][j] for c, M in t) % p for j in range(n)] for i in range(n)]
def rep(m, p):      # basis l_m, ..., l_{-m}: index k <-> l_{m-k}
    n = 2*m+1; X = [[0]*n for _ in range(n)]; Y = [[0]*n for _ in range(n)]
    for k in range(1, n): X[k-1][k] = (-(k//2) if k % 2 == 0 else m-(k-1)//2) % p
    for k in range(n-1): Y[k+1][k] = 1
    H = [[(m-i) % p if i == j else 0 for j in range(n)] for i in range(n)]
    return X, Y, H
def h1(m, p, w):
    """dim of H^1 in the integer weight w; the parity of the cochain is w mod 2"""
    X, Y, H = rep(m, p); n = 2*m+1; s = 1 if w % 2 else -1       # G = F Y - s Y F + E X - s X E
    deg = lambda i, j: j - i                                     # degree of the matrix unit (i, j)
    Fv = [(i, j) for i in range(n) for j in range(n) if deg(i, j) == w+1]
    Ev = [(i, j) for i in range(n) for j in range(n) if deg(i, j) == w-1]
    Tv = [(i, j) for i in range(n) for j in range(n) if deg(i, j) == w]
    U = lambda i, j: [[int((a, b) == (i, j)) for b in range(n)] for a in range(n)]
    def eqs(F, E):
        G = lc(p, (1, mm(F, Y, p)), (-s, mm(Y, F, p)), (1, mm(E, X, p)), (-s, mm(X, E, p)))
        # H' = H + mu G, [H', X'] = X', [H', Y'] = -Y' to the first order in mu; mu odd passes X, Y with a sign
        c1 = lc(p, (1, mm(H, F, p)), (-1, mm(F, H, p)), (1, mm(G, X, p)), (-(-1 if w % 2 else 1), mm(X, G, p)), (-1, F))
        c2 = lc(p, (1, mm(H, E, p)), (-1, mm(E, H, p)), (1, mm(G, Y, p)), (-(-1 if w % 2 else 1), mm(Y, G, p)), (1, E))
        return sum(c1, []) + sum(c2, [])
    O = [[0]*n for _ in range(n)]
    cols = [eqs(U(*q), O) for q in Fv] + [eqs(O, U(*q)) for q in Ev]
    Z = len(cols) - (rk(cols, p) if cols else 0)
    t = -1 if w % 2 else 1
    bd = [sum(lc(p, (1, mm(U(*q), X, p)), (-t, mm(X, U(*q), p))), []) + sum(lc(p, (1, mm(U(*q), Y, p)), (-t, mm(Y, U(*q), p))), []) for q in Tv]
    return Z - (rk(bd, p) if bd else 0)
# 2 mu-parameters: elements of End(V) (x) Lambda(mu1, mu2) as (M_0, M_1, M_2, M_12), coefficient of 1, mu1, mu2, mu1 mu2
def lam(m, p):
    n = 2*m+1; sg = [[(-1)**(i+j) for j in range(n)] for i in range(n)]
    tw = lambda A: [[sg[i][j]*A[i][j] for j in range(n)] for i in range(n)]      # (-1)^{p(A)} A
    def mul(A, B):   # (A_0 + mu1 A_1 + mu2 A_2 + mu1mu2 A_12)(B_0 + ...), mu's written on the left
        return (mm(A[0], B[0], p), lc(p, (1, mm(A[1], B[0], p)), (1, mm(tw(A[0]), B[1], p))), lc(p, (1, mm(A[2], B[0], p)), (1, mm(tw(A[0]), B[2], p))),
                lc(p, (1, mm(A[3], B[0], p)), (1, mm(A[0], B[3], p)), (1, mm(tw(A[1]), B[2], p)), (-1, mm(tw(A[2]), B[1], p))))
    return mul
def two(p):
    m = (p-1)//2; X, Y, H = rep(m, p); n = p; O = [[0]*n for _ in range(n)]; half = (p+1)//2
    E = lambda i, j: [[int((m-a, m-b) == (i, j)) for b in range(n)] for a in range(n)]
    b = [[0]*n for _ in range(n)]
    for k in range(1, 2*m+1): b[k-1][k] = (-1)**k*half % p
    mul = lam(m, p); plus = lambda A, B, s=1: tuple(lc(p, (1, a), (s, c)) for a, c in zip(A, B))
    def check(bb):
        x = (X, lc(p, (-1, E(-m, m))), O, bb); y = (Y, O, lc(p, (half, E(m, -m))), O)
        h = plus(mul(x, y), mul(y, x))
        r1 = plus(plus(mul(h, x), mul(x, h), -1), x, -1); r2 = plus(plus(mul(h, y), mul(y, h), -1), y)
        x2 = mul(x, x); y2 = mul(y, y)
        tab = lc(p, (2, x2[1])) == lc(p, (1, E(1-m, m)), (1, E(-m, m-1))) and lc(p, (2, y2[2])) == lc(p, (1, E(m, 1-m)), (-1, E(m-1, -m)))
        return all(not any(map(any, q)) for q in r1+r2), h[0] == H and not any(map(any, h[1]+h[2]+h[3])), tab
    return check(b), check(O)[0]
P = int(sys.argv[1]) if len(sys.argv) > 1 else 13
cnt = 0
for p in [q for q in range(3, P+1) if all(q % d for d in range(2, q))]:
    ok = True
    for m in range(p):
        got = [h1(m, p, w) for w in (0, p, -p)]; want = [0, 1, 1] if 2*m == p-1 else [0, 0, 0]; cnt += 1
        if got != want: ok = False; print('p', p, 'm', m, got)
    print('p = %d: H^1 in the weights 0, p, -p is 0, 1, 1 exactly for m = (p-1)/2: %s; (relations, h unchanged, table) with b: %s; relations without b: %s' % ((p, ok) + two(p)), flush=True)
print('cases:', cnt)
