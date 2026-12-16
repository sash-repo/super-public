"""Enumerate all g0-dominant integral highest weights lam != 0 with dim L0(lam) <= B
and compute dim L(lam) (distinguished Borel), reporting those with dim L(lam) <= B."""
from fractions import Fraction as Fr
from hwdim import irr_dim, ip
from algs import *
import sys, itertools

def solve(M, b):
    n = len(M); A = [list(map(Fr, r)) + [Fr(x)] for r, x in zip(M, b)]
    m = len(A[0]) - 1
    row = 0; pivs = []
    for c in range(m):
        p = next((i for i in range(row, n) if A[i][c] != 0), None)
        if p is None: continue
        A[row], A[p] = A[p], A[row]
        A[row] = [x / A[row][c] for x in A[row]]
        for i in range(n):
            if i != row and A[i][c] != 0:
                f = A[i][c]; A[i] = [x - f*y for x, y in zip(A[i], A[row])]
        pivs.append(c); row += 1
    assert row == m, "underdetermined"
    x = [Fr(0)]*m
    for i, c in enumerate(pivs): x[c] = A[i][m]
    return x

def pos_roots(G, simple):
    def refl(v, g): c = 2*ip(G, v, g)/ip(G, g, g); return tuple(x - c*y for x, y in zip(v, g))
    roots = set(tuple(s) for s in simple); frontier = list(roots)
    while frontier:
        new = []
        for v in frontier:
            for g in simple:
                w = refl(v, tuple(g))
                if w not in roots and w not in set(tuple(-x for x in r) for r in roots):
                    roots.add(w); new.append(w)
        frontier = new
    # keep those that are nonneg combos: decide sign by a generic functional
    return list(roots)

def weyl_dim(G, posr, rho, lam):
    num = Fr(1)
    for g in posr:
        num *= ip(G, [a+b for a, b in zip(lam, rho)], g) / ip(G, rho, g)
    return num

def run(name, al, G, par, g0simple, B, extra_rows=None, extra_rhs=None, verbose=False):
    posr = pos_roots(G, g0simple)
    # ensure positivity w.r.t. simple roots: express in simple roots
    rho = [sum(g[i] for g in posr)/2 for i in range(len(G))]
    r0 = len(g0simple)
    def lam_of(labels):
        M = [[2*G[a][b2]*0 for b2 in range(len(G))] for a in range(r0)]
        M = []
        for g in g0simple:
            nn = ip(G, g, g)
            M.append([2*sum(G[a][b]*g[b] for b in range(len(G)))/nn for a in range(len(G))])
        rhs = list(labels)
        if extra_rows: M += extra_rows; rhs += extra_rhs
        return solve(M, rhs)
    found = []; ntested = 0
    def dfs(labels, pos):
        nonlocal ntested
        lam = lam_of(labels)
        d0 = weyl_dim(G, posr, rho, lam)
        if d0 > B: return False
        if any(labels):
            ntested += 1
            d = irr_dim(al, G, par, lam, B)
            if d is not None:
                found.append((tuple(labels), d0, d))
        for p in range(pos, r0):
            l2 = list(labels); l2[p] += 1
            dfs(l2, p)
        return True
    dfs([0]*r0, 0)
    print(f"{name}: dim g = {B}; tested {ntested} g0-weights; irreps with dim <= {B}:")
    for f in sorted(found, key=lambda t: t[2]): print("   g0-labels", f[0], "dimL0", f[1], "dimL", f[2])
    sys.stdout.flush()
    return found, ntested

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "ab3":
        al, G, par = ab3()
        g0 = [[1,-1,0,0],[0,1,-1,0],[0,0,1,0],[0,0,0,1]]
        run("ab(3)", al, G, par, [list(map(Fr, g)) for g in g0], 40)
    elif which == "ag2":
        al, G, par = ag2()
        g0 = [[0,1,0],[0,-1,1],[2,0,0]]
        run("ag(2)", al, G, par, [list(map(Fr, g)) for g in g0], 31)
    elif which == "osp":
        a = Fr(sys.argv[2])
        al, G, par = osp_a(a)
        g0 = [[2,0,0],[0,2,0],[0,0,2]]
        run(f"osp_a(4|2), a={a}", al, G, par, [list(map(Fr, g)) for g in g0], 17)
    elif which == "psl":
        n = int(sys.argv[2])
        al, G, par = gl_mn(n, n)
        g0 = []
        for i in range(n-1):
            v = [Fr(0)]*(2*n); v[i] = Fr(1); v[i+1] = Fr(-1); g0.append(v)
        for j in range(n-1):
            v = [Fr(0)]*(2*n); v[n+j] = Fr(1); v[n+j+1] = Fr(-1); g0.append(v)
        rowsE = [[Fr(1)]*(2*n)]; norm = [[Fr(0)]*(2*n-1) + [Fr(1)]]
        run(f"psl({n}|{n})", al, G, par, g0, 4*n*n-2, extra_rows=rowsE+norm, extra_rhs=[0, 0])
