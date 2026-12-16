"""Numerical checks of the steps of the proofs in Section 5 of the text.
Usage: python proofcheck.py [exc|osp|psl|psq]"""
import sys, itertools
from fractions import Fraction as Fr
from math import comb
from hwdim import irr_dim
from algs import ab3, ag2, osp_a, gl_mn
import psq as PSQ

def casimir(form, rho, lam):
    return sum(form[i][k]*lam[i]*(lam[k]+2*rho[k]) for i in range(len(lam)) for k in range(len(lam)))

def exc():
    h = Fr(1, 2)
    I3 = [[Fr(int(i == k)) for k in range(3)] for i in range(3)]; r7 = [5*h, 3*h, h]
    o7 = {1: (0, 0, 0), 7: (1, 0, 0), 8: (h, h, h), 21: (1, 1, 0), 35: (1, 1, 1), 48: (3*h, h, h)}
    print("o(7), Casimir eigenvalues:", {d: str(casimir(I3, r7, w)) for d, w in o7.items()})
    # g(2): simple roots s (short), l (long), (s,s)=2, (l,l)=6, (s,l)=-3; rho = 5s+3l
    g2f = [[2, -3], [-3, 6]]
    g2 = {1: (0, 0), 7: (2, 1), 14: (3, 2), 27: (4, 2)}
    print("g(2), Casimir eigenvalues:", {d: casimir(g2f, (5, 3), w) for d, w in g2.items()})
    def depth(dim):
        r = {}
        for k, d in dim.items(): r[k[0]] = r.get(k[0], 0) + d
        return [r[i] for i in sorted(r)]
    al, G, par = ab3()
    for b in (2, 4, 5):
        d, ch = irr_dim(al, G, par, [0, 0, 0, Fr(b, 2)], 600, True); print("ab(3), M trivial, b =", b, "dim", d, depth(ch))
    al, G, par = ag2()
    for b in (2, 3, 4, 5):
        d, ch = irr_dim(al, G, par, [Fr(b), 0, 0], 600, True); print("ag(2), M trivial, b =", b, "dim", d, depth(ch))

def osp():
    n = 0
    for p, q, s in itertools.product(range(1, 5), range(1, 5), (1, -1)):
        a = Fr(s*p, q)
        if a == -1: continue
        al, G, par = osp_a(a)
        assert irr_dim(al, G, par, [Fr(1), Fr(p-1), Fr(q-1)], 400) == 4*p*q + 2*s; n += 1
    print("b = 1: dim = 4pq+2 for a = p/q, 4pq-2 for a = -p/q; cases", n)
    vals = sorted({Fr(s*p, q) for p in range(1, 10) for q in range(1, 10) for s in (1, -1)} - {Fr(-1)})
    out = []; n = 0
    for a in vals:
        al, G, par = osp_a(a)
        for b, p, q in itertools.product(range(2, 5), range(1, 6), range(1, 6)):
            if (b+1)*p*q > 17 or (b, p, q) == (2, 1, 1): continue
            n += 1; d = irr_dim(al, G, par, [Fr(b), Fr(p-1), Fr(q-1)], 17)
            if d is not None: out.append((str(a), b, (p, q), d))
    print("b >= 2, other than the adjoint: cases", n, "; dim <= 17 only for (a, b, (p,q), dim):", out)

def psl(n, m, B):
    al, G, par = gl_mn(n, n)
    seqs = [t for t in itertools.product(range(m, -m-1, -1), repeat=n) if all(t[i] >= t[i+1] for i in range(n-1))]
    cnt = 0; res = []
    for u in seqs:
        if u[-1] != 0: continue
        for v in seqs:
            if sum(u)+sum(v) or not any(u+v): continue
            cnt += 1; r = irr_dim(al, G, par, [Fr(x) for x in u+v], B, True)
            if r is None: continue
            lev = {}
            for k, x in r[1].items(): lev[k[n-1]] = lev.get(k[n-1], 0)+x
            lev = [lev[i] for i in sorted(lev)]; D = len(lev)-1
            assert D >= 2 and all(x >= comb(n, (sum(u)-d) % n)**2 for d, x in enumerate(lev))
            res.append((r[0], u, v, lev))
    print(f"psl({n}|{n}): {cnt} integral weights; D >= 2 and the bound by the n-ality hold; modules of dim <= {B}:", sorted(res))

def psq(n, m, B):
    least = {}
    cnt = 0
    for c in itertools.product(range(m+1), repeat=n-1):
        if not any(c): continue
        lam = [Fr(sum(c[i:])) for i in range(n-1)]+[Fr(0)]; k = int(sum(lam)) % n; s = sum(lam)/n
        d = PSQ.run(n, [x-s for x in lam], B); cnt += 1
        if d is not None: least[k] = min(d, least.get(k, B))
    print(f"psq({n}): {cnt} weights; least dimension for each n-ality:", {k: least.get(k, f"> {B}") for k in range(n)})

if __name__ == "__main__":
    w = sys.argv[1:] or ["exc", "osp", "psl", "psq"]
    if "exc" in w: exc()
    if "osp" in w: osp()
    if "psl" in w: psl(2, 3, 60); psl(3, 2, 200); psl(4, 1, 250)
    if "psq" in w: psq(3, 4, 200); psq(4, 2, 200)
