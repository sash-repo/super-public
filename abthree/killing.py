"""Exact check (Fractions) of the supertrace form of the adjoint module of ab(3), ag(2), osp_a(4|2)
on the maximal toral subalgebra, from the root systems alone, and of its restriction to
sl(3), sl(2), Y inside ab(3).  str(ad h ad h') = sum_{gamma} (-1)^{p(gamma)} gamma(h) gamma(h')."""
from fractions import Fraction as F
from itertools import product, combinations

def form_matrix(roots, n):
    """K[i][j] = sum over roots (-1)^p g_i g_j  (coordinates of gamma as functions on h)"""
    K = [[F(0)]*n for _ in range(n)]
    for g, p in roots:
        s = -1 if p else 1
        for i in range(n):
            for j in range(n):
                K[i][j] += s*g[i]*g[j]
    return K

def e(n, *pairs):
    v = [F(0)]*n
    for i, c in pairs:
        v[i] += F(c)
    return tuple(v)

# ab(3): coordinates eps1, eps2, eps3, delta;  form diag(1,1,1,-3)
ab = []
for i in range(3):
    for s in (1, -1):
        ab.append((e(4, (i, s)), 0))
for i, j in combinations(range(3), 2):
    for s, t in product((1, -1), repeat=2):
        ab.append((e(4, (i, s), (j, t)), 0))
for s in (1, -1):
    ab.append((e(4, (3, s)), 0))
for ss in product((1, -1), repeat=4):
    ab.append((tuple(F(s, 2) for s in ss), 1))
ev = sum(1 for _, p in ab if not p); od = len(ab)-ev
print("ab(3): even roots", ev, "odd roots", od, "sdim", (ev+4, od))
K = form_matrix(ab, 4)
print("ab(3) sum (-1)^p gamma x gamma =", [[str(x) for x in r] for r in K])
# (x,y) on h* is diag(1,1,1,-3); on h (dual coordinates gamma_i(h)) it is diag(1,1,1,-1/3)
d = [F(1), F(1), F(1), F(-1, 3)]
print("ratio str(ad ad)/(form) on h:", [str(K[i][i]/d[i]) for i in range(4)],
      "off-diagonal zero:", all(K[i][j] == 0 for i in range(4) for j in range(4) if i != j))

def ev_on(h, roots):
    tot = {0: F(0), 1: F(0)}
    for g, p in roots:
        v = sum(a*b for a, b in zip(g, h))
        tot[p] += v*v
    return tot
for name, h in [("h=eps1-eps2 coroot in sl(3)", (1, -1, 0, 0)), ("2T3 in sl(2)", (0, 0, 0, 2)),
                ("Y", (F(2, 3),)*3+(0,))]:
    t = ev_on([F(x) for x in h], ab)
    n = sum(a*a*b for a, b in zip([F(x) for x in h], d))
    print(name, "even", t[0], "odd", t[1], "str", t[0]-t[1], "(h,h)", n, "ratio", (t[0]-t[1])/n)
print("sl(3) alone: tr(ad h ad h) on the coroot =",
      sum((F(g[0]-g[1]))**2 for g in [e(3, (i, 1), (j, -1)) for i in range(3) for j in range(3) if i != j]))

# ag(2): short roots eps1,eps2,eps3 with sum 0, long eps_i-eps_j, +-2delta; odd +-delta, +-eps_i+-delta
# realize eps_i in the plane by coordinates (a,b) on the basis eps1,eps2: eps3=-eps1-eps2
eps = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(-1))]
ag = []
for i in range(3):
    for s in (1, -1):
        ag.append(((s*eps[i][0], s*eps[i][1], F(0)), 0))
        for t in (1, -1):
            ag.append(((s*eps[i][0], s*eps[i][1], F(t)), 1))
for i in range(3):
    for j in range(3):
        if i != j:
            ag.append(((eps[i][0]-eps[j][0], eps[i][1]-eps[j][1], F(0)), 0))
for s in (1, -1):
    ag.append(((F(0), F(0), F(2*s)), 0)); ag.append(((F(0), F(0), F(s)), 1))
ev = sum(1 for _, p in ag if not p); od = len(ag)-ev
print("ag(2): sdim", (ev+3, od))
K = form_matrix(ag, 3)
print("ag(2) K =", [[str(x) for x in r] for r in K])
# on the short coroot sl(2) and long coroot sl(2) of g(2)
# long root eps1-eps2, coroot h with (eps1,eps2)(h) = (1,-1) : long^vee
def q(h): return sum(K[i][j]*h[i]*h[j] for i in range(3) for j in range(3))
print("ag(2): str on the coroot of the long root of g(2):", q([F(1), F(-1), F(0)]),
      "=> Casimir in the normalization (long,long)=2:", q([F(1), F(-1), F(0)])/2)
print("   on 2*coroot..., delta-sl(2), h with delta(h)=1:", q([F(0), F(0), F(1)]))
print("g(2) alone:", sum((-1)**0*(g[0]-g[1])**2 for g, p in ag if p == 0 and g[2] == 0))

# osp_a(4|2): even +-2e1,+-2e2,+-2e3, odd +-e1+-e2+-e3
osp = []
for i in range(3):
    for s in (1, -1):
        osp.append((e(3, (i, 2*s)), 0))
for ss in product((1, -1), repeat=3):
    osp.append((tuple(F(s) for s in ss), 1))
print("osp_a(4|2) K =", [[str(x) for x in r] for r in form_matrix(osp, 3)])

# psl(n|n): roots e_i-e_j, d_i-d_j even, +-(e_i-d_j) odd
for n in range(2, 8):
    r = []
    for i in range(2*n):
        for j in range(2*n):
            if i != j:
                r.append((e(2*n, (i, 1), (j, -1)), 1 if (i < n) != (j < n) else 0))
    K = form_matrix(r, 2*n)
    # restrict to str h = 0: basis of {h: sum_{i<n} h_i = sum_{i>=n} h_i}
    basis = [e(2*n, (i, 1), (i+1, -1)) for i in range(n-1)] + \
            [e(2*n, (i, 1), (i+1, -1)) for i in range(n, 2*n-1)] + [e(2*n, (0, 1), (n, 1))]
    z = all(sum(K[i][j]*u[i]*v[j] for i in range(2*n) for j in range(2*n)) == 0
            for u in basis for v in basis)
    print("psl(%d|%d): Killing form zero on h:" % (n, n), z)

# content factor  11/3 - 2/3 n_f - 1/6 n_s
for name, nf, ns in [("pure", 0, 0), ("N=1", 1, 0), ("N=2 (Konstein-Fradkin content)", 2, 2), ("N=4", 4, 6)]:
    f = F(11, 3)-F(2, 3)*nf-F(1, 6)*ns
    print(name, "factor", f, " b(ab(3)) = 3*factor =", 3*f)

# one generation of quarks, physical statistics, standard su(3), su(2) indices, no scalars
b3 = F(11) - F(2, 3)*(F(1, 2)*4)      # 4 Weyl triplets (doublet 2, two singlets)
b2 = F(22, 3) - F(2, 3)*(F(1, 2)*3)   # 3 Weyl doublets
print("quarks only, physical statistics: b3 =", b3, " b2 =", b2)
for ng in range(1, 10):
    print(ng, 11-F(2, 3)*F(1, 2)*4*ng, end="; ")
print()
