"""osp_a(4|2) for every a.  The engine runs over the field Q(a) for every g0-weight lam != 0 with
dim L0(lam) <= 17 and records all pivots.  Outside the finite set of values of a where a pivot
has a zero or a pole, the computation specializes verbatim, so dim L(lam) is the generic one.
At each value of this set, the computation is repeated over Q."""
import itertools, sympy
from fractions import Fraction as Fr
from sympy import QQ, symbols, factor_list, Poly
import hwdim_field as H
from hwdim import irr_dim
from algs import osp_a

A = symbols('a'); K = QQ.frac_field(A)
H.ZERO = K.zero; H.ONE = K.one
a = K.gens[0]
G = [[-(K.one+a), K.zero, K.zero], [K.zero, K.one, K.zero], [K.zero, K.zero, a]]
al = [[K(1), K(-1), K(-1)], [K(0), K(2), K(0)], [K(0), K(0), K(2)]]
weights = [b for b in itertools.product(range(17), repeat=3)
           if (b[0]+1)*(b[1]+1)*(b[2]+1) <= 17 and b != (0, 0, 0)]
gen, factors = {}, set()
for b in weights:
    H.PIVOTS.clear()
    gen[b] = H.irr_dim(al, G, [1, 0, 0], [K(x) for x in b], 17)
    for p in H.PIVOTS:
        for poly in sympy.fraction(sympy.together(K.to_sympy(p))):
            for f, _ in factor_list(poly, A)[1]: factors.add(sympy.expand(f))
print("weights tested:", len(gen))
print("generic a, modules of dim <= 17:", {b: d for b, d in gen.items() if d is not None})
assert all(Poly(f, A).degree() == 1 for f in factors)
special = sorted({Fr(int(r.p), int(r.q)) for f in factors for r in sympy.roots(f, A)} - {Fr(0), Fr(-1)})
print("special values of a:", len(special))
def j(a): return (a*a+a+1)**3/(a*a*(a+1)**2)
small = {}
for v in special:
    sal, sG, par = osp_a(v)
    for b in weights:
        d = irr_dim(sal, sG, par, [Fr(x) for x in b], 17)
        if d is not None and b != (2, 0, 0): small.setdefault(j(v), []).append((str(v), b, d))
for jj in sorted(small):
    print("j =", jj, " modules of dim <= 17 other than the adjoint (a, labels, dim):")
    for t in small[jj]: print("    ", t)
print("j(1), j(2), j(3) =", *[j(Fr(i)) for i in (1, 2, 3)])
