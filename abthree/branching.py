"""Branching of the adjoint of ab(3) (= F(4)) under sl(3)+sl(2|1) (centralizer of sl(3)).
Coordinates eps1,eps2,eps3,delta; (eps_i,eps_j)=delta_ij, (delta,delta)=-3."""
from fractions import Fraction as Fr
from itertools import product
from collections import Counter
h = Fr(1, 2)
even = [(0, 0, 0, s) for s in (1, -1)]
for i in range(3):
    for s in (1, -1):
        v = [0, 0, 0, 0]; v[i] = s; even.append(tuple(v))
for i in range(3):
    for j in range(i+1, 3):
        for s, t in product((1, -1), repeat=2):
            v = [0, 0, 0, 0]; v[i] = s; v[j] = t; even.append(tuple(v))
odd = [tuple(h*x for x in (a, b, c, d)) for a, b, c, d in product((1, -1), repeat=4)]
zero = [(0, 0, 0, 0)]*4
print("sdim ab(3) =", (len(even)+4, len(odd)))
ip = lambda u, v: u[0]*v[0]+u[1]*v[1]+u[2]*v[2]-3*u[3]*v[3]
u = (1, 1, 1, 0); dl = (0, 0, 0, 1)
def sl3class(w):   # eps-part modulo u, as a weight of sl(3): c_i - mean
    m = Fr(w[0]+w[1]+w[2], 3)
    return tuple(Fr(w[i]) - m for i in range(3))
def Y(w): return Fr(2, 3)*ip(w, u)           # odd roots of sl(2|1) get Y=+-1
def T3(w): return Fr(ip(w, dl), -3)          # delta-coefficient: sl(2) root delta has T3 = 1
cls = Counter()
for par, lst in (("even", even + zero), ("odd", odd)):
    for w in lst:
        c = sl3class(w)
        kind = "1" if c == (0, 0, 0) else ("8" if sorted(c) in ([-1, 0, 1],) else None)
        if kind is None:
            kind = "3" if sorted(c) == [Fr(-1, 3), Fr(-1, 3), Fr(2, 3)] else "3bar"
        cls[(kind, par, T3(w), Y(w))] += 1
for key in sorted(cls, key=lambda t: (t[0], t[1], t[3], t[2])): print(key, cls[key])
# electric charge Q = T3 + Y/2 for the 3bar block
print("3bar block charges Q=T3+Y/2:", sorted({(k[1], k[2], k[3], k[2]+k[3]/2) for k in cls if k[0] == "3bar"}, key=lambda t: t[3]))
