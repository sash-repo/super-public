"""Weyl dimension formula for the fundamental modules of e8 (simply laced: dim = prod_{a>0} (lam+rho,a)/(rho,a))."""
from fractions import Fraction as F
import itertools
# Bourbaki e8 Cartan matrix, simple roots as vectors in R^8
s=F(1,2)
simple=[[s,-s,-s,-s,-s,-s,-s,s],[1,1,0,0,0,0,0,0],[-1,1,0,0,0,0,0,0],[0,-1,1,0,0,0,0,0],
        [0,0,-1,1,0,0,0,0],[0,0,0,-1,1,0,0,0],[0,0,0,0,-1,1,0,0],[0,0,0,0,0,-1,1,0]]
ip=lambda u,v: sum(F(a)*F(b) for a,b in zip(u,v))
roots=set()
for i,j in itertools.combinations(range(8),2):
    for a,b in itertools.product((1,-1),repeat=2):
        v=[0]*8; v[i]=a; v[j]=b; roots.add(tuple(F(x) for x in v))
for signs in itertools.product((1,-1),repeat=8):
    if signs.count(-1)%2==0: roots.add(tuple(F(x)*s for x in signs))
assert len(roots)==240
# positive: those with positive inner product with a generic regular element in the dominant chamber
# fundamental weights: dual basis to simple roots (simply laced, coroot=root)
import sympy
M=sympy.Matrix([[ip(a,b) for b in simple] for a in simple])
Minv=M.inv()
fund=[[sum(Minv[i,k]*simple[k][c] for k in range(8)) for c in range(8)] for i in range(8)]
rho=[sum(f[c] for f in fund) for c in range(8)]
pos=[r for r in roots if ip(r,rho)>0]; assert len(pos)==120
for i,w in enumerate(fund):
    num=1;den=1
    for a in pos:
        num*=ip([w[c]+rho[c] for c in range(8)],a); den*=ip(rho,a)
    print(i+1, num/den)
