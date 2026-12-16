"""The form str(ad h ad h) of ab(3) on the parts sl(3), sl(2|1) and on the rest of the roots; the Y^3 sums."""
from fractions import Fraction as F
import random
random.seed(1)
def evod(roots,h):
    return sum((1 if not p else -1)*sum(a*b for a,b in zip(g,h))**2 for g,p in roots)
from killing import ab
n=0
for _ in range(200):
    y,z=F(random.randint(-9,9),3),F(random.randint(-9,9),2)
    h=(y,y,y,z); form=3*y*y-z*z/3
    c=[(g,p) for g,p in ab if g[0]==g[1]==g[2]]
    rest=[(g,p) for g,p in ab if not (g[0]==g[1]==g[2]) and not (p==0 and g[3]==0 and sum(g[:3])==0)]
    assert len(c)==6 and len(rest)==24
    assert evod(c,h)==-3*form and evod(rest,h)==9*form; n+=1
    a,b=F(random.randint(-9,9)),F(random.randint(-9,9)); h=(a,b,-a-b,F(0))
    s=[(g,p) for g,p in ab if p==0 and g[3]==0 and sum(g[:3])==0]
    assert evod(s,h)==6*(a*a+b*b+(a+b)**2) and evod(rest,h)==0
print("cases",n,"c: -3(h,h), rest 9(h,h); s: 6(h,h), rest 0")
print("anomaly quarks",3*(2*F(1,3)**3-F(4,3)**3-F(-2,3)**3),"leptons",2*F(-1)**3-F(-2)**3)
