"""Shapovalov's Theorem 4 (Math. USSR-Sb. 35:4 (1979), 541-554): for k>=2,
dim V^k = 2q + 2(-1)^k, q = 2^{n-1}(C(n+k-2,n-1) - 2 sum_{i=2}^k (-1)^i C(n+k-i-1,n-1)).
Check: q = 2^{n-1} S_k with S_k = sum_{j=0}^{k-1} (-1)^{k-1-j} C(n-2+j,n-2) >= n-2,
hence dim V^k >= 2^n (n-2) - 2 > 2^n - 2 = dim H(n) for n>=4, k>=2."""
from math import comb
cases = 0
for n in range(4, 41):
    for k in range(2, 41):
        q = 2**(n-1)*(comb(n+k-2, n-1) - 2*sum((-1)**i*comb(n+k-i-1, n-1) for i in range(2, k+1)))
        S = sum((-1)**(k-1-j)*comb(n-2+j, n-2) for j in range(k))
        assert q == 2**(n-1)*S and S >= n-2
        d = 2*q + 2*(-1)**k
        assert d >= 2**n*(n-2) - 2 > 2**n - 2
        cases += 1
print("cases checked:", cases)
for n in (4, 5, 6, 7):
    print(n, [2*2**(n-1)*sum((-1)**(k-1-j)*comb(n-2+j, n-2) for j in range(k)) + 2*(-1)**k for k in range(2, 6)])
