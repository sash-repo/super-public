"""The Lie superalgebras osp_a(4|2): structure, cohomology, deformations of irreducible modules.

Model: g_ev = sl(2)_1 + sl(2)_2 + sl(2)_3, g_od = V_1 (x) V_2 (x) V_3 with V_i = C^2, and
   [u, v] = sum_i s_i psi(u_j, v_j) psi(u_k, v_k) P_i(u_i, v_i),   P(u, v)w = psi(w, u)v + psi(w, v)u,
where psi is the symplectic form on C^2 and (s_1, s_2, s_3) = (1, a, -1-a).

Usage:  python3 ospa42.py structure | trivial [maxdeg] | cocycles | modules
All ranks are exact, over Q (python-flint if present) for the modules and the cocycles; for the
cohomology with trivial coefficients they are computed modulo two large primes.
"""
import itertools, sys, os
from fractions import Fraction as Fr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
from exactlin import rank, nullspace

PR = (2147483647, 2147483629)
psi = lambda u, v: u[0]*v[1] - u[1]*v[0]
E2 = [(1, 0), (0, 1)]
# basis of sl(2): e = E12, f = E21, h
SL = {'e': ((0, 1), (0, 0)), 'f': ((0, 0), (1, 0)), 'h': ((1, 0), (0, -1))}
def P(u, v):
    """matrix of w -> psi(w,u)v + psi(w,v)u in coordinates (e, f, h)"""
    cols = [[psi(w, u)*v[r] + psi(w, v)*u[r] for r in (0, 1)] for w in E2]
    m = [[cols[c][r] for c in (0, 1)] for r in (0, 1)]
    assert m[0][0] + m[1][1] == 0
    return {'e': m[0][1], 'f': m[1][0], 'h': m[0][0]}
EV = [(i, x) for i in range(3) for x in 'efh']
OD = [('o',) + s for s in itertools.product((0, 1), repeat=3)]
BAS = EV + OD
IDX = {b: n for n, b in enumerate(BAS)}
par = lambda b: int(b[0] == 'o')
def weight(b):
    if par(b): return tuple(1 - 2*s for s in b[1:])
    w = [0, 0, 0]; w[b[0]] = {'e': 2, 'f': -2, 'h': 0}[b[1]]
    return tuple(w)
def matmul(A, B): return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def bracket(x, y, s):
    """[x, y] as a dict over BAS"""
    px, py = par(x), par(y)
    if not px and not py:
        if x[0] != y[0]: return {}
        A, B = SL[x[1]], SL[y[1]]
        C = [[p - q for p, q in zip(r1, r2)] for r1, r2 in zip(matmul(A, B), matmul(B, A))]
        return {k: v for k, v in {(x[0], 'e'): C[0][1], (x[0], 'f'): C[1][0], (x[0], 'h'): C[0][0]}.items() if v}
    if not px and py:
        A = SL[x[1]]; i = x[0]; out = {}
        for r in (0, 1):
            c = A[r][y[1+i]]
            if c:
                t = list(y); t[1+i] = r; out[tuple(t)] = c
        return out
    if px and not py: return {k: -v for k, v in bracket(y, x, s).items()}
    u = [E2[q] for q in x[1:]]; v = [E2[q] for q in y[1:]]; out = {}
    for i in range(3):
        j, k = [q for q in range(3) if q != i]
        c = s[i]*psi(u[j], v[j])*psi(u[k], v[k])
        if c:
            for l, m in P(u[i], v[i]).items():
                if m: out[(i, l)] = out.get((i, l), 0) + c*m
    return {k: v for k, v in out.items() if v}
def lin(f, d, g):
    out = {}
    for k, v in d.items():
        for l, m in f(k).items(): out[l] = out.get(l, 0) + g*v*m
    return out
def add(*ds):
    out = {}
    for d in ds:
        for k, v in d.items(): out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}
def jacobi(s):
    for x, y, z in itertools.product(BAS, repeat=3):
        l = lin(lambda t: bracket(x, t, s), bracket(y, z, s), 1)
        r = add(lin(lambda t: bracket(t, z, s), bracket(x, y, s), 1), lin(lambda t: bracket(y, t, s), bracket(x, z, s), (-1)**(par(x)*par(y))))
        if add(l, {k: -v for k, v in r.items()}): return False
    return True
sig = lambda a: (1, a, -1 - a)

def structure():
    # the Jacobi identity is of degree <= 1 in a: two values prove it; we take five
    print('Jacobi identity, a = 1, 2, 3, 5/7, -7/3:', [jacobi(sig(a)) for a in (1, 2, 3, Fr(5, 7), Fr(-7, 3))])
    print('control, s = (1, 1, 1):', jacobi((1, 1, 1)))
    # Cartan matrix: even simple roots 2eps_1, 2eps_2; the odd one -eps_1-eps_2+eps_3
    for a in (1, 2, 3, Fr(5, 7)):
        s = sig(a); X = [(0, 'e'), ('o', 1, 1, 0), (1, 'e')]; Y = [(0, 'f'), ('o', 0, 0, 1), (1, 'f')]
        H = [bracket(x, y, s) for x, y in zip(X, Y)]
        M = [[sum(v*(bracket(k, X[j], s).get(X[j], 0)) for k, v in H[i].items()) for j in range(3)] for i in range(3)]
        off = all(not bracket(X[i], Y[j], s) for i in range(3) for j in range(3) if i != j)
        c = M[1][0]; M[1] = [Fr(q)/(-c) for q in M[1]]
        print('a =', a, 'Cartan matrix', [[str(q) for q in r] for r in M], '[X_i, Y_j] = 0 for i != j:', off)

# ---------------------------------------------------------------- trivial coefficients
# cochains: polynomials in xi_x (x even, odd variables) and t_u (u odd, even variables)
def d_gen(s):
    """d of the generators: d(b^*) = - sum_{x<=y} coefficient of b in [x, y] times the monomial"""
    D = {b: {} for b in BAS}
    for i, x in enumerate(BAS):
        for j, y in enumerate(BAS):
            if j < i: continue
            if i == j and not par(x): continue
            br = bracket(x, y, s)
            for b, c in br.items():
                if par(x) and par(y):      # 1/2 [X, X]
                    e = c if i != j else Fr(c)/2
                    m = mono([x, y])
                elif not par(x) and not par(y): e = c; m = mono([x, y])
                else: e = c; m = mono([x, y])
                D[b][m] = D[b].get(m, 0) + e
    return D
def mono(l):
    ev = tuple(sorted(IDX[x] for x in l if not par(x))); od = [0]*8
    for x in l:
        if par(x): od[IDX[x]-9] += 1
    return (ev, tuple(od))
def mul(p, q):
    out = {}
    for (e1, o1), c1 in p.items():
        for (e2, o2), c2 in q.items():
            if set(e1) & set(e2): continue
            sg = (-1)**sum(1 for x in e1 for y in e2 if x > y)
            m = (tuple(sorted(e1 + e2)), tuple(a+b for a, b in zip(o1, o2)))
            out[m] = out.get(m, 0) + sg*c1*c2
    return {k: v for k, v in out.items() if v}
def dmono(m, D):
    """the odd derivation d; the differential is fixed by F = dA + A^2 on the generic element"""
    e, o = m; out = {}
    for n, i in enumerate(e):
        left = {(e[:n], (0,)*8): (-1)**n}; right = {(e[n+1:], o): 1}
        for k, v in mul(mul(left, D[BAS[i]]), right).items(): out[k] = out.get(k, 0) + v
    for j in range(8):
        if o[j]:
            oo = list(o); oo[j] -= 1
            left = {(e, (0,)*8): (-1)**len(e)*o[j]}
            for k, v in mul(mul(left, D[OD[j]]), {((), tuple(oo)): 1}).items(): out[k] = out.get(k, 0) + v
    return {k: v for k, v in out.items() if v}
def dd(p, D):
    out = {}
    for m, c in p.items():
        for k, v in dmono(m, D).items(): out[k] = out.get(k, 0) + c*v
    return {k: v for k, v in out.items() if v}
def signed(D):
    """choose the relative signs of the three kinds of terms so that d^2 = 0"""
    for e1, e2, e3 in itertools.product((1, -1), repeat=3):
        S = {}
        for b in BAS:
            S[b] = {}
            for m, c in D[b].items():
                S[b][m] = c*({2: e1, 1: e2, 0: e3}[len(m[0])])
        if e1 == -1 and all(not dd(dd({mono([b]): 1}, S), S) for b in BAS): return S
    raise SystemExit('no signs')
def comps(n, k):
    if k == 1: yield (n,); return
    for i in range(n+1):
        for r in comps(n-i, k-1): yield (i,) + r
def basis0(n):
    out = []
    W = [weight(b) for b in BAS]
    for r in range(0, min(n, 9)+1):
        od = list(comps(n-r, 8)); ow = {}
        for o in od:
            w = tuple(sum(o[j]*W[9+j][t] for j in range(8)) for t in range(3)); ow.setdefault(w, []).append(o)
        for e in itertools.combinations(range(9), r):
            w = tuple(-sum(W[i][t] for i in e) for t in range(3))
            out += [(e, o) for o in ow.get(w, [])]
    return out
def sprank(rows, p):
    """rank mod p of sparse rows (dicts)"""
    piv = {}; r = 0
    for row in rows:
        row = {k: v % p for k, v in row.items() if v % p}
        while row:
            k = min(row)
            if k not in piv:
                iv = pow(row[k], p-2, p); piv[k] = {q: v*iv % p for q, v in row.items()}; r += 1; break
            c = row[k]
            for q, v in piv[k].items():
                t = (row.get(q, 0) - c*v) % p
                if t: row[q] = t
                else: row.pop(q, None)
    return r
def trivial(maxdeg):
    for a in (1, 2, 3, Fr(5, 7), Fr(123457, 8191)):
        D = signed(d_gen(sig(a))); res = []
        for p in PR:
            rk = [0]; dim = []
            for n in range(maxdeg + 1):
                B = basis0(n); dim.append(len(B)); ix = {}
                rows = []
                for m in B:
                    rows.append({ix.setdefault(k, len(ix)): (Fr(v).numerator*pow(Fr(v).denominator, p-2, p)) % p for k, v in dmono(m, D).items()})
                rk.append(sprank(rows, p))
            res.append([dim[n] - rk[n+1] - rk[n] for n in range(maxdeg + 1)])
        print('a =', a, 'dim H^k, k = 0..%d:' % maxdeg, res[0], 'same mod the second prime:', res[0] == res[1], 'weight-0 cochains:', dim, flush=True)

def Qform(i, D):
    """Chern--Simons cochain tr(A dA + 2/3 A^3) of the i-th sl(2)"""
    g = {x: {mono([(i, x)]): 1} for x in 'efh'}
    A = [[g['h'], g['e']], [g['f'], {k: -v for k, v in g['h'].items()}]]
    dA = [[dd(q, D) for q in r] for r in A]
    def mm(X, Y): return [[add(*[mul(X[r][k], Y[k][c]) for k in (0, 1)]) for c in (0, 1)] for r in (0, 1)]
    def tr(X): return add(X[0][0], X[1][1])
    A2 = mm(A, A); F = [[add(dA[r][c], A2[r][c]) for c in (0, 1)] for r in (0, 1)]
    return add(tr(mm(A, dA)), {k: Fr(2, 3)*v for k, v in tr(mm(A2, A)).items()}), tr(mm(F, F)), F
def cocycles():
    for a in (1, 2, 3, Fr(5, 7), Fr(-7, 3)):
        s = sig(a); D = signed(d_gen(s)); Q = [Qform(i, D) for i in range(3)]
        relF = all(all(not m[0] for m in q) for i in range(3) for r in Q[i][2] for q in r)
        ok = all(not add(dd(Q[i][0], D), {k: -v for k, v in Q[i][1].items()}) for i in range(3))
        base = {k: Fr(v)/s[0]**2 for k, v in Q[0][1].items()}
        prop = all({k: Fr(v)/s[i]**2 for k, v in Q[i][1].items()} == base for i in range(3))
        z = all(not dd(add({k: s[j]**2*v for k, v in Q[i][0].items()}, {k: -s[i]**2*v for k, v in Q[j][0].items()}), D) for i, j in ((0, 1), (0, 2), (1, 2)))
        print('a =', a, 'F_i has no even factors:', relF, '; dQ_i = tr F_i^2:', ok, '; tr F_i^2 = s_i^2 Delta:', prop, 'Delta has', len(base), 'terms; s_j^2 Q_i - s_i^2 Q_j closed:', z, flush=True)
    print('Delta =', {k[1]: str(v) for k, v in base.items()})

# ---------------------------------------------------------------- modules
def adjoint(a):
    s = sig(a); n = len(BAS); R = {}
    for x in BAS:
        M = [[0]*n for _ in range(n)]
        for j, y in enumerate(BAS):
            for k, v in bracket(x, y, s).items(): M[IDX[k]][j] = v
        R[x] = M
    return R, [par(b) for b in BAS], [weight(b) for b in BAS]
def small(a):
    """(V_1 (x) V_a (x) 1) + Pi(1 (x) V_{a-1} (x) V_1), V_n = homogeneous polynomials of degree n"""
    B = [(0, i, k, 0) for i in (0, 1) for k in range(a+1)] + [(1, 0, k, j) for k in range(a) for j in (0, 1)]
    ix = {b: n for n, b in enumerate(B)}; n = len(B)
    # monomial k of V_m: x^(m-k) y^k; e_0 = x, e_1 = y
    def ev(i, l, b):
        p, i1, k, j = b; m = a - p; A = SL[l]
        if i == 0:
            if p: return {}
            return {(0, r, k, 0): A[r][i1] for r in (0, 1) if A[r][i1]}
        if i == 2:
            if not p: return {}
            return {(1, 0, k, r): A[r][j] for r in (0, 1) if A[r][j]}
        if l == 'h': return {b: m - 2*k} if m != 2*k else {}
        if l == 'e': return {(p, i1, k-1, j): k} if k else {}      # x d/dy
        return {(p, i1, k+1, j): m - k} if k < m else {}           # y d/dx
    def od(u, b):
        p, i1, k, j = b; out = {}
        if p == 0:
            c = psi(E2[u[0]], E2[i1])
            if not c: return {}
            # psi(u_2, .) contraction of the polynomial: x -> psi(u,x), y -> psi(u,y)
            if u[1] == 1 and k < a: return {(1, 0, k, u[2]): c*(a-k)*psi(E2[1], E2[0])}
            if u[1] == 0 and k > 0: return {(1, 0, k-1, u[2]): c*k*psi(E2[0], E2[1])}
            return {}
        c = psi(E2[u[2]], E2[j])
        return {(0, u[0], k + u[1], 0): c} if c else {}
    R = {}
    for x in BAS:
        M = [[0]*n for _ in range(n)]
        for q, b in enumerate(B):
            for k, v in (od(x[1:], b) if par(x) else ev(x[0], x[1], b)).items(): M[ix[k]][q] += v
        R[x] = M
    wt = [((1-2*i1) if not p else 0, (a-p) - 2*k, (1-2*j) if p else 0) for p, i1, k, j in B]
    return R, [b[0] for b in B], wt
def scom(A, B, pa, pb):
    X, Y = matmul(A, B), matmul(B, A); e = -(-1)**(pa*pb)
    return [[p + e*q for p, q in zip(r1, r2)] for r1, r2 in zip(X, Y)]
def fit(R):
    """which s does the representation belong to?"""
    n = len(R[BAS[0]]); rows = []; rhs = []
    for x in OD:
        for y in OD:
            L = scom(R[x], R[y], 1, 1); parts = []
            for i in range(3):
                s = [0, 0, 0]; s[i] = 1; T = [[0]*n for _ in range(n)]
                for k, v in bracket(x, y, s).items():
                    for r in range(n):
                        for c in range(n): T[r][c] += v*R[k][r][c]
                parts.append(T)
            for r in range(n):
                for c in range(n):
                    t = [parts[i][r][c] for i in range(3)] + [-L[r][c]]
                    if any(t): rows.append(t)
    ns = nullspace(rows); assert len(ns) == 1, ns
    v = ns[0]; return tuple(q/v[3] for q in v[:3])
def isrep(R, s):
    for x in BAS:
        for y in BAS:
            L = scom(R[x], R[y], par(x), par(y)); n = len(L); T = [[0]*n for _ in range(n)]
            for k, v in bracket(x, y, s).items():
                for r in range(n):
                    for c in range(n): T[r][c] += v*R[k][r][c]
            if T != L: return False
    return True
def H1(R, pv, wt, s):
    """sdim H^1(g; End V) = (parity-preserving | parity-reversing), by weight-0 cochains; dim End_g V too"""
    n = len(pv); out = []; cent = []
    sub = lambda u, v: tuple(p-q for p, q in zip(u, v)); plus = lambda u, v: tuple(p+q for p, q in zip(u, v))
    for pc in (0, 1):
        var = {}
        for x in BAS:
            for i in range(n):
                for j in range(n):
                    if (pv[i]+pv[j]+par(x)+pc) % 2 == 0 and sub(wt[i], wt[j]) == weight(x): var[(x, i, j)] = len(var)
        rows = []
        for a1, x in enumerate(BAS):
            for y in BAS[a1:]:
                eq = {}
                def put(r, c, v, co):
                    if co: eq.setdefault((r, c), {}); eq[(r, c)][v] = eq[(r, c)].get(v, 0) + co
                for k, v in bracket(x, y, s).items():
                    for (z, i, j), q in var.items():
                        if z == k: put(i, j, q, v)
                for (A, B, sg) in ((x, y, -(-1)**(par(x)*pc)), (y, x, (-1)**(par(y)*(par(x)+pc)))):
                    pB = (par(B)+pc) % 2; e = -(-1)**(par(A)*pB)     # sg * (A c(B) + e c(B) A)
                    for (z, i, j), q in var.items():
                        if z != B: continue
                        for r in range(n):
                            if R[A][r][i]: put(r, j, q, sg*R[A][r][i])
                        for c in range(n):
                            if R[A][j][c]: put(i, c, q, sg*e*R[A][j][c])
                rows += [r for r in eq.values() if any(r.values())]
        mat = [[Fr(r.get(q, 0)) for q in range(len(var))] for r in rows]
        Z = len(var) - rank(mat)
        # coboundaries: T of weight 0 and parity pc modulo the commutant
        tv = [(i, j) for i in range(n) for j in range(n) if wt[i] == wt[j] and (pv[i]+pv[j]+pc) % 2 == 0]
        eqs = []
        for x in BAS:
            e = {}
            for q, (i, j) in enumerate(tv):
                for r in range(n):
                    if R[x][r][i]: e.setdefault((r, j), {}); e[(r, j)][q] = e[(r, j)].get(q, 0) + R[x][r][i]
                for c in range(n):
                    if R[x][j][c]: e.setdefault((i, c), {}); e[(i, c)][q] = e[(i, c)].get(q, 0) - (-1)**(par(x)*pc)*R[x][j][c]
            eqs += list(e.values())
        rk = rank([[Fr(r.get(q, 0)) for q in range(len(tv))] for r in eqs]) if tv and eqs else 0
        out.append(Z - rk); cent.append(len(tv) - rk)
    return tuple(out), tuple(cent)
def modules():
    for a in (1, 2, 3, 4):
        R, pv, wt = small(a); s = fit(R)
        print('a = %d: module of superdimension (%d|%d), s = %s,' % (a, pv.count(0), pv.count(1), [str(q) for q in s]), 'a representation:', isrep(R, s), end=' ', flush=True)
        h, c = H1(R, pv, wt, s)
        print('End_g V = (%d|%d), sdim H^1(g; End V) = (%d|%d)' % (c + h), flush=True)
    for a in (1, 2, 3, Fr(5, 7)):
        R, pv, wt = adjoint(a); h, c = H1(R, pv, wt, sig(a))
        print('a = %s: the adjoint module, End_g V = (%d|%d), sdim H^1(g; End V) = (%d|%d)' % ((a,) + c + h), flush=True)
if __name__ == '__main__':
    k = sys.argv[1]
    if k == 'trivial': trivial(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else: {'structure': structure, 'cocycles': cocycles, 'modules': modules}[k]()
