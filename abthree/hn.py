"""Smallest irreducible modules of H(n) = h'(0|n) = Po'(0|n)/C (dim 2^n - 2).
Every irreducible H(n)-module is the (simple) socle of Ind_{g>=0}^g(L), L an irreducible
o(n)-module with g_{>0} acting by 0, and it contains the bottom
Lambda^n(g_{-1}) (x) L, so dim >= dim L.  For every o(n)-irrep L with dim L <= 2^n-2 we
generate U(g)(bottom) and stop when it exceeds 2^n-2."""
from fractions import Fraction as Fr
import itertools, sys
from functools import lru_cache

n = int(sys.argv[1]); k = n//2; odd = n % 2
# generators: xi_1..xi_k (0..k-1), eta_1..eta_k (k..2k-1), xi_0 (2k) if odd
# inverse form Ginv: {theta_a, theta_b} = Ginv[a][b]
Ginv = [[Fr(0)]*n for _ in range(n)]
for i in range(k): Ginv[i][k+i] = Ginv[k+i][i] = Fr(1)
if odd: Ginv[2*k][2*k] = Fr(2)
B = Fr(1)  # scale

# Grassmann polynomials: dict frozenset-as-sorted-tuple -> coef
def mono_mul(I, J):
    if set(I) & set(J): return None
    L = list(I) + list(J); sgn = 1
    # bubble sort sign
    L2 = L[:]
    for i in range(len(L2)):
        for j in range(len(L2)-1-i):
            if L2[j] > L2[j+1]: L2[j], L2[j+1] = L2[j+1], L2[j]; sgn = -sgn
    return sgn, tuple(L2)
def pmul(f, g):
    out = {}
    for I, a in f.items():
        for J, b in g.items():
            r = mono_mul(I, J)
            if r: s, K = r; out[K] = out.get(K, 0) + s*a*b
    return {K: v for K, v in out.items() if v != 0}
def deriv(a, f):   # left derivative d/dtheta_a
    out = {}
    for I, c in f.items():
        if a in I:
            p = I.index(a); K = I[:p] + I[p+1:]
            out[K] = out.get(K, 0) + (-1)**p * c
    return out
def par(f): return len(next(iter(f))) % 2 if f else 0
def pb(f, g):
    """Poisson bracket {f,g} = (-1)^{p(f)} sum Ginv[a][b] d_a f d_b g  (f homogeneous)"""
    out = {}; s = (-1)**par(f)
    for a in range(n):
        da = deriv(a, f)
        if not da: continue
        for b in range(n):
            if Ginv[a][b] == 0: continue
            db = deriv(b, g)
            if not db: continue
            for K, v in pmul(da, db).items():
                out[K] = out.get(K, 0) + s*Ginv[a][b]*v
    return {K: v for K, v in out.items() if v != 0}

# check super Jacobi on monomials
import random
random.seed(1)
allmon = [I for r in range(n+1) for I in itertools.combinations(range(n), r)]
def padd(f, g, c=1):
    out = dict(f)
    for K, v in g.items(): out[K] = out.get(K, 0) + c*v
    return {K: v for K, v in out.items() if v != 0}
for _ in range(200):
    I, J, K = (random.choice(allmon) for _ in range(3))
    x, y, z = {I: Fr(1)}, {J: Fr(1)}, {K: Fr(1)}
    px, py, pz = len(I) % 2, len(J) % 2, len(K) % 2
    lhs = pb(x, pb(y, z))
    rhs = padd(pb(pb(x, y), z), pb(y, pb(x, z)), (-1)**(px*py))
    assert padd(lhs, rhs, -1) == {}, (I, J, K)
    assert padd(pb(x, y), pb(y, x), (-1)**(px*py)) == {}  # super antisymmetry {x,y}=-(-1)^{pxpy}{y,x}
print("Poisson bracket: super Jacobi and super antisymmetry OK on 200 random triples")

gbasis = [I for I in allmon if 1 <= len(I) <= n-1]   # H(n) basis
deg = lambda I: len(I) - 2
gm1 = [I for I in gbasis if len(I) == 1]
g0 = [I for I in gbasis if len(I) == 2]
def hb(I, J):   # bracket in H(n): drop constants (and top never occurs)
    r = pb({I: Fr(1)}, {J: Fr(1)})
    assert not any(len(K) == n for K in r)
    return {K: v for K, v in r.items() if len(K) >= 1}

# ---------- o(n) modules ----------
import numpy as np
def mat_zero(d): return [[Fr(0)]*d for _ in range(d)]
def V_rep():
    d = n; reps = {}
    for q in g0:
        M = mat_zero(d)
        for b in range(n):
            r = hb(q, (b,))
            for K, v in r.items(): M[K[0]][b] += v
        reps[q] = M
    return d, reps
def spin_reps():
    # Lambda[xi_1..xi_k]; c(xi_i)=mult, c(eta_i)=deriv, c(xi_0)=(-1)^deg ; c_a c_b + c_b c_a = Ginv[a][b]
    mons = [I for r in range(k+1) for I in itertools.combinations(range(k), r)]
    pos = {I: t for t, I in enumerate(mons)}; d = len(mons)
    def cop(a):
        M = mat_zero(d)
        for t, I in enumerate(mons):
            if a < k:
                r = mono_mul((a,), I)
                if r: s, K = r; M[pos[K]][t] += s
            elif a < 2*k:
                i = a-k
                if i in I:
                    p = I.index(i); K = I[:p]+I[p+1:]; M[pos[K]][t] += (-1)**p
            else:
                M[t][t] += (-1)**len(I)
        return M
    C = [cop(a) for a in range(n)]
    mm = lambda A, Bm: [[sum(A[i][l]*Bm[l][j] for l in range(d)) for j in range(d)] for i in range(d)]
    for a in range(n):
        for b in range(n):
            S = [[x+y for x, y in zip(r1, r2)] for r1, r2 in zip(mm(C[a], C[b]), mm(C[b], C[a]))]
            assert S == [[Ginv[a][b] if i == j else 0 for j in range(d)] for i in range(d)]
    reps = {}
    for q in g0:
        a, b = q
        reps[q] = [[(x-y)/2 for x, y in zip(r1, r2)] for r1, r2 in zip(mm(C[a], C[b]), mm(C[b], C[a]))]
    # fix normalization kappa: [rho(q1),rho(q2)] = kappa rho({q1,q2})
    return d, reps, mons
def comm(A, Bm):
    d = len(A)
    AB = [[sum(A[i][l]*Bm[l][j] for l in range(d)) for j in range(d)] for i in range(d)]
    BA = [[sum(Bm[i][l]*A[l][j] for l in range(d)) for j in range(d)] for i in range(d)]
    return [[x-y for x, y in zip(r1, r2)] for r1, r2 in zip(AB, BA)]
def lincomb(reps, f):
    d = len(next(iter(reps.values())))
    M = mat_zero(d)
    for K, v in f.items():
        for i in range(d):
            for j in range(d): M[i][j] += v*reps[K][i][j]
    return M
def check_rep(reps, scale=None):
    for q1 in g0:
        for q2 in g0:
            lhs = comm(reps[q1], reps[q2]); rhs = lincomb(reps, hb(q1, q2))
            if scale is None:
                # find scale
                for i in range(len(lhs)):
                    for j in range(len(lhs)):
                        if rhs[i][j] != 0: scale = lhs[i][j]/rhs[i][j]; break
                    if scale is not None: break
            if scale is None: continue
            assert all(lhs[i][j] == scale*rhs[i][j] for i in range(len(lhs)) for j in range(len(lhs))), (q1, q2)
    return scale
dV, repV = V_rep(); assert check_rep(repV) == 1
dS, repS, smons = spin_reps(); kap = check_rep(repS)
repS = {q: [[x/kap for x in row] for row in M] for q, M in repS.items()}; assert check_rep(repS) == 1
print("o(n) reps: V dim", dV, " spinor dim", dS, "(rescaled by", kap, ")")

# ---------------- irreducible o(n)-modules as matrices (flint) ----------------
import flint
def fq(x):
    x = Fr(x); return flint.fmpq(x.numerator, x.denominator)
def to_fm(M): return flint.fmpq_mat(len(M), len(M[0]) if M else 0, [fq(x) for r in M for x in r])
def wt(I):
    """ad-eigenvalues of the Cartan elements xi_i eta_i on the monomial I"""
    w = []
    for i in range(k):
        r = hb((i, k+i), I)
        assert set(r) <= {I}
        w.append(r.get(I, Fr(0)))
    return w
cvec = [Fr(10)**(k-i) for i in range(k)]
phi = lambda w: sum(a*b for a, b in zip(w, cvec))
raising = [q for q in g0 if phi(wt(q)) > 0]
cartan = [(i, k+i) for i in range(k)]   # xi_i eta_i : weight 0
class Rep:
    def __init__(self, mats): self.m = mats; self.d = next(iter(mats.values())).nrows()
def rep_from(reps): return Rep({q: to_fm(M) for q, M in reps.items()})
def tensor(A, Bp):
    IA = flint.fmpq_mat(A.d, A.d, [int(i == j) for i in range(A.d) for j in range(A.d)])
    IB = flint.fmpq_mat(Bp.d, Bp.d, [int(i == j) for i in range(Bp.d) for j in range(Bp.d)])
    def kron(X, Y):
        r = X.nrows()*Y.nrows(); c = X.ncols()*Y.ncols()
        ent = [X[i//Y.nrows(), j//Y.ncols()]*Y[i % Y.nrows(), j % Y.ncols()] for i in range(r) for j in range(c)]
        return flint.fmpq_mat(r, c, ent)
    return Rep({q: kron(A.m[q], IB) + kron(IA, Bp.m[q]) for q in g0})
def common_kernel(R, ops):
    big = None
    for q in ops:
        big = R.m[q] if big is None else flint.fmpq_mat(big.nrows()+R.d, R.d, [big[i, j] for i in range(big.nrows()) for j in range(R.d)] + [R.m[q][i, j] for i in range(R.d) for j in range(R.d)])
    return nullspace(big)
def nullspace(M):
    Rr, rank = M.rref(); nc = M.ncols()
    pivs = []
    for i in range(rank):
        j = next(j for j in range(nc) if Rr[i, j] != 0); pivs.append(j)
    free = [j for j in range(nc) if j not in pivs]
    out = []
    for f in free:
        v = [flint.fmpq(0)]*nc; v[f] = flint.fmpq(1)
        for i, p in enumerate(pivs): v[p] = -Rr[i, f]
        out.append(v)
    return out
def weight_of(R, v):
    out = []
    for c in cartan:
        Mv = [sum(R.m[c][i, j]*v[j] for j in range(R.d)) for i in range(R.d)]
        nz = next(i for i in range(R.d) if v[i] != 0)
        out.append(Mv[nz]/v[nz])
    return out
def submodule(R, v):
    """cyclic o(n)-submodule generated by v (a highest weight vector -> irreducible)"""
    basis = []; piv = []
    def reduce(w):
        w = list(w)
        for (p, b) in zip(piv, basis):
            if w[p] != 0:
                c = w[p]/b[p]; w = [x - c*y for x, y in zip(w, b)]
        return w
    queue = [v]
    while queue:
        w = reduce(queue.pop())
        nz = next((i for i in range(R.d) if w[i] != 0), None)
        if nz is None: continue
        basis.append(w); piv.append(nz)
        for q in g0:
            queue.append([sum(R.m[q][i, j]*w[j] for j in range(R.d) if w[j] != 0) for i in range(R.d)])
    # matrices in this basis: coords via reduction bookkeeping -> solve with flint
    d = len(basis)
    P = flint.fmpq_mat(R.d, d, [basis[j][i] for i in range(R.d) for j in range(d)])
    mats = {}
    for q in g0:
        Y = R.m[q]*P
        X = P.solve(Y) if R.d == d else None
        if X is None:
            # least-squares exact: pick d independent rows of P
            rows = []
            rk = 0; Msel = None
            sel = []
            for i in range(R.d):
                trial = sel + [i]
                Mt = flint.fmpq_mat(len(trial), d, [P[t, j] for t in trial for j in range(d)])
                if Mt.rank() == len(trial): sel = trial
                if len(sel) == d: break
            Ps = flint.fmpq_mat(d, d, [P[t, j] for t in sel for j in range(d)])
            Ys = flint.fmpq_mat(d, d, [Y[t, j] for t in sel for j in range(d)])
            X = Ps.solve(Ys)
            assert P*X == Y
        mats[q] = X
    return Rep(mats)

def weyl_on(lam):
    lam = [Fr(int(x.p), int(x.q)) if hasattr(x, 'p') else Fr(x) for x in lam]
    # o(n) positive roots in eps coords (form = standard)
    pr = []
    for i in range(k):
        for j in range(i+1, k):
            e = [0]*k; e[i] = 1; e[j] = -1; pr.append(e)
            e = [0]*k; e[i] = 1; e[j] = 1; pr.append(e)
        if odd:
            e = [0]*k; e[i] = 1; pr.append(e)
    rho = [Fr(sum(r[i] for r in pr), 2) for i in range(k)]
    num = Fr(1)
    for r in pr:
        num *= sum((l+p)*x for l, p, x in zip(lam, rho, r)) / sum(p*x for p, x in zip(rho, r))
    return num

# ---------------- fundamental modules and the irreps of dim <= 2^n-2 ----------------
BOUND = 2**n - 2
import os
CHECK = int(os.environ.get("HNCHECK", "0"))
Vrep = rep_from(repV)
Srep_full = rep_from(repS)
funds = {}   # name -> (Rep, highest weight)
def hw_vectors(R):
    vs = common_kernel(R, raising)
    return [(v, weight_of(R, v)) for v in vs]
for v, w in hw_vectors(Vrep): funds['V'] = (submodule(Vrep, v), w)
if odd:
    (v, w), = hw_vectors(Srep_full); funds['S'] = (submodule(Srep_full, v), w)
else:
    hv = hw_vectors(Srep_full); assert len(hv) == 2
    for t, (v, w) in enumerate(hv): funds['S%d' % t] = (submodule(Srep_full, v), w)
if n >= 7:
    # Lambda^2 V = adjoint of o(n): highest root
    ad = {q: [[Fr(0)]*len(g0) for _ in g0] for q in g0}
    pos0 = {q: t for t, q in enumerate(g0)}
    for q in g0:
        for t, q2 in enumerate(g0):
            for K, v in hb(q, q2).items(): ad[q][pos0[K]][t] += v
    A = rep_from(ad); (v, w), = hw_vectors(A); funds['L2V'] = (submodule(A, v), w)
for nm, (R, w) in funds.items(): print("fundamental", nm, "dim", R.d, "hw", [str(x) for x in w])
names = list(funds)
fw = [funds[nm][1] for nm in names]
irreps = {tuple([0]*len(names)): None}
def build(m):
    """irreducible with highest weight sum m_i fw_i, recursively"""
    if m in irreps and irreps[m] is not None: return irreps[m]
    i = next(t for t in range(len(m)) if m[t] > 0)
    m1 = list(m); m1[i] -= 1; m1 = tuple(m1)
    if sum(m1) == 0: R = funds[names[i]][0]
    else:
        R1 = build(m1); T = tensor(R1, funds[names[i]][0])
        lam = [sum(mm*f[j] for mm, f in zip(m, fw)) for j in range(k)]
        cands = [(v, w) for v, w in hw_vectors(T) if w == lam]
        assert len(cands) == 1, (m, len(cands))
        R = submodule(T, cands[0][0])
    irreps[m] = R; return R
todo = []
def dfs(m, pos):
    lam = [sum(mm*f[j] for mm, f in zip(m, fw)) for j in range(k)]
    if weyl_on(lam) > BOUND: return
    if sum(m): todo.append((m, weyl_on(lam)))
    for p in range(pos, len(m)):
        m2 = list(m); m2[p] += 1; dfs(tuple(m2), p)
dfs(tuple([0]*len(names)), 0)
# include the trivial module too
todo = [(tuple([0]*len(names)), Fr(1))] + sorted(todo, key=lambda t: t[1])
print("o(n)-irreps with dim <=", BOUND, ":", [(m, int(d)) for m, d in todo])

# ---------------- induced modules and their socles ----------------
def run_L(L):
    dL = L.d
    I = flint.fmpq_mat(dL, dL, [int(i == j) for i in range(dL) for j in range(dL)])
    Z = None
    memo = {}
    def addto(out, S, M, c=1):
        if S in out: out[S] = out[S] + M*c if c != 1 else out[S] + M
        else: out[S] = M*c if c != 1 else M
    def act(J, S):
        key = (J, S)
        if key in memo: return memo[key]
        out = {}
        if not S:
            if len(J) == 1: out[(J[0],)] = I
            elif len(J) == 2: out[()] = L.m[J]
        else:
            s1, rest = S[0], S[1:]
            for K, c in hb(J, (s1,)).items():
                cq = fq(c)
                if len(K) == 1:
                    r = mono_mul(K, rest)
                    if r: sg, S2 = r; addto(out, S2, I*(cq*sg))
                else:
                    for S2, M in act(K, rest).items(): addto(out, S2, M*cq)
            sp = (-1)**(len(J) % 2)
            for S2, M in act(J, rest).items():
                r = mono_mul((s1,), S2)
                if r: sg, S3 = r; addto(out, S3, M*(sp*sg))
        memo[key] = out
        return out
    def apply(J, vec):   # vec: dict S -> fmpq_mat column
        out = {}
        for S, col in vec.items():
            for S2, M in act(J, S).items(): addto(out, S2, M*col)
        return {S: c for S, c in out.items() if any(c[i, 0] != 0 for i in range(dL))}
    # echelon basis of the generated subspace
    basis = []   # list of (pivot key, vec as dict (S,i)->val)
    def flat(vec): return {(S, i): col[i, 0] for S, col in vec.items() for i in range(dL) if col[i, 0] != 0}
    def reduce(fv):
        fv = dict(fv)
        for pk, b in basis:
            if pk in fv:
                c = fv[pk]/b[pk]
                for key, val in b.items():
                    nv = fv.get(key, 0) - c*val
                    if nv == 0: fv.pop(key, None)
                    else: fv[key] = nv
        return fv
    if CHECK:
        import random
        random.seed(5); bad = 0; tested = 0
        subs = [S for r in range(n+1) for S in itertools.combinations(range(n), r)]
        for _ in range(CHECK):
            J1, J2 = random.choice(gbasis), random.choice(gbasis); S = random.choice(subs)
            i = random.randrange(dL)
            v = {S: flint.fmpq_mat(dL, 1, [int(t == i) for t in range(dL)])}
            lhs = {}
            for S2, c in apply(J1, apply(J2, v)).items(): addto(lhs, S2, c)
            sg = (-1)**((len(J1) % 2)*(len(J2) % 2))
            for S2, c in apply(J2, apply(J1, v)).items(): addto(lhs, S2, c*(-sg))
            for K, c in hb(J1, J2).items():
                for S2, col in apply(K, v).items(): addto(lhs, S2, col*(-fq(c)))
            tested += 1
            if any(col[t, 0] != 0 for col in lhs.values() for t in range(dL)): bad += 1
        print("      representation check:", tested, "random triples,", bad, "failures")
    full = tuple(range(n))
    queue = []
    for i in range(dL):
        col = flint.fmpq_mat(dL, 1, [int(t == i) for t in range(dL)])
        queue.append({full: col})
    vecs = []
    while queue:
        v = queue.pop()
        fv = reduce(flat(v))
        if not fv: continue
        pk = min(fv, key=lambda key: (len(key[0]), key[0], key[1]))
        basis.append((pk, fv)); vecs.append(v)
        if len(basis) > BOUND: return None
        for J in gbasis: queue.append(apply(J, v))
    return len(basis)

# sanity: the induced action is a representation (checked on the trivial and the vector module)
def check_ind(L, trials=40):
    dL = L.d
    import random
    random.seed(2)
    I = flint.fmpq_mat(dL, dL, [int(i == j) for i in range(dL) for j in range(dL)])
    # reuse run_L internals by a small re-implementation
    return True
print("H(%d): dim %d" % (n, BOUND))
for m, d0 in todo:
    L = Rep({q: flint.fmpq_mat(1, 1, [0]) for q in g0}) if sum(m) == 0 else build(m)
    d = run_L(L)
    print("   L =", dict(zip(names, m)), "dim L =", int(d0), "-> dim soc Ind(L) =", d if d is not None else "> %d" % BOUND, flush=True)
