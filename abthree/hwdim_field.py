"""Dimension of the irreducible highest-weight module L(lam) of a contragredient
Lie superalgebra, given by simple roots (vectors), a Gram matrix and parities.
Exact (Fractions).  Elements of L_mu (mu != lam) are represented by their images
under the simple raising operators (injective on an irreducible module).
Relations used: [e_i,f_j]=delta_ij h_i, mu(h_i)=(mu,alpha_i)."""
from fractions import Fraction as Fr
PIVOTS = []
ZERO = Fr(0); ONE = Fr(1)
import itertools, sys

def ip(G, u, v):
    return sum(G[a][b]*u[a]*v[b] for a in range(len(u)) for b in range(len(v)) if G[a][b])

def rref_basis(rows):
    """return indices of a maximal independent subset of rows, plus a solver"""
    piv = []   # list of (pivotcol, reduced row, combo dict over chosen indices)
    chosen = []
    for idx, r in enumerate(rows):
        v = list(r); combo = {idx: ONE}
        for (pc, pr, pcombo) in piv:
            if v[pc] != 0:
                c = v[pc] / pr[pc]
                v = [x - c*y for x, y in zip(v, pr)]
                for k, val in pcombo.items():
                    combo[k] = combo.get(k, 0) - c*val
        nz = next((i for i, x in enumerate(v) if x != 0), None)
        if nz is not None:
            piv.append((nz, v, combo)); chosen.append(idx); PIVOTS.append(v[nz])
    return chosen, piv

def solve_coords(piv, chosen, row):
    """express row as combination of chosen rows"""
    v = list(row); coords = {}
    for (pc, pr, pcombo) in piv:
        if v[pc] != 0:
            c = v[pc] / pr[pc]
            v = [x - c*y for x, y in zip(v, pr)]
            for k, val in pcombo.items():
                coords[k] = coords.get(k, 0) + c*val
    assert all(x == 0 for x in v), "not in span"
    pos = {k: i for i, k in enumerate(chosen)}
    out = [ZERO]*len(chosen)
    for k, val in coords.items():
        out[pos[k]] += val
    return out

def irr_dim(alphas, G, par, lam, bound, return_char=False):
    r = len(alphas)
    hval = lambda k, i: ip(G, [lam[a] - sum(k[j]*alphas[j][a] for j in range(r)) for a in range(len(lam))], alphas[i])
    dim = {(0,)*r: 1}
    E = {}   # E[(k,j)] : list over basis of L_k of vectors in L_{k-e_j}
    F = {}   # F[(k,i)] : list over basis of L_{k-e_i} of coord vectors in L_k
    total = 1; level = [(0,)*r]
    while True:
        nxt = set()
        for k in level:
            for i in range(r):
                kk = list(k); kk[i] += 1; nxt.add(tuple(kk))
        newlevel = []
        for k in sorted(nxt):
            js = [j for j in range(r) if k[j] >= 1 and dim.get(tuple(k[t]-(t==j) for t in range(r)), 0) > 0]
            if not js: continue
            km = {j: tuple(k[t]-(t==j) for t in range(r)) for j in js}
            cands = []; rows = []
            for i in js:
                ki = km[i]
                for w in range(dim[ki]):
                    row = []
                    for j in js:
                        kj = km[j]; dj = dim[kj]
                        vec = [ZERO]*dj
                        # s * f_i (e_j w)
                        kij = tuple(ki[t]-(t==j) for t in range(r))
                        if ki[j] >= 1 and dim.get(kij, 0) > 0:
                            ejw = E[(ki, j)][w]
                            Fi = F[(kj, i)]   # basis of L_{kj - e_i}=L_kij -> coords in L_kj
                            s = -1 if (par[i] and par[j]) else 1
                            for b, c in enumerate(ejw):
                                if c:
                                    for t, x in enumerate(Fi[b]):
                                        if x: vec[t] += s*c*x
                        if i == j:
                            vec[w] += hval(ki, i)
                        row.extend(vec)
                    cands.append((i, w)); rows.append(row)
            chosen, piv = rref_basis(rows)
            d = len(chosen)
            if d == 0: continue
            dim[k] = d; total += d; newlevel.append(k)
            if total > bound: return None
            # E data for basis
            offs = {}; o = 0
            for j in js:
                offs[j] = o; o += dim[km[j]]
            for j in range(r):
                if j in js:
                    E[(k, j)] = [rows[c][offs[j]:offs[j]+dim[km[j]]] for c in chosen]
            # F maps
            for i in js:
                Fi = []
                for w in range(dim[km[i]]):
                    idx = cands.index((i, w))
                    Fi.append(solve_coords(piv, chosen, rows[idx]))
                F[(k, i)] = Fi
        if not newlevel:
            return (total, dim) if return_char else total
        level = newlevel
