# indecomp

**Supervarieties of indecomposable modules over Lie superalgebras and Grassmann superalgebras**

A. Krutov, D. Leites. Status: in preparation.

The scripts check the computations of the text: the first cohomology H^1(g; M), split by parity, of
q(n), sq(n), pe(n), spe(n) with coefficients in the tautological module gl(n|n), in the adjoint
module and in the trivial one; the cohomology rings H^*(g; C) and the relative cohomology
H^*(g, g_ev; C) behind formulas (16) and Propositions 4.4.2 and 4.4.3; the odd deformations of the
trivial sl(1|1)-module (Subsection 3.1); the odd deformations of the irreducible osp(1|2)-modules in
characteristic p (Theorem 4.5.1); the cohomology of osp_a(4|2) and the absence of deformations of
its irreducible modules (Section 5); and the indecomposability of the modules of type II over
Lambda(2). Exact arithmetic throughout (integers, `fractions.Fraction`, sympy; arithmetic mod p in
`hwmod.py`/`prol.py`); numpy only for integer bookkeeping.

## How to run

```bash
python3 -m venv venv && venv/bin/pip install -r indecomp/requirements.txt
cd indecomp
../venv/bin/python defcheck.py
```

Every script is run from inside this folder, with the arguments given below. Times are for a laptop
running one script at a time.

## Claims of the text and the scripts behind them

Numbers are those of the text.

| Claim in the text | Script and arguments | Expected output |
|---|---|---|
| Lemma 3.1 (H^1 of sl(1\|1)); Theorem 4.2.2, Proposition 4.3.2 and the table of Proposition 4.4.1 (sdim H^1 of q(n), sq(n), pe(n), spe(n) with coefficients in gl(n\|n), in the adjoint module and in the trivial one) | `defcheck.py` (about 2 minutes) | one line per algebra and module, each ending `OK`, e.g. `H^1(sq(2); gl(2\|2)) = 1\|1  OK`, `H^1(spe(2); End(spe(2))) = 0\|1  OK`; then the column of H^1(g) with trivial coefficients |
| Lemma 3.1.3 and Propositions 3.1.5, 3.1.6 (the odd deformations of the trivial sl(1\|1)-module and what the construction of Section 2 does to them) | `nice.py` | the two candidate tables `NOT a module`, the corrected table a module; and the conclusion that the construction sends the whole (0\|2)-dimensional family to the zero sheaf |
| Formulas (16) and Propositions 4.4.2, 4.4.3 (the cohomology rings of pe(n), spe(n), q(n); the transgression in the Hochschild--Serre spectral sequence) | `cohtriv.py pe 3 --deg 9`, `cohtriv.py spe 3 --deg 9`, `cohtriv.py q 3 --deg 6` (about half a minute; to degree 7 and the self-test, which includes q(3) to degree 7, over half an hour); `relinv.py pe 3`, `relinv.py spe 3` | `cohtriv.py pe 3`: `dim H^k: 1 1 0 0 0 1 1 0 0 0`; `cohtriv.py spe 3`: the line `dim H^k` for spe(3) (H^5 = H^6 = H^8 = 1); `cohtriv.py q 3 --deg 6`: `dim H^k: 1 1 1 2 1 1 1`; `relinv.py`: the relative cohomology and the E_2-page, e.g. for pe(3) `dim H^k(g,g_ev;C): 1 0 0 0 1 0 0 0 1 0 0` and `H^*(g_ev) = Lambda('xi_1', 'xi_3', 'xi_5')` |
| Theorem 4.5.1 (the odd deformations of the restricted irreducible osp(1\|2)-modules in characteristic p > 2) | `osp12.py 13` (p = 3, 5, 7, 11, 13; a few seconds); `osph1.py`, `ospcoc.py 3`, `ospcoc.py 5` (another method, p = 3, 5, 7) | `osp12.py`: for every p, `H^1 in the weights 0, p, -p is 0, 1, 1 exactly for m = (p-1)/2: True; (relations, h unchanged, table) with b: (True, True, True); relations without b: False`; `osph1.py`: `H^1 = 0\|2` exactly for the module of dimension p, `0\|0` for the others; `ospcoc.py`: `uniform formulas are cocycles: True True` |
| Subsection 5.1 (the realization of osp_a(4\|2), its Cartan matrix) | `ospa42.py structure` | the Jacobi identity `True` for a = 1, 2, 3, 5/7, -7/3, and `False` for the control s = (1, 1, 1); the Cartan matrix of the text |
| Theorem 5.1.1 (the cohomology of osp_a(4\|2) with trivial coefficients) | `ospa42.py trivial 6` (a few seconds; ranks modulo two large primes), `ospa42.py cocycles` | `dim H^k, k = 0..6: [1, 0, 0, 2, 0, 0, 1]` for a = 1, 2, 3, 5/7, 123457/8191; `cocycles`: every line `True`, and the polynomial Delta |
| Subsection 5.2 (the irreducible osp_a(4\|2)-modules have no deformations) | `ospa42.py modules` | the modules of superdimension (4\|2), (6\|4), (8\|6), (10\|8) for a = 1, 2, 3, 4 and the adjoint module for a = 1, 2, 3, 5/7: `End_g V = (1\|0), sdim H^1(g; End V) = (0\|0)` |
| Subsection 2.3 (the type II modules over Lambda(2) are indecomposable) | `zncheck.py` | `indecomposable` for mu = 0 and for v = 1; the controls with v > 1, mu != 0 report `DECOMPOSABLE` |

## Files

- `defcheck.py` — Lie superalgebras q(n), sq(n), pe(n), spe(n), gl(1\|1), sl(1\|1) as matrix models and
  H^1(g; M) by exact linear algebra; `cohtriv.py` — H^*(g; C) with trivial coefficients, reduced by
  weight and by an extra Z-grading; `relinv.py` — H^*(g, g_ev; C) and the Hochschild--Serre E_2-page.
- `nice.py` — the deformations of the trivial sl(1\|1)-module.
- `hwmod.py`, `prol.py` — highest weight modules and representations of Lie superalgebras over F_p;
  `osph1.py`, `ospcoc.py` use them.
- `osp12.py` — the deformations of the irreducible osp(1\|2)-modules over F_p from the values of a cocycle
  on the two odd generators; `ospa42.py` — osp_a(4\|2) as sl(2) + sl(2) + sl(2) acting on the product of three
  copies of C^2: structure, cohomology, modules.
- `zncheck.py` — endomorphism algebras of the modules over Lambda(2).
