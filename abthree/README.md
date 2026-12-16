# abthree

**The exceptional Lie superalgebra ab(3) as an analog of e_8**

D. Leites, O. Lozhechnyk. Status: in preparation.

The results of the text are proved by hand. The scripts check them independently: the dimensions of
the small irreducible modules over ab(3), ag(2), osp_a(4|2), psl(n|n), psq(n), h'(0|n), the steps of
the proofs of Section 5, the decomposition of the adjoint ab(3)-module, and the supertrace forms of
Section 6. Exact arithmetic throughout (`fractions.Fraction`, sympy, python-flint).

Property (1) of a simple finite-dimensional Lie superalgebra: the adjoint module has the least
dimension among the nontrivial irreducible finite-dimensional modules.

## How to run

```bash
python3 -m venv venv && venv/bin/pip install -r abthree/requirements.txt
cd abthree
../venv/bin/python small_modules.py ab3
```

Run the scripts from inside this folder. No script writes a file. Every run takes seconds, except
`proofcheck.py` (about 1 minute), `hn.py 6` and `small_modules.py psl 7` (about half a minute each),
`osp_family.py` (about 20 seconds), and `hn.py 7` (a few minutes).

## Claims of the text and the scripts that check them

Numbers are those of the text.

| Claim in the text | Script | Expected output |
|---|---|---|
| Theorem 3.4: the adjoint ab(3)-module over sl(3)+sl(2\|1), the values of T_3 and Y | `branching.py` | `sdim ab(3) = (24, 16)`; a list (sl(3)-module, parity, T_3, Y) with multiplicities; in the block `3bar`: odd (+-1/2, 1/3), even (0, -2/3) and (0, 4/3) |
| Proposition 5.2: dimensions of the fundamental e_8-modules | `e8dims.py` | 3875, 147250, 6696000, 6899079264, 146325270, 2450240, 30380, 248 |
| Theorem 5.4: h'(0\|n), the estimate of dim V^k | `shapovalov.py` | `cases checked: 1443` |
| Theorem 5.4 for n = 4, 5, 6, 7 | `hn.py n` | for every o(n)-module L with dim L <= 2^n-2, the dimension of the irreducible module defined by L, or `> 2^n-2`; only 1 (trivial) and 2^n-2 (adjoint) are printed as numbers |
| Proposition 5.7: ab(3), ag(2) | `small_modules.py ab3`, `small_modules.py ag2` | `tested 52 g0-weights`, only `dimL 40`; `tested 37 g0-weights`, only `dimL 31` |
| Proposition 5.8: osp_a(4\|2) for every a | `osp_family.py` | 112 weights; for generic a only the module of dimension 17; 92 special values of a; modules of dimension 6, 10, 14 for j = 27/4, 343/36, 2197/144 only |
| Proposition 5.11 for n = 2, ..., 7 | `small_modules.py psl n` | only `dimL` 4n^2-2 |
| Proposition 5.12 for n = 3, ..., 7 | `psq.py n` | only `dimL` 2n^2-2 |
| Proof of Proposition 5.7: eigenvalues of the Casimir operators; dimensions for trivial M | `proofcheck.py exc` | o(7): 0, 6, 21/4, 10, 12, 49/4; g(2): 0, 12, 24, 28; the dimensions of the graded components |
| Proof of Proposition 5.8: formula (5.5); the exceptional values of a for b >= 2 | `proofcheck.py osp` | `cases 28`; `cases 2398`, with a = -3/2, -4/3, -3/4, -2/3 only |
| Proof of Proposition 5.11: D >= 2 and inequality (5.6) | `proofcheck.py psl` | for n = 2, 3, 4 the lists of modules with the dimensions of the components |
| Proof of Proposition 5.12: the least dimension for each n-ality | `proofcheck.py psq` | n = 3: 16, 48, 48; n = 4: 30, > 200, 128, > 200 |
| Proposition 6.3: the supertrace form of the adjoint module | `killing.py` | for ab(3), ratio 6 on the whole maximal toral subalgebra; for ag(2), 4; zero for osp_a(4\|2) and for psl(n\|n), n = 2, ..., 7 |
| Remark 6.5: the parts of this form; Remark 6.9: the sums of Y^3 | `parts.py` | `cases 200 c: -3(h,h), rest 9(h,h); s: 6(h,h), rest 0`; `anomaly quarks -6 leptons 6` |

## Files

- `hwdim.py` — the dimension of the irreducible highest weight module over a Lie superalgebra with
  Cartan matrix; vectors are represented by their images under the simple raising operators.
- `hwdim_field.py` — the same over an arbitrary field, recording the pivots (used for Q(a)).
- `algs.py` — systems of simple roots, forms and parities of ab(3), ag(2), osp_a(4|2), gl(m|n), osp(m|2n).
- `small_modules.py` — all highest weights whose g_0-module is of dimension <= dim g, and the
  dimensions of the corresponding irreducible g-modules.
- `psq.py` — the same for psq(n); the highest weight space is a module over a Clifford superalgebra.
- `hn.py` — the same for h'(0|n), by induction from the nonnegative part of the grading.
- `osp_family.py`, `proofcheck.py`, `branching.py`, `e8dims.py`, `shapovalov.py`, `killing.py`, `parts.py` — see the table.
