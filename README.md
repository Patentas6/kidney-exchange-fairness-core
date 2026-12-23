# Exact Fairness Repair, Tightened Core-Stability Bounds, and Failure-Aware Optimization for Kidney Exchange

**Author:** Nikolas Panayiotou (Independent researcher)

Self-contained proofs, counterexamples, algorithmic repairs, and deterministic verification scripts addressing two 2026 kidney-exchange preprints:

- Chang, Khare, and Shmoys, *Optimizing for Fairness in Generalized Kidney Exchange: Theory and Computations* (`arXiv:2605.20070`, May 2026)
- Csáji and Nguyen, *Core-Stable Kidney Exchange via Altruistic Donors* (`arXiv:2602.10725`, February 2026)

Full paper: **[`kidney_exchange_theorems.pdf`](kidney_exchange_theorems.pdf)** (4 pages, zero LaTeX warnings) · Full Markdown write-up: **[`KIDNEY_EXCHANGE_PROOF.md`](KIDNEY_EXCHANGE_PROOF.md)**

---

## Summary of Results (Theorems 1–4)

1. **Theorem 1 — Counterexamples & Exact Repair for `arXiv:2605.20070`:**
   - **7-vertex counterexample to `Eq. (set-lambda)`** (`4a-justmatching.tex`, lines 74–75): line 74 yields `1.0` (infeasible), line 75 yields `0.5` (suboptimal), while the exact maximin value is **`0.75`** (`3/4`, attained uniquely at `B = D~`).
   - **Exact collision probability in `Algorithm 1` (line 96):** independent vertex-wise uniform neighbor sampling yields invalid non-matchings with exact probability `1 - (m+1)! / (m+1)^m` on `K_{m,m+1}` (`33.33%` on `K_{2,3}`, `62.50%` on `K_{3,4}`, `80.80%` on `K_{4,5}`, `90.74%` on `K_{5,6}`).
   - **Exact polynomial-time repair:** deficit-parameterized exact `HiGHS` LP iterative peeling (`u = 1 - lambda`, avoiding float64 cancellation for large `s_z`) + exact Birkhoff–von Neumann (BvN) matching decomposition (dynamic Carathéodory budget `max(2000, (N-1)^2 + 50)`) achieves **`0` collisions**, max marginal error **`2.942e-15`**, and max gap **`1.110e-16`** vs. an independent `HiGHS` global maximin LP across **50/50** random bipartite Edmonds–Gallai quotient graphs (and `0.0` error on close-gap `[1,2001,1,2003]` and huge `s_z=10^9+1` stress tests).
2. **Theorem 2 — Generalized Cycle+Chain Coverage Loss & Exact `L`-Cycle PoF Separation:**
   - With cycles up to length `L` and NDD chains up to `P` real pairs (`M = max(L, P)`), tight worst-case net coverage losses are `(L-1)M - L` (cycle vertex) and `(P-1)M` (chain vertex), verified tight via `HiGHS` MILP on `(3,3)`, `(3,4)`, and `(4,4)`.
   - On the `((L-1)L + 1)`-vertex generalized `L`-cycle gadget: `PoF_LM(L) = (L-2)/(2(L-1))` vs. `PoF_NW(L) = (L-2)/((L-1)((L-1)^2 + 1))`, giving exact separation ratio `((L-1)^2 + 1)/2` (`2.5x` at `L=3`, `5.0x` at `L=4`, `8.5x` at `L=5`, `13.0x` at `L=6`).
3. **Theorem 3 — Tightened Core Lower Bounds & Exact Disjunctive Cut for `arXiv:2602.10725`:**
   - On `2a` balanced `K_3` + `3a` unbalanced `K_5` cliques (`|V| = 21a`, `n = 3` hospitals), the pairwise (`L = 2`) weak core is empty for all `d <= 2a - 2 = (2/21)|V| - 2` and nonempty at `d* = 2a - 1` — **`5.14x`** stronger than the printed `|V|/54` statement (`lower.tex`, line 105) and **`1.71x`** stronger than the internal `3(a-1) = |V|/18 - 3` proof (`lower.tex`, line 103).
   - On `3a` balanced `K_3` cliques (`|V| = 9a`, `n = 3`), the pairwise (`L = 2`) strong core is empty for all `d <= 3a - 1 = |V|/3 - 1`.
   - Exact 9-vertex, 4-hospital witness where the aggregate blocking-coalition cut `u_0 + u_1 >= 5` strictly excludes the certified donor-free weak-core allocation `u* = [3, 0, 2, 1]` (`sum = 3 < 5`), whereas my exact disjunctive cut `(u_0 >= 3) OR (u_1 >= 3)` preserves `u*` and never excludes any true weak-core solution.
4. **Theorem 4 — Failure-Aware Engine with Internal 2-Cycle Recourse & Fair Lotteries:**
   - Single-chord recourse gain inside a 3-cycle: `2p(2-p)(1-p)^2` (`SymPy`-verified); the engine evaluates exact `2^|E|` realizations with inhomogeneous arc failure probabilities.
   - Across **25 UNOS-calibrated steady-state pools** (`n_pairs=45`, `n_alt=2`, `n_hosp=5`, `p_e in [0.15, 0.40]`): mean `68.68` recourse-eligible 3-cycles per pool; **`15.8890`** vs. `14.6808` expected completed transplants (**`+8.23%`** over deterministic max-cardinality) and **`25/25` (`100.0%`)** donor-free weak-core stable.
   - Across **12 fair-lottery pools** (`n_pairs=35`, `n_alt=2`, `2%` expected-transplant relaxation): single-stage Maximin retains `98.82%` of FA max (`11.6375`, `min_q = 0.3639`, high-PRA `q_v = 0.4765`) and exact-line-search Frank–Wolfe Nash retains `98.85%` (`11.6401`, `min_q = 0.2997`, high-PRA `q_v = 0.4879`).

---

## Reproducibility

```bash
pip install -r requirements.txt
python -u verify_kidney_exchange.py
```

All 6 verification suites pass in `93.368 s` (exit code `0`) and write structured output to `kidney_exchange_results.json`:

| Suite | Elapsed | Status |
|---|---:|:---:|
| `suite1_sympy` | `0.288 s` | PASS |
| `suite2_cks_repair` | `0.537 s` | PASS |
| `suite3_coverage_and_pof` | `0.010 s` | PASS |
| `suite4_core_bounds_and_cuts` | `0.002 s` | PASS |
| `suite5_failure_aware_registry` | `18.529 s` | PASS |
| `suite6_fair_lotteries` | `74.002 s` | PASS |

## Files

- `kidney_exchange.py` — Deficit-parameterized LP peeling, BvN matching decomposition, exact core separator/disjunctive cut solver, `2^|E|` recourse enumerator, `HiGHS` MILP engine, and Maximin/Nash column-generation lotteries.
- `verify_kidney_exchange.py` — Deterministic 6-suite verification harness.
- `kidney_exchange_results.json` — Raw verified output from running `verify_kidney_exchange.py`.
- `KIDNEY_EXCHANGE_PROOF.md` — Complete Markdown proofs and tables.
- `kidney_exchange_theorems.tex` / `kidney_exchange_theorems.pdf` — Compiled 4-page LaTeX manuscript (zero warnings).

## Scope & AI Disclosure

- **Limitations:** Benchmarks use synthetic UNOS-calibrated (Saidman incompatibility filter + steady-state sensitization tiers) graphs rather than real clinical registry data, assume independent arc failures, and cap cycles and chains at length 3.
- **AI disclosure:** I developed this repository with assistance from **Google Antigravity (Gemini)**. Every algebraic identity, counterexample, lower-bound proof, cutting plane, and empirical benchmark was independently verified by deterministic machine scripts (`SymPy`, `SciPy` `HiGHS` LP/MILP, and exact Birkhoff–von Neumann decomposition).

## License

MIT License — see [`LICENSE`](LICENSE).
