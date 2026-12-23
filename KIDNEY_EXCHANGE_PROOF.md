# Exact Fairness Repair, Tightened Core-Stability Bounds, and Failure-Aware Optimization for Kidney Exchange

*Author:* Nikolas Panayiotou (Independent researcher)  
*Independent Mathematical Verification & Algorithmic Report*  
*AI Disclosure:* This manuscript was developed with assistance from **Google Antigravity (Gemini)**. Every algebraic identity, counterexample, combinatorial lower bound, optimization cut, and empirical benchmark reported below was independently verified by deterministic symbolic and numerical scripts (`SymPy`, `SciPy` `HiGHS` LP/MILP, and exact Birkhoff–von Neumann decomposition) in [verify_kidney_exchange.py](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/verify_kidney_exchange.py), passing 6/6 verification suites in `93.368 s` ([kidney_exchange_results.json](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/kidney_exchange_results.json)).

---

## Executive Summary

I analyze and extend two May/February 2026 kidney-exchange preprints that address the two central institutional barriers to scaling living-donor exchange registries: **individual fairness** (Chang, Khare & Shmoys, `arXiv:2605.20070`, *Optimizing for Fairness in Generalized Kidney Exchange: Theory and Computations*) and **hospital core stability** (Csáji & Nguyen, `arXiv:2602.10725`, *Core-Stable Kidney Exchange via Altruistic Donors*). I establish four theorems:

1. **Theorem 1 — Counterexamples and Exact Repair for `arXiv:2605.20070`:** I disprove the laminar-block maximin formula `Eq. (set-lambda)` in `4a-justmatching.tex` (lines 74–75) via a 7-vertex bipartite quotient graph where the two definitions give `1.0` (infeasible) and `0.5` (suboptimal) while the exact maximin value is `0.75`. I also prove that independent vertex-wise sampling in `Algorithm 1` (line 96) produces invalid non-matchings (collisions) with exact probability $1 - (m+1)!/(m+1)^m$ on $K_{m,m+1}$ (`33.33%` on $K_{2,3}$ up to `90.74%` on $K_{5,6}$). I replace both steps with deficit-parameterized exact `HiGHS` LP iterative peeling followed by exact Birkhoff–von Neumann (BvN) matching decomposition (dynamic Carathéodory cap $\max(2000, (N-1)^2+50)$), achieving `0` collisions, maximum marginal error `2.942e-15`, and maximum LP optimality gap `1.110e-16` across 50/50 random Edmonds–Gallai quotient graphs.
2. **Theorem 2 — Generalized Cycle+Chain Coverage Loss and Exact $L$-Cycle Price of Fairness (PoF):** For allowed directed cycles up to length $L$ and non-directed donor (NDD) chains up to $P$ pairs ($M = \max(L,P)$), I prove tight worst-case net coverage losses $(L-1)M - L$ (cycle vertex) and $(P-1)M$ (chain vertex), verified tight via `HiGHS` MILP for $(L,P)\in\{(3,3),(3,4),(4,4)\}$. On the $((L-1)L+1)$-vertex generalized $L$-cycle gadget, I derive closed-form exact PoF values: $\mathrm{PoF}_{\mathrm{LM}}(L)=\frac{L-2}{2(L-1)}=\Theta(1)$ vs. $\mathrm{PoF}_{\mathrm{NW}}(L)=\frac{L-2}{(L-1)((L-1)^2+1)}=O(1/L^2)$, giving an exact separation ratio $\frac{(L-1)^2+1}{2}$ (`2.5x` at $L=3$, `5.0x` at $L=4$, `8.5x` at $L=5$, `13.0x` at $L=6$).
3. **Theorem 3 — Tightened Core Lower Bounds and Exact Disjunctive Cut for `arXiv:2602.10725`:** Using $2a$ balanced $K_3$ cliques and $3a$ unbalanced $K_5$ cliques ($|V|=21a$, $n=3$ hospitals), I prove the donor-supplemented weak core is empty for every $d \le 2a - 2 = \frac{2}{21}|V|-2$ and nonempty at $d^* = 2a-1$. The leading constant $\frac{2}{21}$ improves the printed `|V|/54` statement (`lower.tex`, line 105) by $\frac{36}{7}\approx 5.14\times$ and the internal `3(d-1) = |V|/18 - 3` proof (`lower.tex`, line 103) by $\frac{12}{7}\approx 1.71\times$. For the strong core, $3a$ balanced $K_3$ cliques ($|V|=9a$) require $d \ge 3a = |V|/3$. On a 9-vertex, 4-hospital instance, I exhibit an explicit certified weak-core allocation `u* = [3, 0, 2, 1]` that Csáji & Nguyen's aggregate cut `u_0 + u_1 >= 5` strictly excludes (`3 < 5`), whereas my exact disjunctive cut `(u_0 >= 3) OR (u_1 >= 3)` preserves every true weak-core allocation.
4. **Theorem 4 — Failure-Aware Expected-Transplant Engine with Internal 2-Cycle Recourse and Fair Lotteries:** Combining exact $2^{|E|}$ internal 2-cycle chord recourse inside 3-cycles (single-chord gain $2p(2-p)(1-p)^2$), hospital weak-core auditing, and column-generation single-stage maximin / exact-line-search Frank–Wolfe Nash fair lotteries within a `2%` expected-transplant relaxation, I evaluate 25 UNOS-calibrated steady-state compatibility pools (`n_pairs=45`, `n_alt=2`, `n_hosp=5`, failure probabilities in `[0.15, 0.40]`). Failure-aware optimization lifts mean expected completed transplants from `14.6808` (deterministic cardinality) to `15.8890` (`+8.23%`), with `68.68` recourse-eligible 3-cycles per pool and `25/25` (`100.0%`) donor-free weak-core stability. On 12 lottery pools (`n_pairs=35`, `n_alt=2`), the Maximin and Nash lotteries retain `98.82%` and `98.85%` of maximum failure-aware expected transplants while lifting the minimum match probability among coverable pairs to `0.3639` (Maximin) and `0.2997` (Nash).

---

## Theorem 1: Counterexamples and Exact Repair of `arXiv:2605.20070`

### 1.1 Exact Disproof of `Eq. (set-lambda)`

In `4a-justmatching.tex` (lines 74–75), Chang, Khare & Shmoys define a bipartite quotient graph $G'=(A(G)\cup \widetilde{D}(G), E')$ from the Edmonds–Gallai decomposition of an undirected graph $G$, where each odd-component pseudonode $z\in\widetilde{D}(G)$ has size $s_z$. Lemma 1 (`lem:circ-tight-inopt`) correctly characterizes the maximal common coverage lower bound $\lambda$ by

$$\lambda \le \frac{|N^-(B)| + \sum_{z \in B}(s_z - 1)}{\sum_{z \in B} s_z} \qquad \forall B \subseteq \widetilde{D}(G).$$

However, lines 74–75 assert that $\lambda$ can be computed in closed form over at most $|\widetilde{D}(G)|$ "blocks" $\mathscr{B}$ defined either as (line 74) $S_{\widetilde{D}} = \{z' \in \widetilde{D}(G) : N^-(z') \subseteq S_A\}$ or (line 75) $S_{\widetilde{D}} = N^+(S_A)$, where $S_A = N^-(z)$ for a single $z \in \widetilde{D}(G)$.

**Counterexample (7 vertices in $G'$):** Let $|A|=3$, $|\widetilde{D}|=4$, $s_z=1$ for all $z\in\widetilde{D}$, and incoming neighborhoods:

$$N^-(z_0) = \{0,1\},\quad N^-(z_1) = \{1,2\},\quad N^-(z_2) = \{0,2\},\quad N^-(z_3) = \{0,1\}.$$

- **Line 74 formula** ($S_{\widetilde{D}} = \{z' : N^-(z')\subseteq S_A\}$): For $S_A=\{0,1\}$, $S_{\widetilde{D}}=\{z_0,z_3\}$ gives ratio $2/2 = 1.0$. By symmetry, every $S_A$ yields ratio `1.0` — **infeasible**, since $|A|=3 < 4 = |\widetilde{D}|$.
- **Line 75 formula** ($S_{\widetilde{D}} = N^+(S_A)$): Every $S_A$ of size 2 satisfies $N^+(S_A) = \widetilde{D}$, giving ratio $2/4 = 0.5$ — **strictly too low**.
- **True exact maximin $\lambda^*$:** Attained uniquely at the global subset $B = \widetilde{D}$ (which is not generated as $N^-(z)$ for any single $z$), giving

$$\lambda^* = \frac{|N^-(\widetilde{D})| + 0}{4} = \frac{3}{4} = 0.75.$$

The underlying structural failure is that the minimizer $B$ of the submodular ratio in Lemma 1 need not arise from any single vertex's neighborhood $N^-(z)$: the "classes" only cover pairs of vertices with identical neighborhoods, not unions of overlapping degree-2 neighborhoods.

### 1.2 Invalid Sampling in `Algorithm 1` Line 96

Line 96 of `Algorithm 1` instructs each $u \in A(G)$ to *independently* sample a uniform neighbor from its block $H$ and match $u$ to that neighbor. Because distinct vertices in $A(G)$ can select the same pseudonode $z \in \widetilde{D}(G)$, this fails to produce a valid matching whenever two vertices collide.

**Exact Collision Probability on $K_{m,m+1}$:** In the complete bipartite graph $K_{m,m+1}$ ($|A|=m$, $|\widetilde{D}|=m+1$, all $s_z=1$), a single valid matching assigns each $u\in A$ to a distinct neighbor in $\widetilde{D}$. There are $(m+1)!$ injective assignments out of $(m+1)^m$ independent uniform draws, so the probability of producing an invalid non-matching is exactly

$$P_{\text{fail}}(K_{m,m+1}) = 1 - \frac{(m+1)!}{(m+1)^m}.$$

| Graph | Exact $P_{\text{fail}}$ (Fraction) | Exact $P_{\text{fail}}$ | Empirical (`10,000` trials) | BvN Repair $P_{\text{fail}}$ |
|---|---:|---:|---:|---:|
| $K_{2,3}$ | `1/3` | `0.333333` | `0.3297` | `0.0000` |
| $K_{3,4}$ | `5/8` | `0.625000` | `0.6248` | `0.0000` |
| $K_{4,5}$ | `101/125` | `0.808000` | `0.8103` | `0.0000` |
| $K_{5,6}$ | `49/54` | `0.907407` | `0.9110` | `0.0000` |

### 1.3 Exact Polynomial-Time Repair: Deficit-Parameterized LP Peeling + BvN Decomposition

1. **Exact Maximin Peeling:** Parameterize the maximin LP by the coverage deficit $u = 1 - \lambda \in [0, 1]$ so each pseudonode constraint reads $-\frac{1}{s_z}\sum_{a\in N^-(z)} P_{az} - u \le -\frac{1}{s_z}$ (avoiding catastrophic float64 cancellation for arbitrarily large $s_z$), solve with `HiGHS`, raise a `ValueError` cleanly when $|A| > |\widetilde{D}|$ or $\deg(a)=0$, and peel isolated pseudonodes directly. At optimality, identify the tight bottleneck block $(S_A, B)$ from positive coverage duals and positive-flow transitive closure, record the normalized fractional block $P_{a,z}$ ($\sum_z P_{az}=1$), remove $(S_A, B)$, and repeat until $G'$ is empty.
2. **Exact Valid Matching Decomposition:** Because the resulting fractional matrix $P \in [0,1]^{|A|\times|\widetilde{D}|}$ satisfies $\sum_z P_{az} = 1$ and $\sum_a P_{az} \le 1$, it lies in the bipartite matching polytope. I decompose $P = \sum_k w_k M_k$ into a convex combination of valid integer matchings $M_k$ via iterative maximum-matching extraction (Birkhoff–von Neumann decomposition) with default iteration budget $\max(2000, (N-1)^2 + 50)$ exceeding the Carathéodory bound. Sampling $M_k$ with probability $w_k$ guarantees **zero collisions** and preserves every vertex's exact marginal coverage probability.

**Verification (`suite2_cks_repair`, `0.537 s`):**
- On the 7-vertex counterexample: `line74_min = 1.0`, `line75_min = 0.5`, `exact_lambda = 0.75`, BvN support size `4`, `0` collisions, maximum marginal error `0.0`.
- Across `50` random Edmonds–Gallai quotient graphs ($|A|\in[3,9]$, $|\widetilde{D}|\in[|A|+1,|A|+5]$, $s_z\in\{1,3,5\}$): `0` total collisions, maximum marginal error `2.942e-15`, and maximum deviation from an independent `HiGHS` global maximin LP `1.110e-16`.
- Adversarial stress checks (close-gap `D_sizes=[1,2001,1,2003]` and huge `s_z=10^9+1`) both return exact error `0.0`, and `200/200` random feasible graphs decompose with max BvN error `1.110e-15` and `0` crashes (`40x40` BvN: support `1448`, max marginal error `1.062e-15`).

---

## Theorem 2: Generalized Cycle+Chain Coverage Loss and Exact $L$-Cycle PoF Separation

### 2.1 Tight Worst-Case Coverage Loss with Cycles $\le L$ and NDD Chains $\le P$

Consider a kidney-exchange graph allowing directed cycles of at most $L$ patient–donor pairs and NDD-initiated chains of at most $P$ patient–donor pairs, and let $M = \max(L, P)$.

- **Chain-vertex bound:** Suppose a fixed pair $v$ sits at position $p_{\text{pos}} \in \{1,\dots,P\}$ along a forced $P$-chain whose remaining $p_{\text{pos}}-1$ vertices each participate in an otherwise-disjoint $M$-structure (cycle or chain of $M$ real pairs). Including $v$ forces removing one $P$-chain and $p_{\text{pos}}-1$ structures of size $M$, yielding net real-pair loss

$$\Delta_{\text{chain}}(p_{\text{pos}}) = P + (p_{\text{pos}} - 1)M - p_{\text{pos}}.$$

This is maximized at $p_{\text{pos}} = P$, giving the exact tight bound

$$\Delta_{\text{chain}}^* = (P - 1)M.$$

- **Cycle-vertex bound:** Placing $v$ in a forced $L$-cycle intersecting $L-1$ otherwise-disjoint $M$-structures removes $(L-1)M$ real pairs and adds $L$, yielding exact net loss

$$\Delta_{\text{cycle}}^* = (L - 1)M - L.$$

For $L = P$, $\Delta_{\text{cycle}}^* = (L-1)^2 - 1 = L^2 - 2L$, strictly below $\Delta_{\text{chain}}^* = (L-1)L$. Both identities were verified symbolically in `SymPy` (`suite1_sympy`). Explicit worst-case gadgets were built and solved to exact optimality with `HiGHS` MILP (`suite3_coverage_and_pof`):

| $(L, P)$ | Vertices (incl. NDDs) | Real Pairs | $\mathrm{OPT}_{\text{free}}$ | $\mathrm{OPT}_{\text{with } v}$ | Actual Loss | Bound $(P-1)M$ |
|---|---:|---:|---:|---:|---:|---:|
| `(3, 3)` | `11` | `10` | `9` | `3` | `6` | `6` |
| `(3, 4)` | `21` | `17` | `16` | `4` | `12` | `12` |
| `(4, 4)` | `18` | `17` | `16` | `4` | `12` | `12` |

*(For `P > L`, the `P - 1` disjoint `M`-structures are NDD-initiated chains, adding `P - 1` extra NDDs — hence `17 + 1 + 3 = 21` total vertices for `(3, 4)`.)*

### 2.2 Exact Price of Fairness Separation on the Generalized $L$-Cycle Gadget

Let $G_L$ be the $((L-1)L + 1)$-vertex gadget containing one central pair $v$ in a single $L$-cycle $C_0$ that intersects $L-1$ pairwise-disjoint $L$-cycles $C_1,\dots,C_{L-1}$ (total $L(L-1)$ non-central pairs). A lottery putting probability $x \in [0,1]$ on $C_0$ and $1-x$ on $\{C_1,\dots,C_{L-1}\}$ gives expected cardinality $U(x) = xL + (1-x)L(L-1)$, utilitarian optimum $U(0) = L(L-1)$, and Price of Fairness

$$\mathrm{PoF}(x) = \frac{U(0) - U(x)}{U(0)} = x \cdot \frac{L - 2}{L - 1}.$$

- **Leximin / Maximin:** Equalizes match probabilities $x = 1-x \implies x_{\mathrm{LM}}^* = \frac{1}{2}$, giving

$$\mathrm{PoF}_{\mathrm{LM}}(L) = \frac{L - 2}{2(L - 1)} \xrightarrow{L\to\infty} \frac{1}{2} = \Theta(1).$$

- **Nash Social Welfare:** Maximizes $\log x + (L-1)^2 \log(1-x)$. Setting the derivative to zero gives the unique optimizer $x_{\mathrm{NW}}^* = \frac{1}{(L-1)^2 + 1}$, hence

$$\mathrm{PoF}_{\mathrm{NW}}(L) = \frac{L - 2}{(L - 1)\bigl((L - 1)^2 + 1\bigr)} = O\!\left(\frac{1}{L^2}\right).$$

- **Exact Separation Ratio:**

$$\frac{\mathrm{PoF}_{\mathrm{LM}}(L)}{\mathrm{PoF}_{\mathrm{NW}}(L)} = \frac{(L - 1)^2 + 1}{2} = \Theta(L^2).$$

| $L$ | $|V|$ | $U(0)$ | Exact $\mathrm{PoF}_{\mathrm{LM}}$ | Numeric LP | Exact $\mathrm{PoF}_{\mathrm{NW}}$ | Numeric Opt | Ratio LM / NW |
|---|---:|---:|---:|---:|---:|---:|---:|
| `3` | `7` | `6` | `0.250000` | `0.250000` | `0.100000` | `0.100000` | `2.5x` |
| `4` | `13` | `12` | `0.333333` | `0.333333` | `0.066667` | `0.066667` | `5.0x` |
| `5` | `21` | `20` | `0.375000` | `0.375000` | `0.044118` | `0.044118` | `8.5x` |
| `6` | `31` | `30` | `0.400000` | `0.400000` | `0.030769` | `0.030769` | `13.0x` |

---

## Theorem 3: Tightened Core Lower Bounds and Exact Disjunctive Cut for `arXiv:2602.10725`

### 3.1 Tightened Pairwise Weak-Core Lower Bound: $\frac{2}{21}|V| - 2$

In `lower.tex` of `arXiv:2602.10725`, Csáji & Nguyen construct $3a$ disjoint $K_3$ cliques and $9a$ disjoint $K_5$ cliques ($|V|=54a$, $n=3$ hospitals), proving that no $3(a-1)$-supplemented weak-core solution exists (line 103: $3a-3 = \frac{1}{18}|V|-3$), though line 105 states the weaker printed headline $d = |V|/54$.

**Tightened Construction ($|V| = 21a$, $n = 3$ hospitals):** Take $2a$ vertex-disjoint $K_3$ cliques (each holding 1 vertex from each hospital) and $3a$ vertex-disjoint $K_5$ cliques, split equally into $a$ cliques of each cyclic composition $(2,2,1)$, $(2,1,2)$, and $(1,2,2)$ across hospitals $\{1,2,3\}$. Then:
- Total vertices: $|V| = 2a\cdot 3 + 3a\cdot 5 = 21a$ ($7a$ per hospital).
- Every pairwise matching leaves at least $1$ vertex unmatched per clique, so total unmatched is $\ge 5a - d$ under $d$ altruistic donors.
- Any single hospital internally matches all even-$K_5$ pairs, leaving $2a + a = 3a$ unmatched ($2a$ in $K_3$, $a$ in the one $K_5$ group where it has size 1).
- Any pair of hospitals leaves $0$ unmatched in $K_3$ and $1$ unmatched in each of the $2a$ cliques where one of the two has odd size, totaling $2a$ unmatched together.

**Proof of Emptiness for $d \le 2a - 2$:** Sort unmatched counts $u_1 \le u_2 \le u_3$. Total unmatched is $u_1 + u_2 + u_3 \ge 5a - (2a - 2) = 3a + 2$. Individual rationality requires $u_1 \le 3a$ and $u_3 \le 3a$.
- Since $u_1 \le u_2 \le u_3$ and $u_1 + u_2 + u_3 \ge 3a + 2$, averaging gives $u_2 + u_3 \ge \lceil \frac{2}{3}(3a+2)\rceil = 2a + 2$. Moreover, $u_2 \ge 1$ (if $u_2 = 0$, then $u_1 = 0$, forcing $u_3 \ge 3a + 2 > 3a$, contradicting individual rationality). Hence both hospitals 2 and 3 have $\ge 1$ unmatched vertex and $u_2 + u_3 \ge 2a + 2$, so they can deviate together to leave $2a$ unmatched — improving **both** strictly!
- At $d^* = 2a - 1$: unmatched vector $(a, a, a+1)$ sums to $3a + 1$, and every pair sum is $\le 2a + 1$, so no pair can strictly improve both members.

The leading constant $\frac{2}{21} \approx 0.09524$ improves the printed $|V|/54$ claim by $\frac{36}{7}\approx 5.14\times$ and the internal $|V|/18$ proof by $\frac{12}{7}\approx 1.71\times$.

| $a$ | $|V| = 21a$ | Tested Empty $d = 2a-2$ | Empty? | Nonempty $d^* = 2a-1$ | Witness $(u_1,u_2,u_3)$ | $d^*/|V|$ |
|---|---:|---:|:---:|---:|---|---:|
| `1` | `21` | `0` | Yes | `1` | `(1, 1, 2)` | `0.0476` |
| `2` | `42` | `2` | Yes | `3` | `(2, 2, 3)` | `0.0714` |
| `3` | `63` | `4` | Yes | `5` | `(3, 3, 4)` | `0.0794` |
| `4` | `84` | `6` | Yes | `7` | `(4, 4, 5)` | `0.0833` |

### 3.2 Strong-Core Lower Bound: $\frac{1}{3}|V| - 1$

On $3a$ balanced $K_3$ cliques ($|V| = 9a$, $n=3$ hospitals), any pair of hospitals matches **all** their vertices internally (0 unmatched), while any grand matching leaves $\ge 3a - d$ unmatched. If $d \le 3a - 1$, some hospital has $\ge 1$ unmatched vertex and forms a strong blocking coalition with another hospital. Exhaustive search confirms emptiness for $d = 3a - 1$ and witness `(0, 0, 0)` at $d^* = 3a$ for $a \in \{1, 2, 3\}$ (`|V| = 9, 18, 27`).

### 3.3 Exact 9-Vertex Witness That Csáji & Nguyen's Aggregate Cut Excludes True Weak-Core Solutions

When solving for a donor-free weak-core exchange via blocking-coalition cuts, if a candidate allocation $\mathbf{b}^t$ is weakly blocked by coalition $S$ with deviation utility vector $\mathbf{d}^S$ ($d_i^S \ge b_i^t + 1$ for all $i \in S$), Csáji & Nguyen add the **aggregate cut**

$$\sum_{i \in S} u_i(\mathbf{x}) \ge \sum_{i \in S} b_i^t + 1.$$

This cut is **unsound** for certifying emptiness: a valid weak-core allocation $\mathbf{u}^*$ may give one member $i \in S$ at least $d_i^S$ while giving another member $j \in S$ strictly less than $b_j^t$, so $\sum_{i \in S} u_i^* < \sum_{i \in S} b_i^t + 1$.

**Exact 9-Vertex, 4-Hospital Counterexample:** Vertex ownership `[0, 0, 0, 1, 1, 1, 2, 2, 3]` and allowed donor-free cycles:

$$\mathcal{C} = \{(0,3),\ (1,4),\ (2,5),\ (0,1,8),\ (2,6,7),\ (6,7)\}.$$

- Candidate packing $\mathbf{b}^1 = [2, 2, 2, 0]$ (disjoint cycles `{(0,3), (1,4), (6,7)}`) is blocked by $S = \{0, 1\}$ with deviation $\mathbf{d}^S = [3, 3, 0, 0]$ (disjoint cycles `{(0,3), (1,4), (2,5)}`).
- **Csáji & Nguyen's aggregate cut:** $u_0 + u_1 \ge 2 + 2 + 1 = 5$.
- **Certified donor-free weak-core allocation:** $\mathbf{u}^* = [3, 0, 2, 1]$ (disjoint cycles `{(0,1,8), (2,6,7)}`). The exact MILP weak-core separator returns `None` (no blocking coalition exists!).
- Yet $u_0^* + u_1^* = 3 < 5$, so the aggregate cut **strictly excludes $\mathbf{u}^*$**.

**Exact Disjunctive Cut (Sound & Complete):** Replace the aggregate cut with

$$\bigvee_{i \in S} \bigl(u_i(\mathbf{x}) \ge d_i^S\bigr) \quad \Longleftrightarrow \quad u_i(\mathbf{x}) \ge d_i^S \zeta_{S,i}\ \ (\forall i\in S),\quad \sum_{i\in S}\zeta_{S,i} \ge 1,\quad \zeta_{S,i}\in\{0,1\}.$$

Every true weak-core allocation must satisfy $u_i^* \ge d_i^S$ for at least one $i\in S$ (otherwise $S$ blocks $\mathbf{u}^*$ with $\mathbf{d}^S$). On the 9-vertex witness, $\mathbf{u}^* = [3,0,2,1]$ satisfies $u_0^* = 3 \ge 3$, so it is **strictly preserved**.

---

## Theorem 4: Failure-Aware Expected-Transplant Engine with Internal 2-Cycle Recourse and Fair Lotteries

### 4.1 Exact Internal 2-Cycle Recourse Formula

In practical registries, a directed 3-cycle $(u,v,w)$ may also contain 1–3 reverse compatibility chords among $\{(v,u),(w,v),(u,w)\}$. If one of the main arcs fails pre-transplant crossmatch, any surviving reciprocal 2-cycle can still be executed as recourse. For a single reverse chord $(v,u)$ with homogeneous arc failure probability $p$, exact enumeration over all realizations (`suite1_sympy`) proves the expected-transplant gain over a bare 3-cycle is

$$\Delta_{\text{recourse}}(p) = 2(1-p)^2\bigl(1 - (1-p)^2\bigr) = 2p(2-p)(1-p)^2.$$

My engine (`enumerate_cycles_and_chains` in [kidney_exchange.py](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/kidney_exchange.py)) computes the exact expected completed transplants for every 2-cycle, every 3-cycle (exact $2^{|E|}$ bitmask enumeration over the 3 main arcs plus all present reverse chords), and every NDD chain up to length 3, with inhomogeneous arc failure probabilities $p_e$.

### 4.2 Registry-Scale Failure-Aware Benchmarks (25 UNOS-Calibrated Steady-State Pools)

Compatibility pools are generated using the Saidman et al. (2006) incompatibility entry filter and UNOS/APKD steady-state sensitization tiers (`PRA` in `{0.10, 0.55, 0.88}` with probabilities `[0.20, 0.25, 0.55]`), `n_pairs = 45`, `n_altruists = 2`, `n_hospitals = 5`, and inhomogeneous arc failure probabilities $p_e \sim U(0.15, 0.40)$ (`suite5_failure_aware_registry`, `18.529 s`):

| Metric | Value (`25` pools) |
|---|---:|
| Mean recourse-eligible 3-cycles per pool | `68.68` |
| Mean planned cardinality — Deterministic | `29.52` |
| Mean planned cardinality — Failure-Aware | `28.20` |
| Mean **expected completed** transplants — Deterministic | `14.6808` |
| Mean **expected completed** transplants — Failure-Aware | `15.8890` |
| **Expected completed transplant gain** | **`+8.23%`** |
| Donor-free weak-core stable (Failure-Aware) | **`25 / 25` (`100.0%`)** |

Failure-aware optimization trades `1.32` planned (fragile) transplants per pool for `+1.2082` **expected completed** transplants (`+8.23%`), while remaining donor-free weak-core stable across all `25/25` audited pools.

### 4.3 Unified Failure-Aware + Fair Lotteries (Maximin vs. Nash)

On `12` pools (`n_pairs = 35`, `n_altruists = 2`, `n_hospitals = 5`, `p_e` in `[0.15, 0.40]`), I solve column-generation single-stage Maximin LP (`objective="maximin"`, maximizing $\min_v q_v$ over coverable pairs, `max_iters=15`) and exact-line-search Frank–Wolfe Nash social welfare lotteries (`scipy.optimize.minimize_scalar` on `[0, 1]`, `max_iters=30`) subject to retaining at least `98%` of maximum failure-aware expected transplants (`suite6_fair_lotteries`, `74.002 s`):

| Mechanism | Mean Exp. Transplants | % of FA Max | Min $q_v$ (Coverable) | Mean High-PRA $q_v$ |
|---|---:|---:|---:|---:|
| Deterministic Max-Cardinality | `10.9273` | `92.79%` | `0.0000` (single matching) | `0.5140` |
| Failure-Aware Max Expected | `11.7761` | `100.00%` | — | — |
| **Failure-Aware + Maximin Lottery** | `11.6375` | `98.82%` | **`0.3639`** | `0.4765` |
| **Failure-Aware + Nash Lottery** | `11.6401` | `98.85%` | **`0.2997`** | `0.4879` |

Both fair lotteries substantially outperform deterministic max-cardinality in expected completed transplants (`+6.50%` Maximin, `+6.52%` Nash) while lifting the worst-off coverable pair's match probability to `0.3639` (Maximin) and `0.2997` (Nash). Notably, because the `98%` expected-transplant floor prioritizes reliability across all coverable pairs, the average match probability restricted solely to high-PRA pairs (`PRA >= 0.75`) is slightly lower than in the deterministic cardinality run (`0.4765` / `0.4879` vs. `0.5140`); explicitly weighting high-PRA priority inside the lottery objective is a straightforward operational extension.

---

## Reproducibility & Files

- Core engine: [kidney_exchange.py](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/kidney_exchange.py)
- 6-suite verification harness: [verify_kidney_exchange.py](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/verify_kidney_exchange.py)
- Raw JSON results (`93.368 s`, exit code `0`): [kidney_exchange_results.json](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/kidney_exchange_results.json)
- Compiled PDF paper: [kidney_exchange_theorems.pdf](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/kidney_exchange_theorems.pdf)
- Outreach drafts (unsent): [OUTREACH_DRAFTS.md](file:///c:/Users/Nikolas/Downloads/Proofs/kidney_exchange/OUTREACH_DRAFTS.md)
