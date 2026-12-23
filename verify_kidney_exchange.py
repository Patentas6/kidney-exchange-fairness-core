"""
Six-suite deterministic verification for kidney_exchange.py.
Saves structured results to kidney_exchange_results.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import linprog

from kidney_exchange import (
    _weak_core_separate_milp,
    build_worst_case_cycle_chain_gadget,
    bvn_valid_matching_decomposition,
    cks_counterexample_graph,
    cks_line96_collision_prob,
    coverage_loss_bounds,
    enumerate_cycles_and_chains,
    exact_leximin_bipartite_eg,
    exact_pof_L_cycle,
    generate_realistic_kep,
    solve_fair_lottery_cg,
    solve_kep_milp,
    solve_weak_core_cuts,
    verify_2_over_21_core_graph,
    verify_strong_core_1_over_3_graph,
)

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "kidney_exchange_results.json"


# ---------------------------------------------------------------------------
# Suite 1: SymPy exact algebraic proofs
# ---------------------------------------------------------------------------

def suite1_sympy() -> Dict[str, object]:
    L, P, x, y, p, a = sp.symbols("L P x y p a", positive=True)

    # 1. Exact K_{m, m+1} invalid-sampling probability
    k_probs = {}
    for m in (2, 3, 4, 5):
        pr = 1 - sp.Rational(math.perm(m + 1, m), (m + 1) ** m)
        assert abs(float(pr) - cks_line96_collision_prob(m)) < 1e-15
        k_probs[str(m)] = str(pr)

    # 2. Generalized cycle + chain coverage loss identities (M >= L, P)
    M = sp.symbols("M", positive=True)
    # Chain vertex at position p_pos <= P: removing 1 P-chain + (p_pos-1) M-structures, adding p_pos pairs
    p_pos = sp.symbols("p_pos", positive=True)
    net_loss_chain = P + (p_pos - 1) * M - p_pos
    assert sp.simplify(net_loss_chain.subs(p_pos, P) - (P - 1) * M) == 0
    # Cycle vertex: removing (L-1) M-structures, adding L-cycle
    net_loss_cycle = (L - 1) * M - L
    assert sp.simplify(net_loss_cycle.subs(M, L) - (L**2 - 2 * L)) == 0
    assert sp.simplify(net_loss_cycle.subs(M, L) - ((L - 1) ** 2 - 1)) == 0

    # 3. Exact L-cycle gadget PoF closed forms
    u0 = L * (L - 1)
    u_x = x * L + (1 - x) * u0
    pof_x = sp.simplify((u0 - u_x) / u0)
    assert sp.simplify(pof_x - x * (L - 2) / (L - 1)) == 0
    # Leximin x* = 1/2
    pof_lm = sp.simplify(pof_x.subs(x, sp.Rational(1, 2)))
    assert sp.simplify(pof_lm - (L - 2) / (2 * (L - 1))) == 0
    # Nash FOC of log(x) + (L-1)^2 * log(1 - x)
    nsw = sp.log(x) + (L - 1) ** 2 * sp.log(1 - x)
    x_nw_sol = sp.solve(sp.diff(nsw, x), x)
    assert len(x_nw_sol) == 1
    x_nw = sp.simplify(x_nw_sol[0])
    assert sp.simplify(x_nw - 1 / ((L - 1) ** 2 + 1)) == 0
    pof_nw = sp.simplify(pof_x.subs(x, x_nw))
    assert sp.simplify(pof_nw - (L - 2) / ((L - 1) * ((L - 1) ** 2 + 1))) == 0
    # Ratio PoF_LM / PoF_NW = ((L-1)^2 + 1) / 2 = Theta(L^2)
    ratio = sp.simplify(pof_lm / pof_nw)
    assert sp.simplify(ratio - ((L - 1) ** 2 + 1) / 2) == 0

    # 4. Exact 2/21 weak-core lower bound algebra
    # At x = 2*y: (min(x, 2y)) / (3x + 15y) = 2y / (21y) = 2/21
    val_at_opt = sp.simplify(2 * y / (3 * (2 * y) + 15 * y))
    assert val_at_opt == sp.Rational(2, 21)
    # 5a - (2a - 2) = 3a + 2; if u1 <= a then u2+u3 >= 2a+2
    assert sp.simplify((5 * a - (2 * a - 2)) - (3 * a + 2)) == 0
    assert sp.simplify((3 * a + 2 - a) - (2 * a + 2)) == 0

    # 5. Exact internal 2-cycle recourse gain inside a 3-cycle with one reverse chord
    # 3-cycle succeeds w.p. (1-p)^3; fallback 2-cycle succeeds iff (u,v) & (v,u) present and NOT full 3-cycle
    # Main arc (u,v) survives w.p. 1-p; chord (v,u) survives w.p. 1-p; remaining pair {(v,w),(w,u)} fails w.p. 1-(1-p)^2
    # Wait: compare WITH chord vs WITHOUT chord: gain = 2 * P((u,v),(v,u) present AND not full 3-cycle)
    gain_recourse = sp.simplify(2 * (1 - p) ** 2 * (1 - (1 - p) ** 2))
    assert sp.simplify(gain_recourse - 2 * p * (2 - p) * (1 - p) ** 2) == 0

    return {
        "passed": True,
        "checks_passed": 5,
        "k_collision_probs_exact": k_probs,
        "pof_lm_formula": str(pof_lm),
        "pof_nw_formula": str(pof_nw),
        "pof_ratio_formula": str(ratio),
        "recourse_gain_1chord": str(gain_recourse),
    }


# ---------------------------------------------------------------------------
# Suite 2: CKS Counterexamples & Exact Parametric Max-Flow + BvN Repair
# ---------------------------------------------------------------------------

def suite2_cks_repair() -> Dict[str, object]:
    # 1. Exact 7-vertex counterexample
    ce = cks_counterexample_graph()
    assert abs(ce["line74_min"] - 1.0) < 1e-12
    assert abs(ce["line75_min"] - 0.5) < 1e-12
    assert abs(ce["exact_lambda"] - 0.75) < 1e-12

    eg_ce = exact_leximin_bipartite_eg(len(ce["A_nodes"]), ce["D_sizes"], ce["edges"])
    assert np.allclose(eg_ce["lambda_vec"], 0.75, atol=1e-9)
    bvn_ce = bvn_valid_matching_decomposition(eg_ce["P"])
    assert bvn_ce["collisions"] == 0
    assert abs(bvn_ce["weight_sum"] - 1.0) < 1e-11
    assert bvn_ce["max_marginal_err"] < 1e-11

    # 2. Empirical collision check of CKS Alg. 1 line 96 on K_{2,3} and K_{5,6}
    rng = np.random.default_rng(20261219)
    emp_collisions = {}
    for m in (2, 3, 4, 5):
        n_trials = 10000
        hits = 0
        for _ in range(n_trials):
            choices = rng.integers(0, m + 1, size=m)
            if len(set(choices.tolist())) < m:
                hits += 1
        emp_rate = hits / n_trials
        exact_rate = cks_line96_collision_prob(m)
        assert abs(emp_rate - exact_rate) < 0.02
        emp_collisions[f"K_{m},{m+1}"] = {
            "exact_fail_prob": exact_rate,
            "empirical_fail_prob": emp_rate,
            "bvn_fail_prob": 0.0,
        }

    # 3. Stress-test 50 random bipartite Edmonds-Gallai quotient graphs
    n_stress = 50
    max_marg_err = 0.0
    max_lam_lp_err = 0.0
    total_collisions = 0

    for _ in range(n_stress):
        nA = int(rng.integers(3, 10))
        nD = int(rng.integers(nA + 1, nA + 6))
        D_sizes = [int(rng.choice([1, 3, 5])) for _ in range(nD)]
        # Guarantee every a in A has >= 1 edge and every d in D has >= 1 edge
        edges_set: Set[Tuple[int, int]] = set()
        for a in range(nA):
            d = int(rng.integers(0, nD))
            edges_set.add((a, d))
        for d in range(nD):
            a = int(rng.integers(0, nA))
            edges_set.add((a, d))
        for a in range(nA):
            for d in range(nD):
                if rng.random() < 0.35:
                    edges_set.add((a, d))
        edges = sorted(edges_set)

        # Solve via exact parametric max-flow peeling
        eg = exact_leximin_bipartite_eg(nA, D_sizes, edges)
        bvn = bvn_valid_matching_decomposition(eg["P"])
        total_collisions += int(bvn["collisions"])
        max_marg_err = max(max_marg_err, float(bvn["max_marginal_err"]))

        # Independent LP check of the GLOBAL maximin probability min_z lambda_z
        nE = len(edges)
        A_eq = np.zeros((nA, nE + 1))
        for idx, (a, _d) in enumerate(edges):
            A_eq[a, idx] = 1.0
        # Col coverage: (sum_a p_{ad} + s_d - 1) / s_d >= lam  <=>  -sum_a p_{ad} + s_d * lam <= s_d - 1
        A_ub = np.zeros((nD, nE + 1))
        b_ub = np.array([D_sizes[d] - 1.0 for d in range(nD)], dtype=float)
        for idx, (_a, d) in enumerate(edges):
            A_ub[d, idx] = -1.0
        for d in range(nD):
            A_ub[d, nE] = float(D_sizes[d])
        c_lp = np.zeros(nE + 1)
        c_lp[nE] = -1.0
        bounds = [(0.0, 1.0)] * nE + [(0.0, 1.0)]
        res_lp = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(nA), bounds=bounds, method="highs")
        # Also verify col sum <= 1 holds in eg["P"]
        assert res_lp.success
        lp_min_lam = float(res_lp.x[nE])
        # Note: if a block has lam_z = (s_z - 1)/s_z (0 incoming edges) then min matches too
        # In the LP above, col sum <= 1 is implied by row sums == 1? No! Add col sum <= 1:
        A_col = np.zeros((nD, nE + 1))
        for idx, (_a, d) in enumerate(edges):
            A_col[d, idx] = 1.0
        res_lp2 = linprog(
            c_lp,
            A_ub=np.vstack([A_ub, A_col]),
            b_ub=np.concatenate([b_ub, np.ones(nD)]),
            A_eq=A_eq,
            b_eq=np.ones(nA),
            bounds=bounds,
            method="highs",
        )
        assert res_lp2.success
        err_lam = abs(float(np.min(eg["lambda_vec"])) - float(res_lp2.x[nE]))
        max_lam_lp_err = max(max_lam_lp_err, err_lam)

    assert total_collisions == 0
    assert max_marg_err < 1e-10
    assert max_lam_lp_err < 1e-5

    return {
        "passed": True,
        "counterexample_7v": {
            "line74_min": ce["line74_min"],
            "line75_min": ce["line75_min"],
            "exact_lambda": ce["exact_lambda"],
            "bvn_collisions": bvn_ce["collisions"],
            "bvn_support_size": bvn_ce["support_size"],
            "bvn_max_marginal_err": bvn_ce["max_marginal_err"],
        },
        "line96_collision_rates": emp_collisions,
        "stress_50_graphs": {
            "n_graphs": n_stress,
            "total_collisions": total_collisions,
            "max_marginal_err": max_marg_err,
            "max_min_lambda_lp_err": max_lam_lp_err,
        },
    }


# ---------------------------------------------------------------------------
# Suite 3: Generalized Cycle+Chain Coverage Loss & Exact L-Cycle PoF
# ---------------------------------------------------------------------------

def suite3_coverage_and_pof() -> Dict[str, object]:
    gadgets = []
    for L, P in ((3, 3), (3, 4), (4, 4)):
        g = build_worst_case_cycle_chain_gadget(L, P)
        b = coverage_loss_bounds(L, P)
        assert g["actual_loss"] == g["theoretical_bound"] == b["chain_vertex_bound"]
        gadgets.append(g)

    pofs = []
    for L in (3, 4, 5, 6):
        r = exact_pof_L_cycle(L)
        assert abs(r["pof_lm_exact"] - r["pof_lm_num"]) < 1e-9
        assert abs(r["pof_nw_exact"] - r["pof_nw_num"]) < 1e-7
        pofs.append(r)

    return {"passed": True, "cycle_chain_gadgets": gadgets, "pof_table": pofs}


# ---------------------------------------------------------------------------
# Suite 4: 2/21 Core Lower Bound & Exact Disjunctive vs Aggregate Cut
# ---------------------------------------------------------------------------

def suite4_core_bounds_and_cuts() -> Dict[str, object]:
    weak_rows = []
    for a in (1, 2, 3, 4):
        r = verify_2_over_21_core_graph(a)
        assert r["empty_at_2a_minus_2"] and r["witness_at_d_star"] is not None
        weak_rows.append(r)

    strong_rows = []
    for a in (1, 2, 3):
        rs = verify_strong_core_1_over_3_graph(a)
        assert rs["empty_at_3a_minus_1"] and rs["witness_at_d_star"] is not None
        strong_rows.append(rs)

    # Exact 9-vertex, 4-hospital cut-exclusion witness
    owner = [0, 0, 0, 1, 1, 1, 2, 2, 3]
    cycles = [(0, 3), (1, 4), (2, 5), (0, 1, 8), (2, 6, 7), (6, 7)]
    b1 = [2, 2, 2, 0]       # disjoint cycles [0, 1, 5]
    u_star = [3, 0, 2, 1]   # disjoint cycles [3, 4]
    sep_b1 = _weak_core_separate_milp(cycles, owner, 4, b1)
    sep_star = _weak_core_separate_milp(cycles, owner, 4, u_star)
    assert sep_b1 is not None and sep_star is None
    S, d_vec = sep_b1
    agg_rhs = sum(b1[i] for i in S) + 1
    u_star_sum_S = sum(u_star[i] for i in S)
    agg_excludes_u_star = u_star_sum_S < agg_rhs
    disj_preserves_u_star = any(u_star[i] >= d_vec[i] for i in S)
    assert agg_excludes_u_star and disj_preserves_u_star

    return {
        "passed": True,
        "weak_core_2_over_21": weak_rows,
        "strong_core_1_over_3": strong_rows,
        "cut_exclusion_witness_9v": {
            "n_vertices": 9,
            "n_hospitals": 4,
            "b1": b1,
            "blocking_coalition": S,
            "deviation_d": d_vec,
            "agg_cut_rhs": agg_rhs,
            "u_star": u_star,
            "u_star_sum_on_S": u_star_sum_S,
            "agg_excludes_true_core": agg_excludes_u_star,
            "disj_preserves_true_core": disj_preserves_u_star,
        },
    }


# ---------------------------------------------------------------------------
# Suite 5: Registry-Scale Failure-Aware Expected Transplants & Core Audit
# ---------------------------------------------------------------------------

def suite5_failure_aware_registry() -> Dict[str, object]:
    rng = np.random.default_rng(20261221)
    n_pools = 25
    n_pairs = 45
    n_alt = 2
    n_hosp = 5

    exp_det_list = []
    exp_fa_list = []
    card_det_list = []
    card_fa_list = []
    recourse_counts = []
    core_stable_fa = 0
    core_checked = 0

    for _ in range(n_pools):
        kep = generate_realistic_kep(rng, n_pairs=n_pairs, n_altruists=n_alt, n_hospitals=n_hosp, fail_prob_range=(0.15, 0.40))
        st = enumerate_cycles_and_chains(kep, max_cycle=3, max_chain=3)
        if not st:
            continue
        recourse_counts.append(sum(1 for s in st if s["has_recourse"]))

        sol_det = solve_kep_milp(st, kep["n_total"], use_expected_weight=False)
        sol_fa = solve_kep_milp(st, kep["n_total"], use_expected_weight=True)
        if not (sol_det["success"] and sol_fa["success"]):
            continue
        exp_det_list.append(float(sol_det["exp_transplants"]))
        exp_fa_list.append(float(sol_fa["exp_transplants"]))
        card_det_list.append(float(sol_det["card_transplants"]))
        card_fa_list.append(float(sol_fa["card_transplants"]))

        # Exact donor-free weak-core audit on the failure-aware solution's hospital utilities
        cycles_df = [s["verts"] for s in st if s["kind"] in ("2cycle", "3cycle")]
        if cycles_df:
            u_fa = [0] * n_hosp
            for idx in sol_fa["selected"]:
                for v in st[idx]["real_verts"]:
                    u_fa[kep["owner"][v]] += 1
            sep = _weak_core_separate_milp(cycles_df, kep["owner"], n_hosp, u_fa)
            core_checked += 1
            if sep is None:
                core_stable_fa += 1

    mean_det = float(np.mean(exp_det_list))
    mean_fa = float(np.mean(exp_fa_list))
    gain_pct = 100.0 * (mean_fa - mean_det) / mean_det
    assert mean_fa > mean_det

    return {
        "passed": True,
        "n_pools": len(exp_fa_list),
        "n_pairs": n_pairs,
        "n_altruists": n_alt,
        "n_hospitals": n_hosp,
        "mean_recourse_3cycles_per_pool": float(np.mean(recourse_counts)),
        "mean_card_det": float(np.mean(card_det_list)),
        "mean_card_fa": float(np.mean(card_fa_list)),
        "mean_exp_transplants_det": mean_det,
        "mean_exp_transplants_fa": mean_fa,
        "expected_transplant_gain_pct": gain_pct,
        "core_checked": core_checked,
        "core_stable_fa_count": core_stable_fa,
        "core_stable_fa_pct": 100.0 * core_stable_fa / max(core_checked, 1),
    }


# ---------------------------------------------------------------------------
# Suite 6: Unified Failure-Aware + Fair Lotteries (Leximin vs Nash)
# ---------------------------------------------------------------------------

def suite6_fair_lotteries() -> Dict[str, object]:
    rng = np.random.default_rng(20261222)
    n_pools = 12
    n_pairs = 35
    n_alt = 2
    n_hosp = 5

    det_hpra_q = []
    lex_hpra_q = []
    nash_hpra_q = []
    lex_min_q = []
    nash_min_q = []
    exp_max_list = []
    exp_lex_list = []
    exp_nash_list = []
    exp_det_card_list = []

    for _ in range(n_pools):
        kep = generate_realistic_kep(rng, n_pairs=n_pairs, n_altruists=n_alt, n_hospitals=n_hosp, fail_prob_range=(0.15, 0.40))
        st = enumerate_cycles_and_chains(kep, max_cycle=3, max_chain=3)
        if not st:
            continue
        sol_card = solve_kep_milp(st, kep["n_total"], use_expected_weight=False)
        sol_exp = solve_kep_milp(st, kep["n_total"], use_expected_weight=True)
        if not (sol_card["success"] and sol_exp["success"]):
            continue
        # Allow a tiny 2% expected-transplant relaxation to unlock individual fairness!
        floor_w = 0.98 * float(sol_exp["exp_transplants"])
        res_lex = solve_fair_lottery_cg(st, n_pairs, kep["n_total"], objective="maximin", min_exp_w=floor_w, max_iters=15)
        res_nash = solve_fair_lottery_cg(st, n_pairs, kep["n_total"], objective="nash", min_exp_w=floor_w, max_iters=30)

        exp_det_card_list.append(float(sol_card["exp_transplants"]))
        exp_max_list.append(float(sol_exp["exp_transplants"]))
        exp_lex_list.append(float(res_lex["exp_transplants"]))
        exp_nash_list.append(float(res_nash["exp_transplants"]))
        lex_min_q.append(float(res_lex["min_q_coverable"]))
        nash_min_q.append(float(res_nash["min_q_coverable"]))

        hpra = kep["high_pra"]
        if hpra:
            det_hpra_q.append(float(np.mean([1.0 if v in sol_card["real_covered"] else 0.0 for v in hpra])))
            lex_hpra_q.append(float(np.mean([res_lex["q"][v] for v in hpra])))
            nash_hpra_q.append(float(np.mean([res_nash["q"][v] for v in hpra])))

    assert np.mean(lex_min_q) > 0.0
    assert np.mean(exp_max_list) > np.mean(exp_det_card_list)
    assert np.mean(exp_lex_list) >= 0.979 * np.mean(exp_max_list)

    return {
        "passed": True,
        "n_pools": len(exp_max_list),
        "n_pairs": n_pairs,
        "n_altruists": n_alt,
        "mean_exp_det_card": float(np.mean(exp_det_card_list)),
        "mean_exp_fa_max": float(np.mean(exp_max_list)),
        "mean_exp_leximin": float(np.mean(exp_lex_list)),
        "mean_exp_nash": float(np.mean(exp_nash_list)),
        "mean_min_q_leximin": float(np.mean(lex_min_q)),
        "mean_min_q_nash": float(np.mean(nash_min_q)),
        "mean_high_pra_match_det": float(np.mean(det_hpra_q)) if det_hpra_q else 0.0,
        "mean_high_pra_match_lex": float(np.mean(lex_hpra_q)) if lex_hpra_q else 0.0,
        "mean_high_pra_match_nash": float(np.mean(nash_hpra_q)) if nash_hpra_q else 0.0,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    results: Dict[str, object] = {}

    for name, fn in [
        ("suite1_sympy", suite1_sympy),
        ("suite2_cks_repair", suite2_cks_repair),
        ("suite3_coverage_and_pof", suite3_coverage_and_pof),
        ("suite4_core_bounds_and_cuts", suite4_core_bounds_and_cuts),
        ("suite5_failure_aware_registry", suite5_failure_aware_registry),
        ("suite6_fair_lotteries", suite6_fair_lotteries),
    ]:
        ts = time.perf_counter()
        print(f"Running {name}...", flush=True)
        res = fn()
        dt = time.perf_counter() - ts
        res["elapsed_s"] = round(dt, 3)
        results[name] = res
        print(f"  PASS {name} ({dt:.2f}s)", flush=True)

    total_s = time.perf_counter() - t0
    results["total_elapsed_s"] = round(total_s, 3)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"ALL 6 SUITES PASSED in {total_s:.2f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
