"""
Core SOTA verification tests.

Users provide:
  - A formula function: f(E, S, U, C, R, M) -> float
  - Data: per-metric results and cross-instance transfer pairs

Each test returns {"test": str, "passed": bool, ...}.
"""

import numpy as np
from scipy.stats import spearmanr


def safe_spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    rho, p = spearmanr(x, y)
    return (float(rho) if np.isfinite(rho) else 0.0, float(p))


# ──────────────────────────────────────────────────────────────
# Test 1: Combined Score
# ──────────────────────────────────────────────────────────────

def test_combined_score(data, formula_key="B_formula"):
    """
    Product-combined ranking across all metrics.

    For each candidate, take the product of its formula score across every
    metric instance.  Compare the resulting ranking against ground-truth
    (product of E values) via Spearman ρ.

    Pass: ρ > 0.5
    """
    per_metric = data["per_metric"]
    metrics = list(per_metric.keys())
    names = sorted({r["name"] for results in per_metric.values() for r in results})

    combined_formula = {}
    combined_E = {}
    for name in names:
        f_scores, e_scores = [], []
        for mf in metrics:
            r = next((x for x in per_metric[mf] if x["name"] == name), None)
            if r:
                f_scores.append(r[formula_key])
                e_scores.append(r["E"])
        combined_formula[name] = float(np.prod(f_scores)) if f_scores else 0.0
        combined_E[name] = float(np.prod(e_scores)) if e_scores else 0.0

    f_vals = np.array([combined_formula[n] for n in names])
    e_vals = np.array([combined_E[n] for n in names])

    rho, p = safe_spearman(f_vals, e_vals)
    top_f = set(np.array(names)[np.argsort(-f_vals)[:5]])
    top_e = set(np.array(names)[np.argsort(-e_vals)[:5]])

    passed = rho > 0.5
    print(f"[{'PASS' if passed else 'FAIL'}] Combined score: ρ={rho:.4f}, top-5 overlap={len(top_f & top_e)}/5")
    return {"test": "combined_score", "rho": rho, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 2: Robustness
# ──────────────────────────────────────────────────────────────

def test_robustness(data, formula_fn, formula_key="B_formula", n_perturbations=50):
    """
    Perturbation robustness at multiple noise levels.

    Adds Gaussian noise to each input variable and checks whether the
    formula's correlation with ground-truth flips sign.

    Pass: sign-flip rate < 5 % at ALL noise levels (σ = 0.01 … 0.20)
    """
    per_metric = data["per_metric"]
    metrics = list(per_metric.keys())
    noise_levels = [0.01, 0.05, 0.10, 0.20]
    results = []

    for noise_std in noise_levels:
        sign_flips = 0
        total = 0
        for mf in metrics:
            metric_results = per_metric[mf]
            gt = np.array([r["E"] for r in metric_results])
            B_clean = np.array([r[formula_key] for r in metric_results])
            rho_clean, _ = safe_spearman(B_clean, gt)

            for _ in range(n_perturbations):
                E_p = np.array([r["E"] for r in metric_results]) + np.random.normal(0, noise_std, len(metric_results))
                S_p = np.array([r.get("S", r["E"]) for r in metric_results]) + np.random.normal(0, noise_std, len(metric_results))
                U_p = np.array([r.get("U", 1.0) for r in metric_results]) + np.random.normal(0, noise_std, len(metric_results))
                R_p = np.abs(np.array([r.get("R", 0.01) for r in metric_results]) + np.random.normal(0, noise_std, len(metric_results)))
                C_val = metric_results[0].get("C", 0.5)
                M_vals = np.array([r.get("M", 0) for r in metric_results])

                E_p = np.clip(E_p, 0, 1)
                S_p = np.clip(S_p, 0, 1)
                R_p = np.clip(R_p, 1e-6, 1)

                B_pert = np.array([formula_fn(E_p[i], S_p[i], U_p[i], C_val, R_p[i], M_vals[i])
                                   for i in range(len(metric_results))])
                rho_pert, _ = safe_spearman(B_pert, gt)
                total += 1
                if rho_clean > 0 and rho_pert < 0:
                    sign_flips += 1

        flip_rate = sign_flips / total
        results.append({"noise": noise_std, "sign_flip_rate": flip_rate})
        print(f"  noise={noise_std:.2f}: sign_flip_rate={flip_rate:.2%}")

    passed = all(r["sign_flip_rate"] < 0.05 for r in results)
    print(f"[{'PASS' if passed else 'FAIL'}] Robustness")
    return {"test": "robustness", "results": results, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 3: Gradient / Monotonicity
# ──────────────────────────────────────────────────────────────

def test_gradients(formula_fn, hard_gate_threshold=0.5):
    """
    Numerical partial-derivative checks across a grid of inputs.

    Expected signs:
      ∂B/∂E > 0, ∂B/∂S > 0, ∂B/∂U > 0, ∂B/∂R < 0, ∂B/∂M < 0
    Hard gate: B = 0 when E < threshold.

    Pass: 100 % of checks pass
    """
    eps = 1e-6
    n_pass = 0
    n_total = 0

    # ∂B/∂E > 0
    for E in np.linspace(hard_gate_threshold + eps, 1.0, 20):
        for S, U, C, R, M in [(0.5, 1.0, 0.5, 0.01, 0), (1.0, 0.5, 1.0, 0.1, 1)]:
            dB = formula_fn(E + eps, S, U, C, R, M) - formula_fn(E - eps, S, U, C, R, M)
            n_total += 1
            if dB > -1e-15:
                n_pass += 1

    # ∂B/∂S > 0
    for S in np.linspace(eps, 1.0, 20):
        for E in [0.6, 0.8, 1.0]:
            dB = formula_fn(E, S + eps, 1.0, 0.5, 0.01, 0) - formula_fn(E, S - eps, 1.0, 0.5, 0.01, 0)
            n_total += 1
            if dB > -1e-15:
                n_pass += 1

    # ∂B/∂U > 0
    for U in np.linspace(0.0, 2.0, 20):
        dB = formula_fn(0.8, 0.5, U + eps, 0.5, 0.01, 0) - formula_fn(0.8, 0.5, U - eps, 0.5, 0.01, 0)
        n_total += 1
        if dB > -1e-15:
            n_pass += 1

    # ∂B/∂R < 0
    for R in np.linspace(0.001, 1.0, 20):
        dB = formula_fn(0.8, 0.5, 1.0, 0.5, R + eps, 0) - formula_fn(0.8, 0.5, 1.0, 0.5, R - eps, 0)
        n_total += 1
        if dB < 1e-15:
            n_pass += 1

    # ∂B/∂M < 0
    for M in range(5):
        dB = formula_fn(0.8, 0.5, 1.0, 0.5, 0.01, M + 1) - formula_fn(0.8, 0.5, 1.0, 0.5, 0.01, M)
        n_total += 1
        if dB < 1e-15:
            n_pass += 1

    # Hard gate
    for E in np.linspace(0.0, hard_gate_threshold - 0.01, 10):
        val = formula_fn(E, 1.0, 1.0, 1.0, 0.01, 0)
        n_total += 1
        if val == 0.0:
            n_pass += 1

    pct = 100 * n_pass / n_total
    passed = n_pass == n_total
    print(f"[{'PASS' if passed else 'FAIL'}] Gradients: {n_pass}/{n_total} ({pct:.1f}%)")
    return {"test": "gradients", "n_pass": n_pass, "n_total": n_total, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 4: Baseline Comparison
# ──────────────────────────────────────────────────────────────

def test_baseline_comparison(data, formula_key="B_formula"):
    """
    Compare formula ranking against random and reverse baselines.

    Pass: beats random AND reverse on ALL metric instances
    """
    per_metric = data["per_metric"]
    metrics = list(per_metric.keys())
    np.random.seed(42)
    beats_random = 0
    beats_reverse = 0

    for mf in metrics:
        results = per_metric[mf]
        gt = np.array([r["E"] for r in results])
        B_vals = np.array([r[formula_key] for r in results])

        rho_B, _ = safe_spearman(B_vals, gt)
        rho_random = np.mean([safe_spearman(gt[np.random.permutation(len(gt))], gt)[0]
                              for _ in range(100)])
        rho_reverse, _ = safe_spearman(-gt, gt)

        if abs(rho_B) > abs(rho_random):
            beats_random += 1
        if abs(rho_B) > abs(rho_reverse):
            beats_reverse += 1

    n = len(metrics)
    passed = beats_random == n and beats_reverse == n
    print(f"[{'PASS' if passed else 'FAIL'}] Baseline: beats_random={beats_random}/{n}, beats_reverse={beats_reverse}/{n}")
    return {"test": "baseline", "beats_random": beats_random, "beats_reverse": beats_reverse, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 5: Axiom Checks
# ──────────────────────────────────────────────────────────────

def test_axioms(formula_fn, hard_gate_threshold=0.5):
    """
    Verify structural properties:
      - Maximum at (E=1, S=1, U=1, C→∞, R→0, M=0)
      - Hard gate fires below threshold
      - Monotone in E above threshold

    Pass: all axioms satisfied
    """
    failures = []

    B_max = formula_fn(1.0, 1.0, 1.0, 100.0, 1e-10, 0)
    for E in [0.8, 0.9]:
        B_other = formula_fn(E, 0.5, 1.0, 100.0, 1e-10, 0)
        if B_other >= B_max:
            failures.append(f"B({E},0.5,...) >= B(1,1,...)")

    for E in [0.0, 0.3, 0.49]:
        if formula_fn(E, 1.0, 1.0, 1.0, 0.01, 0) != 0.0:
            failures.append(f"B(E={E}) ≠ 0")

    prev = -np.inf
    for E in np.linspace(hard_gate_threshold + 0.01, 1.0, 50):
        val = formula_fn(E, 0.5, 1.0, 0.5, 0.01, 0)
        if val < prev - 1e-12:
            failures.append(f"Non-monotone at E={E}")
        prev = val

    passed = len(failures) == 0
    print(f"[{'PASS' if passed else 'FAIL'}] Axioms: {len(failures)} failures")
    return {"test": "axioms", "n_failures": len(failures), "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 6: Cross-Instance Transfer
# ──────────────────────────────────────────────────────────────

def test_cross_instance(data, formula_key="rho_formula", e_key="rho_E"):
    """
    Measure formula on easy instances, predict quality on hard instances.
    Compare against raw quality score alone.

    Pass: formula beats E in > 30 % of transfer pairs
    """
    cross = data.get("cross_instance", [])
    if not cross:
        print("[FAIL] Cross-instance: no data")
        return {"test": "cross_instance", "passed": False}

    wins = 0
    n = len(cross)
    for c in cross:
        rho_f = c.get(formula_key, c.get("rho_v2", 0))
        rho_e = c.get(e_key, c.get("rho_E", 0))
        if abs(rho_f) > abs(rho_e):
            wins += 1

    passed = wins / n > 0.3
    print(f"[{'PASS' if passed else 'FAIL'}] Cross-instance: formula beats E in {wins}/{n} pairs")
    return {"test": "cross_instance", "wins": wins, "n_pairs": n, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────

VERDICT_LABELS = {
    6: "SOTA",
    5: "Near-SOTA",
    4: "Promising",
    3: "Framework",
}


def run_all(data, formula_fn, hard_gate_threshold=0.5):
    """Run the full 6-test verification suite."""
    print("=" * 60)
    print("SOTA VERIFICATION SUITE")
    print("=" * 60)

    results = [
        test_combined_score(data),
        test_robustness(data, formula_fn),
        test_gradients(formula_fn, hard_gate_threshold),
        test_baseline_comparison(data),
        test_axioms(formula_fn, hard_gate_threshold),
        test_cross_instance(data),
    ]

    n_pass = sum(1 for r in results if r["passed"])
    n_total = len(results)

    print(f"\n{'=' * 60}")
    print(f"VERDICT: {n_pass}/{n_total} tests passed")
    label = VERDICT_LABELS.get(n_pass, "Not viable")
    print(f"Rating: {label}")
    print(f"{'=' * 60}")

    return results
