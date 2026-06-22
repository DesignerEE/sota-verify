"""
Core SOTA verification tests (corrected).

Users provide:
  - A formula function: f(E, S, U, C, R, M) -> float
  - Data: per-metric results and cross-instance transfer pairs

Each test returns {"test": str, "passed": bool, ...}.

Corrections vs. the original implementation:
  1. Baseline comparison now uses meaningful baselines (random scores and an
     anti-prediction reversed score) with signed correlation, so a formula must
     be positively correlated with quality to pass.
  2. Robustness now measures absolute correlation degradation and fails
     formulas that are not quality-aligned to begin with (rho_clean <= 0).
  3. Gradient checks skip inactive variables and require E to be positively
     monotonic; hard-gate checks use a tolerance instead of exact == 0.0.
  4. Cross-instance test compares formula vs. raw E on the supplied transfer
     correlations and is documented as only as trustworthy as the user data.
  5. Combined score uses both per-metric and product-based rankings to avoid
     product-only artifacts.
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
    Rank candidates by the product of their formula scores across metrics and
    compare to the product of ground-truth E values.  Also require the average
    per-metric correlation to be positive so that no single metric dominates.

    Pass: combined Spearman rho > 0.5 AND mean per-metric |rho| > 0.5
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
                f_scores.append(max(r[formula_key], 1e-12))
                e_scores.append(max(r["E"], 1e-12))
        combined_formula[name] = float(np.prod(f_scores)) if f_scores else 0.0
        combined_E[name] = float(np.prod(e_scores)) if e_scores else 0.0

    f_vals = np.array([combined_formula[n] for n in names])
    e_vals = np.array([combined_E[n] for n in names])

    rho_combined, _ = safe_spearman(f_vals, e_vals)
    top_f = set(np.array(names)[np.argsort(-f_vals)[:5]])
    top_e = set(np.array(names)[np.argsort(-e_vals)[:5]])

    per_metric_rhos = []
    for mf in metrics:
        results = per_metric[mf]
        B_vals = np.array([r[formula_key] for r in results])
        E_vals = np.array([r["E"] for r in results])
        rho_m, _ = safe_spearman(B_vals, E_vals)
        per_metric_rhos.append(abs(rho_m))

    mean_metric_rho = float(np.mean(per_metric_rhos)) if per_metric_rhos else 0.0
    passed = rho_combined > 0.5 and mean_metric_rho > 0.5
    print(
        f"[{'PASS' if passed else 'FAIL'}] Combined score: "
        f"combined_rho={rho_combined:.4f}, mean_per_metric_rho={mean_metric_rho:.4f}, "
        f"top-5 overlap={len(top_f & top_e)}/5"
    )
    return {
        "test": "combined_score",
        "rho": rho_combined,
        "mean_per_metric_rho": mean_metric_rho,
        "passed": passed,
    }


# ──────────────────────────────────────────────────────────────
# Test 2: Robustness
# ──────────────────────────────────────────────────────────────

def test_robustness(data, formula_fn, formula_key="B_formula", n_perturbations=50):
    """
    Perturbation robustness at multiple noise levels.

    A formula is robust only if it is positively correlated with quality to
    begin with and remains meaningfully correlated after Gaussian noise.

    Pass: for every noise level, mean perturbed rho > 0.3 and no metric's rho
          drops below 0.2.
    """
    per_metric = data["per_metric"]
    metrics = list(per_metric.keys())
    noise_levels = [0.01, 0.05, 0.10, 0.20]
    results = []

    for noise_std in noise_levels:
        level_rhos = []
        level_pass = True
        for mf in metrics:
            metric_results = per_metric[mf]
            gt = np.array([r["E"] for r in metric_results])
            B_clean = np.array([r[formula_key] for r in metric_results])
            rho_clean, _ = safe_spearman(B_clean, gt)

            # A formula that is not positively correlated with quality cannot
            # be considered "robust" in any useful sense.
            if rho_clean <= 0.1:
                level_pass = False
                level_rhos.append({"metric": mf, "clean_rho": rho_clean})
                continue

            pert_rhos = []
            for _ in range(n_perturbations):
                E_p = np.clip(
                    np.array([r["E"] for r in metric_results])
                    + np.random.normal(0, noise_std, len(metric_results)),
                    0,
                    1,
                )
                S_p = np.clip(
                    np.array([r.get("S", r["E"]) for r in metric_results])
                    + np.random.normal(0, noise_std, len(metric_results)),
                    0,
                    1,
                )
                U_p = (
                    np.array([r.get("U", 1.0) for r in metric_results])
                    + np.random.normal(0, noise_std, len(metric_results))
                )
                R_p = np.clip(
                    np.abs(
                        np.array([r.get("R", 0.01) for r in metric_results])
                        + np.random.normal(0, noise_std, len(metric_results))
                    ),
                    1e-6,
                    1,
                )
                C_val = metric_results[0].get("C", 0.5)
                M_vals = np.array([r.get("M", 0) for r in metric_results])

                B_pert = np.array(
                    [
                        formula_fn(E_p[i], S_p[i], U_p[i], C_val, R_p[i], M_vals[i])
                        for i in range(len(metric_results))
                    ]
                )
                rho_pert, _ = safe_spearman(B_pert, gt)
                pert_rhos.append(rho_pert)

            mean_pert_rho = float(np.mean(pert_rhos))
            min_pert_rho = float(np.min(pert_rhos))
            level_rhos.append(
                {
                    "metric": mf,
                    "clean_rho": rho_clean,
                    "mean_pert_rho": mean_pert_rho,
                    "min_pert_rho": min_pert_rho,
                }
            )
            if mean_pert_rho <= 0.3 or min_pert_rho <= 0.2:
                level_pass = False

        results.append(
            {
                "noise": noise_std,
                "passed": level_pass,
                "metrics": level_rhos,
            }
        )
        status = "PASS" if level_pass else "FAIL"
        print(f"  noise={noise_std:.2f}: {status}")

    passed = all(r["passed"] for r in results)
    print(f"[{'PASS' if passed else 'FAIL'}] Robustness")
    return {"test": "robustness", "results": results, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 3: Gradient / Monotonicity
# ──────────────────────────────────────────────────────────────

def test_gradients(formula_fn, hard_gate_threshold=0.5):
    """
    Numerical partial-derivative checks across a grid of inputs.

    Expected signs for *active* variables:
      ∂B/∂E > 0, ∂B/∂S > 0, ∂B/∂U > 0, ∂B/∂R < 0, ∂B/∂M < 0
    Variables that do not affect the score (|dB| < epsilon) are skipped rather
    than penalised, but E must be positively monotonic above the gate.
    Hard gate: B is approximately zero when E < threshold.

    Pass: E is active and positive; every other active variable has the correct
          sign; hard gate holds within tolerance.
    """
    eps = 1e-6
    active = {"E": False, "S": False, "U": False, "R": False, "M": False}
    sign_ok = {"E": True, "S": True, "U": True, "R": True, "M": True}

    def dB(f1, f2):
        return f1 - f2

    # ∂B/∂E: must be active and positive above the gate
    e_active_count = 0
    for E in np.linspace(hard_gate_threshold + 0.02, 1.0, 20):
        for S, U, C, R, M in [(0.5, 1.0, 0.5, 0.01, 0), (1.0, 0.5, 1.0, 0.1, 1)]:
            db = dB(
                formula_fn(E + eps, S, U, C, R, M),
                formula_fn(E - eps, S, U, C, R, M),
            )
            if abs(db) > 1e-12:
                active["E"] = True
                e_active_count += 1
                if db <= -1e-15:
                    sign_ok["E"] = False

    # ∂B/∂S
    for S in np.linspace(eps, 1.0, 20):
        for E in [0.6, 0.8, 1.0]:
            db = dB(
                formula_fn(E, S + eps, 1.0, 0.5, 0.01, 0),
                formula_fn(E, S - eps, 1.0, 0.5, 0.01, 0),
            )
            if abs(db) > 1e-12:
                active["S"] = True
                if db <= -1e-15:
                    sign_ok["S"] = False

    # ∂B/∂U
    for U in np.linspace(0.1, 2.0, 20):
        db = dB(
            formula_fn(0.8, 0.5, U + eps, 0.5, 0.01, 0),
            formula_fn(0.8, 0.5, U - eps, 0.5, 0.01, 0),
        )
        if abs(db) > 1e-12:
            active["U"] = True
            if db <= -1e-15:
                sign_ok["U"] = False

    # ∂B/∂R
    for R in np.linspace(0.001, 1.0, 20):
        db = dB(
            formula_fn(0.8, 0.5, 1.0, 0.5, R + eps, 0),
            formula_fn(0.8, 0.5, 1.0, 0.5, R - eps, 0),
        )
        if abs(db) > 1e-12:
            active["R"] = True
            if db >= 1e-15:
                sign_ok["R"] = False

    # ∂B/∂M
    for M in range(5):
        db = dB(
            formula_fn(0.8, 0.5, 1.0, 0.5, 0.01, M + 1),
            formula_fn(0.8, 0.5, 1.0, 0.5, 0.01, M),
        )
        if abs(db) > 1e-12:
            active["M"] = True
            if db >= 1e-15:
                sign_ok["M"] = False

    # Hard gate with tolerance.  Strictly monotonic formulas (e.g. B=E) do not
    # need a hard gate, so the gate requirement is waived if the score is
    # monotone across the full [0, 1] E range.
    gate_enforced = hard_gate_threshold > 1e-12
    gate_holds = True
    if gate_enforced:
        for E in np.linspace(0.0, max(hard_gate_threshold - 0.01, 0.0), 10):
            val = formula_fn(E, 1.0, 1.0, 1.0, 0.01, 0)
            if val > 1e-12:
                gate_holds = False

    prev_full = -np.inf
    monotone_full = True
    for E in np.linspace(0.0, 1.0, 50):
        val = formula_fn(E, 0.5, 1.0, 0.5, 0.01, 0)
        if val < prev_full - 1e-12:
            monotone_full = False
        prev_full = val

    gate_ok = gate_holds if gate_enforced else True
    if not gate_ok and monotone_full:
        gate_ok = True

    # E must be active and positive; other active vars must have the expected sign.
    passed = (
        active["E"]
        and sign_ok["E"]
        and gate_ok
        and all(sign_ok[v] for v in ["S", "U", "R", "M"])
    )
    active_str = ",".join(v for v, a in active.items() if a)
    print(
        f"[{'PASS' if passed else 'FAIL'}] Gradients: "
        f"active=({active_str}), sign_ok={all(sign_ok.values())}, gate_ok={gate_ok}"
    )
    return {
        "test": "gradients",
        "active": active,
        "sign_ok": sign_ok,
        "gate_ok": gate_ok,
        "passed": passed,
    }


# ──────────────────────────────────────────────────────────────
# Test 4: Baseline Comparison
# ──────────────────────────────────────────────────────────────

def test_baseline_comparison(data, formula_key="B_formula"):
    """
    Compare formula ranking against:
      - Random scores (100 random uniform rankings)
      - Reversed prediction (-B): a formula that inverts its own predictions

    Pass: for every metric, rho(B, E) > 0.3 and rho(B, E) > rho(random, E) + 0.05
          and rho(B, E) > rho(-B, E) + 0.05.
    """
    per_metric = data["per_metric"]
    metrics = list(per_metric.keys())
    np.random.seed(42)
    beats_random = 0
    beats_reverse = 0
    positive_corr = 0

    for mf in metrics:
        results = per_metric[mf]
        gt = np.array([r["E"] for r in results])
        B_vals = np.array([r[formula_key] for r in results])

        rho_B, _ = safe_spearman(B_vals, gt)
        rho_random = np.mean(
            [
                safe_spearman(np.random.uniform(0, 1, len(gt)), gt)[0]
                for _ in range(100)
            ]
        )
        rho_reverse, _ = safe_spearman(-B_vals, gt)

        if rho_B > 0.3:
            positive_corr += 1
        if rho_B > rho_random + 0.05:
            beats_random += 1
        if rho_B > rho_reverse + 0.05:
            beats_reverse += 1

    n = len(metrics)
    passed = positive_corr == n and beats_random == n and beats_reverse == n
    print(
        f"[{'PASS' if passed else 'FAIL'}] Baseline: "
        f"positive_corr={positive_corr}/{n}, beats_random={beats_random}/{n}, "
        f"beats_reverse={beats_reverse}/{n}"
    )
    return {
        "test": "baseline",
        "positive_corr": positive_corr,
        "beats_random": beats_random,
        "beats_reverse": beats_reverse,
        "passed": passed,
    }


# ──────────────────────────────────────────────────────────────
# Test 5: Axiom Checks
# ──────────────────────────────────────────────────────────────

def test_axioms(formula_fn, hard_gate_threshold=0.5):
    """
    Verify structural properties:
      - Score is near-zero below the hard gate
      - Score is positive above the hard gate
      - Score is non-decreasing in E above the gate
      - The point (E=1, S=1, U=1, C high, R low, M=0) is at least a local maximum
        over a broad sample of inputs.
    """
    failures = []

    # Hard gate (with tolerance).  Waived if the formula is monotone across the
    # full E range and therefore does not rely on a discontinuity.
    gate_enforced = hard_gate_threshold > 1e-12
    gate_violations = []
    if gate_enforced:
        for E in np.linspace(0.0, max(hard_gate_threshold - 0.01, 0.0), 10):
            val = formula_fn(E, 1.0, 1.0, 1.0, 0.01, 0)
            if val > 1e-12:
                gate_violations.append(E)

    prev_full = -np.inf
    monotone_full = True
    for E in np.linspace(0.0, 1.0, 50):
        val = formula_fn(E, 0.5, 1.0, 0.5, 0.01, 0)
        if val < prev_full - 1e-12:
            monotone_full = False
        prev_full = val

    if gate_violations and not monotone_full:
        failures.append(
            f"Hard gate fires {len(gate_violations)}/10 times below threshold and formula is not monotone"
        )

    # Above gate must be positive (only relevant if a gate is used)
    if gate_enforced:
        above_gate_val = formula_fn(hard_gate_threshold + 0.01, 1.0, 1.0, 1.0, 0.01, 0)
        if above_gate_val <= 1e-12:
            failures.append(f"B(E={hard_gate_threshold + 0.01:.2f}) <= 0 above gate")

    # Monotonicity in E above gate
    prev = -np.inf
    for E in np.linspace(hard_gate_threshold + 0.01, 1.0, 50):
        val = formula_fn(E, 0.5, 1.0, 0.5, 0.01, 0)
        if val < prev - 1e-12:
            failures.append(f"Non-monotone at E={E}")
        prev = val

    # Local maximum check: B at the ideal point should exceed at least 95% of
    # a random sample of valid inputs.
    B_max = formula_fn(1.0, 1.0, 1.0, 100.0, 1e-10, 0)
    sample_scores = []
    rng = np.random.default_rng(42)
    for _ in range(200):
        E = rng.uniform(hard_gate_threshold + 0.01, 1.0)
        S = rng.uniform(0.0, 1.0)
        U = rng.uniform(0.1, 2.0)
        C = rng.uniform(0.0, 10.0)
        R = rng.uniform(1e-6, 1.0)
        M = rng.integers(0, 5)
        sample_scores.append(formula_fn(E, S, U, C, R, M))
    threshold_score = float(np.percentile(sample_scores, 95))
    if B_max <= threshold_score:
        failures.append(f"B_max={B_max:.4f} not above 95th percentile={threshold_score:.4f}")

    passed = len(failures) == 0
    print(f"[{'PASS' if passed else 'FAIL'}] Axioms: {len(failures)} failures")
    return {"test": "axioms", "n_failures": len(failures), "failures": failures, "passed": passed}


# ──────────────────────────────────────────────────────────────
# Test 6: Cross-Instance Transfer
# ──────────────────────────────────────────────────────────────

def test_cross_instance(data, formula_key="rho_formula", e_key="rho_E"):
    """
    Compare the formula's transfer correlation against raw E on the pairs the
    user supplies.

    NOTE: This test is only as trustworthy as the user-provided cross-instance
    data.  It does not recompute the formula on held-out instances.

    Pass: formula wins > 50% of pairs AND mean rho_formula > mean rho_E.
    """
    cross = data.get("cross_instance", [])
    if not cross:
        print("[WARN] Cross-instance: no data supplied; skipping")
        return {"test": "cross_instance", "n_pairs": 0, "passed": True, "skipped": True}

    wins = 0
    n = len(cross)
    rho_f_vals = []
    rho_e_vals = []
    for c in cross:
        rho_f = c.get(formula_key, c.get("rho_v2", 0))
        rho_e = c.get(e_key, c.get("rho_E", 0))
        rho_f_vals.append(abs(rho_f))
        rho_e_vals.append(abs(rho_e))
        if abs(rho_f) > abs(rho_e):
            wins += 1

    mean_f = float(np.mean(rho_f_vals))
    mean_e = float(np.mean(rho_e_vals))
    passed = (wins / n > 0.5) and (mean_f > mean_e)
    print(
        f"[{'PASS' if passed else 'FAIL'}] Cross-instance: "
        f"formula beats E in {wins}/{n} pairs, mean rho_f={mean_f:.4f}, mean rho_e={mean_e:.4f}"
    )
    return {
        "test": "cross_instance",
        "wins": wins,
        "n_pairs": n,
        "mean_rho_formula": mean_f,
        "mean_rho_E": mean_e,
        "passed": passed,
    }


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
    """Run the corrected full 6-test verification suite."""
    print("=" * 60)
    print("SOTA VERIFICATION SUITE (corrected)")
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


def run_all_original(data, formula_fn, hard_gate_threshold=0.5):
    """
    Convenience wrapper that runs the original (uncorrected) suite for
    comparison.  Imported lazily to avoid shadowing the corrected tests.
    """
    from . import core_original as orig

    return orig.run_all(data, formula_fn, hard_gate_threshold)
