#!/usr/bin/env python3
"""
Example: plug your formula into the SOTA verification suite.

Copy this file, replace formula() and load_data() with your own,
then run:

    sota-verify demo_formula.py
    # or programmatically:
    python -c "from sota_verify import run_all; import demo_formula; run_all(demo_formula.load_data(), demo_formula.formula)"
"""

import numpy as np


def formula(E, S, U, C, R, M):
    """
    Replace this with your scoring formula.

    Parameters
    ----------
    E : float — Empirical quality, [0, 1]
    S : float — Surprise / normalized improvement, [0, 1]
    U : float — Hard-case coverage ratio, [0, inf)
    C : float — Challenge magnitude, [0, 1]
    R : float — Reproducibility risk (coefficient of variation), [0, 1]
    M : int   — Complexity (number of free parameters), [0, inf)

    Returns
    -------
    float — the score
    """
    # Hard gate: no empirical support → not viable
    if E < 0.5:
        return 0.0

    sigma = C / (1 + C)
    return (E * S * U * sigma) / (R * (1 + M))


def load_data():
    """
    Return benchmark data as a dict with:

    per_metric : dict
        {metric_name: [{"name": ..., "E": ..., "S": ..., "U": ..., "C": ..., "R": ..., "M": ..., "B_formula": ...}, ...]}
    cross_instance : list
        [{"rho_E": ..., "rho_formula": ...}, ...]

    Replace this with your actual data loading.
    """
    np.random.seed(42)
    names = [f"candidate_{i}" for i in range(20)]
    metrics = ["metric_a", "metric_b", "metric_c"]

    per_metric = {}
    for mf in metrics:
        rows = []
        for name in names:
            E = np.random.uniform(0, 1)
            S = np.random.uniform(0, 1)
            U = np.random.uniform(0.5, 2.0)
            C = np.random.uniform(0, 1)
            R = np.random.uniform(0.01, 0.5)
            M = int(np.random.randint(0, 5))
            B = formula(E, S, U, C, R, M)
            rows.append({"name": name, "E": E, "S": S, "U": U, "C": C, "R": R, "M": M, "B_formula": B})
        per_metric[mf] = rows

    cross_instance = [
        {"rho_E": 0.6, "rho_formula": 0.65},
        {"rho_E": 0.7, "rho_formula": 0.72},
    ]

    return {"per_metric": per_metric, "cross_instance": cross_instance}


if __name__ == "__main__":
    from sota_verify import run_all

    data = load_data()
    run_all(data, formula)
