# Auto-Improve Summary — sota-verify README

- **Artifact:** `README.md`
- **Judge/Evaluator:** DiffusionGemma at `192.168.10.100:1235`
- **Iterations:** 4 (plus baseline)
- **Baseline score:** 62.7 / 68.0 (92.2%)
- **Final score:** 65.3 / 68.0 (96.0%)
- **Improvement:** +2.6 weighted points
- **Final tag:** `readme-auto-improve-final`

## Score History

| Iter | Status | Clarity | Comp | Action | Concise | Correct | Struct | Weighted |
|------|--------|---------|------|--------|---------|---------|--------|----------|
| 0 | baseline | 9 | 9 | 8 | 10 | 10 | 10 | 62.7 |
| 1 | rejected | 9 | 9 | 8 | 10 | 10 | 10 | 62.7 |
| 2 | rejected | 9 | 10 | 9 | 10 | 10 | 10 | 65.4 |
| 3 | accepted | 9 | 9 | 8 | 10 | 10 | 10 | 62.7 |
| 4 | accepted | 10 | 9 | 9 | 10 | 10 | 10 | 65.3 |

## Final Criteria Breakdown

| Criterion | Score | Weight |
|-----------|-------|--------|
| Clarity | 10 | 1.2 |
| Completeness | 9 | 1.3 |
| Actionability | 9 | 1.4 |
| Conciseness | 10 | 0.8 |
| Correctness | 10 | 1.1 |
| Structure | 10 | 1.0 |

All criteria now score ≥9, which triggered the loop's "perfection" stopping condition.

## Key Changes Made

1. **Restructured Quick Start into numbered steps** (`iter-3`)
   - Added a first-step command to run the bundled example (`sota-verify examples/demo_formula.py`).
   - Added an expected-output example for `run_all()`.
   - Merged programmatic usage and the original-suite comparison into one step.

2. **Replaced `load_data()` placeholder with a runnable synthetic generator** (`iter-4`)
   - The Quick Start snippet now defines a minimal `load_data()` that produces valid benchmark data.
   - Users can copy-paste `my_formula.py` and run it immediately.

## Rejected Attempts

1. **Iter-1:** Added a reference to `examples/demo_formula.py` and an example-output block.
   - Rolled back: not a 2-0 sweep (judge saw the improvement in one ordering only).

2. **Iter-2:** Added only the bundled-example command.
   - Rolled back: not a 2-0 sweep.

## Notes

- The auto-improve skill's 2-0 sweep rule was enforced in the harness. Small, incremental README edits sometimes produced a tie in one ordering, so they were rejected. The accepted changes were larger and more obviously better in both orderings.
- DiffusionGemma's 256-token output limit required a compact evaluator prompt (flat scores only, no per-criterion justifications). The pairwise judge output fit comfortably within the limit.
- The harness and rubric are committed in the repo under `scripts/auto_improve_readme.py` and `tasks/readme_rubric.md`.
