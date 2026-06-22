# Plan: Auto-improve sota-verify README with DiffusionGemma

## Goal
Run the `auto-improve` adversarial loop on `README.md`, using the reachable
DiffusionGemma service (`192.168.10.100:1235`) as the pairwise judge and
evaluator. Only documentation changes; the corrected test suite stays untouched.

## Preconditions
- [x] DiffusionGemma is reachable and responding (sanity check passed).
- [ ] Working tree is clean before the baseline snapshot.

## Criteria / Rubric
Create `tasks/readme_rubric.md` with weighted 1-10 criteria:

| Criterion | Weight | What to check |
|-----------|--------|---------------|
| Clarity | 1.2 | Understandable on first read; no ambiguous thresholds |
| Completeness | 1.3 | Covers install, quick start, data format, API, CLI, what changed |
| Actionability | 1.4 | Reader can run `sota-verify` in <5 minutes |
| Conciseness | 0.8 | Every paragraph earns its place |
| Correctness | 1.1 | Pass criteria match the corrected `core.py` implementation |
| Structure | 1.0 | Logical flow: intro → tests → usage → API → changelog |

Each criterion will include concrete anchors (1/5/8/10) to reduce judge noise.

## Harness
Create `scripts/auto_improve_readme.py` that:
1. Calls DiffusionGemma via OpenAI-compatible endpoint at `192.168.10.100:1235`.
2. Uses `model = "nvidia/diffusiongemma-26B-A4B-it-NVFP4"`, `max_tokens=256`,
   `temperature=0.0` for deterministic judging.
3. Imports `pairwise_judge.pairwise_judge` with a custom `llm_call`.
4. Implements:
   - `improve(readme, rubric, lowest_criterion, prior_rejections)`
   - `evaluate(readme, rubric)`
   - `judge(baseline_path, candidate_path, rubric_path)`
5. Validates JSON output and retries once on parse failure.

## Iteration Workflow
1. **Baseline snapshot**
   ```bash
   python scripts/git_helpers.py --action snapshot \
       --message "baseline: README before auto-improve"
   ```
2. **Loop** (max 10 iterations):
   - **Research** (optional): `ctx_search` for README/doc patterns if useful.
   - **Improver**: request one small change (≤20 lines) targeting the
     lowest-scoring criterion.
   - **Apply**: edit `README.md` via the Edit tool.
   - **Evaluator**: score the candidate against all criteria; record weighted total.
   - **Pairwise judge**: run both orderings through DiffusionGemma.
     - `keep_challenger` (2-0 sweep) → snapshot commit `iter-N: <description>`.
     - otherwise → `git reset --hard HEAD` and record rejection.
   - **Convergence check** after each iteration.
3. **Final tag**
   ```bash
   python scripts/git_helpers.py --action tag \
       --tag-name readme-auto-improve-final
   ```

## Stopping Conditions
Stop as soon as one of the following is true:
1. All criteria score ≥ 9.
2. Weighted score unchanged for 3 consecutive iterations.
3. Improvement < 0.5 points for 2 consecutive iterations.
4. Max 10 iterations reached.

## Risks & Mitigations
| Risk | Mitigation |
|------|------------|
| DiffusionGemma truncates JSON | Strict JSON-only prompt, short fields, one retry |
| Judge position/noise | 2-0 sweep gate; ties favor champion |
| Improver makes large edits | Hard "≤20 lines" constraint in prompt |
| Score drift | Re-evaluate full README each iteration, not just delta |

## Deliverables
- Updated `README.md`.
- Git history of accepted and rejected iterations.
- Final summary report (score history, key changes, rejected attempts).
