# Phase 3: Retrain SAC-AlphaLR and Compare Against Baseline

Satisfies: FR-07 (spec.md P2 story — retrain under the new footprint + overstock reward and compare against the current baseline).

## Requirements
A freshly trained SAC-AlphaLR agent runs against the updated area/overstock-aware environment, its checkpoint replaces the old incompatible one, and its performance is compared against the existing baseline results with a concrete pass/fail threshold instead of a vague "no large regression."

## Steps
1. Before training, capture (or confirm already saved) the baseline evaluation numbers — total cost, stockout rate, and average inventory levels — from the existing checkpoint's evaluation results, so there is a fixed number to compare against.
2. Run a full training pass on the updated environment from scratch, since the new observation shape makes the old checkpoint incompatible.
3. Watch training progress for the overstock penalty's behavior specifically — confirm it decreases (or stays low) as training progresses, not just that total cost decreases, since a low total cost could mask an agent that's ignoring the area constraint or piling up overstock elsewhere.
4. Save the newly trained checkpoint as the new default agent output, and archive the old checkpoint and its evaluation results separately rather than deleting them, so the before/after comparison stays reproducible.
5. Run an evaluation pass with the new agent over the same simulated demand scenario length used for the baseline, and produce a side-by-side comparison of stockout rate, total cost, and overstock units against the baseline numbers from step 1.
6. Confirm the new agent never violates the warehouse area constraint during evaluation, and that its overstock units are lower than a random or greedy baseline policy run through the same environment.
7. Record the comparison result and whether it meets the defined pass thresholds, so the plan.md status can be updated once this phase closes.

## Success Criteria
- The new agent's average overstock units over an evaluation run are measurably lower than a random-policy or greedy-ordering baseline run through the same updated environment.
- No evaluation day shows occupied warehouse area exceeding the configured warehouse area (hard invariant — this one does block merge if violated).
- A new checkpoint and evaluation results file exist, and the previous checkpoint/results are preserved separately for comparison, not overwritten in place.
- The new agent's stockout rate and total cost are recorded side-by-side against the baseline (0% stockout, ~152M VND/day). The ±15% cost / at-or-below-baseline-stockout band is a **reporting threshold, not a merge gate**: the warehouse is now genuinely ~12% smaller with an added overstock penalty, so a worse number here is an expected consequence of a harder, more realistic problem, not a regression to fix. If the new numbers fall outside the band, document why (cite Phase 2's sanity-check results) and proceed — do not block on retuning unless the area invariant itself is violated.

## Risks
- New reward landscape (added overstock term) destabilizes training or requires hyperparameter re-tuning — Mitigation: spec explicitly allows re-tuning `REWARD_SCALE`/other SAC hyperparameters as an expected consequence, not a regression; budget time for a second training run if the first doesn't converge.
- Total cost or stockout rate falls outside the ±15%/baseline band due to the tighter area constraint genuinely making the problem harder, not due to a bug — Mitigation: this is explicitly non-blocking (see Success Criteria); cross-check against Phase 2's hard-invariant and sanity-check results to confirm it's an expected trade-off rather than a training bug, document the finding, and proceed.
- Training run takes materially longer or produces noisier metrics with the new reward term — Mitigation: reuse the existing training loop's episode count as a starting point and extend only if convergence (per steps 3 and 5) hasn't stabilized.

### Tests to Write
- An evaluation script assertion (hard fail) that occupied warehouse area never exceeds the configured cap across the full evaluation run for the newly trained agent (reusing the Phase 2 hard-invariant check against the trained policy specifically, not just random/max policies).
- An assertion (hard fail) that the new agent's average overstock units are lower than a random-policy rollout's average overstock units over the same evaluation length.
- A reporting-only comparison (not a failing assertion) of the new agent's evaluation stockout rate and total cost against the recorded baseline, logged/printed alongside the ±15%/baseline reference band for human review.
