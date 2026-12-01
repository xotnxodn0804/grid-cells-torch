# Revisit success-rate and efficiency figures

Outputs are PPT-friendly summary figures comparing four training checkpoints.

Figures:
1. `01_first_revisit_success.*` — First Revisit success rates within 5, 10, 20, 40 s.
2. `02_all_revisits_success.*` — All Revisits success rates within 5, 10, 20, 40 s.
3. `03_actions_per_meter.*` — Distance-normalized revisit cost. This is computed directly from successful revisit attempts as:
   actions_per_meter = duration_actions / initial_distance_to_goal_m.
   Lower is better. Mean of per-attempt ratios, not reciprocal of mean distance/action.
4. `04_actions_vs_initial_distance.*` — mean actions by common initial-distance bins, two panels. Bins with fewer than 10 attempts are not plotted; counts and values are retained in summary.json. No forced linear fit.

Notes:
- Horizon success rates are read from each checkpoint `summary.json`, using `full_horizon_at_start`.
- Horizon keys are in actions (75,150,300,600), with 15 actions/s and 4 frames/action.
- Actions-per-meter and distance-binned means are recomputed from `step_samples.csv` for successful usable revisits only, corrected for detected delayed teleport as in the earlier analysis. Initial distances below 0.25 m are excluded to limit near-goal ratio instability. This threshold is a diagnostic choice, not a verified reward radius.
- Success-only efficiency is conditional on arrival; differing distance distributions and repeated attempts can affect means. Use the distance-binned plot together with success rates. No statistical inference. 0M is reconstructed with pretrained Grid/Vision; training frames are 0, 80,000,000, 226,572,800, 500,006,400.
- First Revisit = attempt #1.
- All Revisits = attempts #1 and later.
- Read-only analysis. Source results are not modified.
