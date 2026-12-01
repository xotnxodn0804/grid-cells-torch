# 500M head direction figures

Source: existing Joint-32 500,006,400-frame checkpoint evaluation, 1,000 episodes, 15 actions/s, 2.5 m square arena, hidden goal, goal memory on (see source summary). No new simulation.

## Figure 1
A: absolute wrapped angular error between calibrated physical yaw and goal bearing (positions >=0.15 m from goal). B/C: cosine alignment of head and actual displacement with goal bearing, calculated on the **same moving samples** (displacement 0.003–0.15 m, no reward or terminal transition, >=0.15 m from goal). D: proportion of usable attempts still active. All panels use time relative to adjusted spawn/teleport and exclude ambiguous relocation segments. First Revisit is included in All Revisits. Uniform direction references: 90 degrees and cosine 0; not empirical nulls. Each point is a descriptive attempt-weighted mean conditional on still active and valid samples; counts change over time and repeated attempts within an episode are dependent.

## Figure 2
Each column is one episode, each row attempts #0, #1, #2. The goal is fixed within each column. Black arrows indicate calibrated actual head orientation, not movement, and have fixed length 0.18 m for display only. Up to ten time-spaced observations per path. Goal hidden in actual environment. Path ends at last observed pre-reward position; endpoint efficiency = observed endpoint displacement / observed path length. Selection requires three successful usable paths; this conditions on success.

## Limitations
Teleport timing is heuristically corrected using the same earlier path analysis (0.15 m jump, near goal 0.25 m). Ambiguous segments excluded; results can differ from original untrimmed heading graphs. No statistical test or causal conclusion about active sensing or HD-like units. Exact values, sample counts, selected episodes and yaw calibration in summary.json.
