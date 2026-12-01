# 500M — Additional same-episode trajectories

- Checkpoint: 500,006,400 environment frames.
- Input: results/joint32_500m_1000ep/step_samples.csv and summary.json; 1000 episodes.
- Each column is one episode with the same hidden goal; rows show first hit (#0), first revisit (#1), and second revisit (#2).
- Eligible episodes must have three successful usable attempts. This is a conditional descriptive sample, not a random sample of all episodes.
- Rank by first-revisit endpoint path efficiency, divide into thirds, and randomly select without replacement (seed 20261130). Each figure has one episode from each third, left to right. Original figure IDs and explicitly excluded IDs are omitted.
- Path efficiency = straight-line start-to-last-observed chord / observed cumulative path length. Gray dashed line is this chord, not the exact start-to-goal line. Green star = goal center; purple x = last pre-reward observation; black dot = start.
- Time = adjusted number of actions / 15. Reward transitions are excluded from displacement. Delayed teleport trimmed using the original heuristic (jump > 0.15 m within the first three intervals and starting within 0.25 m of goal). Ambiguous starts and other jumps excluded. This is not exact teleport event reconstruction.
- Goal Y convention: -1. Axes are meters. Identical plotting scales in every panel.
- See summary.json for exact selected episode IDs, per-attempt metrics, and selection settings. Source CSV and checkpoints are unchanged.
