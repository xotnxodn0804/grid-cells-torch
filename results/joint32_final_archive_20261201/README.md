# Joint-32: final 500M training and 4,000-episode evaluation

Repository HEAD at archival: `4ba5427dc6bc8fa054c29f185698be386317e8fe`. This is archival HEAD, not necessarily the training commit.

## Main results

| Model | Actual training frames | First Hit EP | First Revisit EP | First Revisit / all EP | First Revisit / First Hit EP | Revisits / EP |
|---|---:|---:|---:|---:|---:|---:|
| 0M | 0 | 406/1000 | 119/1000 | 11.9% | 29.3% | 0.164 |
| ~100M | 80,000,000 | 829/1000 | 775/1000 | 77.5% | 93.5% | 6.104 |
| ~200M | 226,572,800 | 825/1000 | 808/1000 | 80.8% | 97.9% | 13.693 |
| 500M | 500,006,400 | 907/1000 | 875/1000 | 87.5% | 96.5% | 15.322 |

- [Corrected revisit tables](artifacts/joint32_revisit_fixed_denominator_1000ep/comparison_tables.md): fixed denominators. Use these for presentation.
- [Overall navigation and path metrics](artifacts/joint32_final_comparison_1000ep/README.md): original comparison; its time-specific revisit rates use varying eligibility denominators and are retained for provenance, NOT interchangeable with corrected rates.
- [Distance-normalized costs](artifacts/joint32_distance_normalized_efficiency_1000ep/README.md): successful usable returns only; mean of per-attempt actions/distance and seconds/distance. Since 15 actions/s, these are equivalent up to a factor of 15.

## Methods and limits

2.5 m square arena; hidden goal fixed within episode; reward-triggered teleport and goal memory. 1,350 actions (90 s), 4 frames/action. 0M is a reconstructed actor initialization with pretrained Grid/Vision, not fully untrained. Each checkpoint evaluated on 1,000 episodes. Single training run; descriptive comparisons, not independent training replicates.

First Revisit: all 1,000 episodes are the fixed denominator for every time horizon. All Revisits: all started return attempts; final incomplete attempts are included, except no attempt starts after a terminal reward. Overall All Revisits completion fraction is structurally coupled to number of returns; prefer fixed-time completion and returns per episode for interpretation. The historical full-horizon method answers a different question.

Path length, heading and distance-normalized costs use position records and heuristic teleport correction; excluded/ambiguous attempts and sample counts are in corresponding summaries. Head direction is physical orientation, not evidence of HD-like neural firing. Visual cue use and causal role of grid code require ablations; do not claim demonstrated mechanisms. Gridness is separate from behavior; consult archived scores and methods.

## ROS follow-up (proposed, not implemented)

Integrate ROS-based sensor input, mapping and pose estimation (SLAM); separately test exploration and remembered-goal navigation. The concept images are illustrative, not simulation screenshots or measured trajectories. Distal cues are distant skybox landmarks in the current simulator; drawn cue icons are schematic, and goal markers are researcher-only even after discovery. ROS map/obstacles depict a future task, not the current empty arena.

## Archive scope

Contains small tables, figures, summary/episode/return data, analysis scripts and selected local source snapshots. Raw step_samples.csv, activation arrays, checkpoints, replay buffers and datasets are deliberately excluded and remain local. Some analyses require those raw files to rerun; preserve them until verification and retention decisions. No source file was removed. Scripts are copies of local versions and may require repository imports (run from repo root with PYTHONPATH=$PWD).

See `manifest.json` for file hashes, source locations and omitted optional artifacts.
