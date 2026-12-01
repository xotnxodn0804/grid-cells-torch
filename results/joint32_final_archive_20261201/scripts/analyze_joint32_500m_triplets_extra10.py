#!/usr/bin/env python3
"""Build 10 additional same-episode 3x3 path figures for 500M Joint-32 evaluation.

Columns = distinct episodes from lower, middle, and upper thirds of First Revisit path efficiency
Rows    = First Hit (#0), First Revisit (#1), Later Revisit (#2) from the SAME episode.

Read-only: consumes existing results/joint32_500m_1000ep files only.
"""
import argparse, csv, json
from collections import Counter
from itertools import groupby
from pathlib import Path
import numpy as np

FPS = 15
N = 1350
COLS = (
    'action_step','x','y','debug_goal_x','debug_goal_y','reward',
    'next_x','next_y','prior_hits','since_teleport_actions'
)
ROW_PHASE = {0:'First Hit', 1:'First Revisit', 2:'Later Revisits'}
ROW_COLOR = {0:'#377eb8', 1:'#ff7f00', 2:'#4daf4a'}


def episodes(path: Path):
    seen = set()
    with path.open(newline='') as f:
        rd = csv.DictReader(f)
        missing = set(COLS + ('episode',)) - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns: {sorted(missing)}')
        for key, g in groupby(rd, key=lambda r: int(r['episode'])):
            if key in seen:
                raise ValueError(f'Noncontiguous episode {key}')
            seen.add(key)
            a = np.array([[float(r[k]) for k in COLS] for r in g], dtype=np.float64)
            if a.shape != (N, len(COLS)):
                raise ValueError(f'Bad episode shape {key}: {a.shape}')
            if not np.isfinite(a).all():
                raise ValueError(f'Non-finite values in episode {key}')
            if not np.array_equal(a[:,0], np.arange(1, N+1)):
                raise ValueError(f'Bad action_step sequence in episode {key}')
            hits = a[:,5] > 0
            if not np.array_equal(a[:,8], np.cumsum(hits) - hits):
                raise ValueError(f'Bad prior_hits indexing in episode {key}')
            if not np.allclose(a[:-1,6:8], a[1:,1:3], atol=1e-5, rtol=0):
                raise ValueError(f'Post/pre observation discontinuity in episode {key}')
            if not np.allclose(a[:,3:5], a[0,3:5], atol=1e-6, rtol=0):
                raise ValueError(f'Goal changed within episode {key}')
            yield key, a


def measure(ep, a, sign, threshold, near):
    hits = np.flatnonzero(a[:,5] > 0)
    goal = a[0,3:5] * [1, sign]
    for ix, (s, e) in enumerate(zip(np.r_[0, hits+1], np.r_[hits+1, N])):
        if s >= e:
            continue
        s, e = int(s), int(e)
        success = bool(a[e-1,5] > 0)
        p = a[s:e,1:3]
        d = np.linalg.norm(p - goal, axis=1)
        jumps = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > threshold)
        trim = 0
        status = 'ok'
        if ix and len(jumps) and jumps[0] < 3 and d[0] <= near:
            trim = int(jumps[0] + 1)
            status = 'delayed_teleport_trimmed'
        if np.any(jumps >= trim):
            status = 'unresolved_jump'
        elif ix and not trim and d[0] <= near:
            status = 'near_goal_start_ambiguous'
        q = p[trim:]
        if len(q) < 1:
            continue
        start_d = float(np.linalg.norm(q[0] - goal))
        end_d = float(np.linalg.norm(q[-1] - goal))
        length = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) if len(q) >= 2 else 0.0
        direct = float(np.linalg.norm(q[-1] - q[0]))
        valid = status in ('ok', 'delayed_teleport_trimmed')
        eligible_eff = valid and success and length >= 0.005 and len(q) >= 2
        yield dict(
            episode=ep,
            attempt=ix,
            phase=ROW_PHASE[min(ix,2)] if ix < 3 else 'Later Revisits',
            success=int(success),
            raw_start_action=s+1,
            analysis_start_action=s+trim+1,
            trim_actions=trim,
            duration_actions=e-s-trim,
            duration_seconds=(e-s-trim)/FPS,
            available_actions=N-s-trim,
            raw_initial_distance_m=float(d[0]),
            initial_distance_m=start_d,
            final_observed_distance_m=end_d,
            path_length_m=length if valid else None,
            direct_endpoint_distance_m=direct if valid else None,
            path_efficiency=min(1.0, direct/length) if eligible_eff else None,
            radial_efficiency=((start_d-end_d)/length) if eligible_eff else None,
            quality=status,
            usable=int(valid),
            goal_x=float(goal[0]),
            goal_y=float(goal[1]),
        ), q.copy()


def choose_triplets(rows):
    # Must have successful, usable attempts 0,1,2 in same episode.
    by_ep = {}
    for r in rows:
        if r['attempt'] > 2:
            continue
        by_ep.setdefault(r['episode'], {})[r['attempt']] = r
    eligible = []
    for ep, d in by_ep.items():
        if not all(k in d for k in (0,1,2)):
            continue
        ok = True
        for k in (0,1,2):
            r = d[k]
            if not (r['usable'] and r['success'] and r['path_efficiency'] is not None):
                ok = False
                break
        if ok:
            eligible.append((ep, d[1]['path_efficiency']))
    eligible.sort(key=lambda x: (x[1], x[0]))
    if len(eligible) < 3:
        raise ValueError(f'Need at least 3 eligible episodes with successful attempts 0/1/2; found {len(eligible)}')
    picks = []
    used = set()
    for q in (0.25, 0.50, 0.75):
        idx = round((len(eligible)-1) * q)
        # ensure distinct columns when possible
        while idx in used and idx + 1 < len(eligible):
            idx += 1
        if idx in used:
            idx = min(i for i in range(len(eligible)) if i not in used)
        used.add(idx)
        picks.append(eligible[idx][0])
    return picks, eligible


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f'Empty output {path}')
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_triplets(out: Path, selected_eps, triplets, subtitle, basename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 3, figsize=(10, 10), squeeze=False)
    for col, ep in enumerate(selected_eps):
        for row, attempt in enumerate((0,1,2)):
            axis = ax[row, col]
            axis.set(xlim=(-1.4,1.4), ylim=(-1.4,1.4), aspect='equal')
            axis.grid(alpha=0.2)
            r, p = triplets[(ep, attempt)]
            goal = np.array([r['goal_x'], r['goal_y']])
            axis.plot(p[:,0], p[:,1], color=ROW_COLOR[attempt], lw=1.6)
            axis.plot([p[0,0], p[-1,0]], [p[0,1], p[-1,1]], '--', color='gray', lw=1.2)
            axis.scatter(*p[0], marker='o', c='black', s=24, label='Start')
            axis.scatter(*p[-1], marker='x', c='purple', s=34, label='Last observed')
            axis.scatter(*goal, marker='*', c='green', s=110, label='Goal')
            phase = ROW_PHASE[attempt]
            axis.set_title(
                f"{phase} | ep {ep}, #{attempt}\n{r['duration_seconds']:.1f}s, efficiency={r['path_efficiency']:.2f}",
                fontsize=10,
            )
            if col == 0:
                axis.set_ylabel(phase, fontsize=10)
    ax[0,0].legend(fontsize=8, loc='upper left')
    fig.suptitle(subtitle, fontsize=12)
    fig.tight_layout(rect=(0,0,1,0.97))
    fig.savefig(out / (basename + '.png'), dpi=180)
    plt.close(fig)


def select_groups(eligible, excluded, count, seed):
    # Define thirds before excluding any previous selections; sample without replacement.
    groups = np.array_split(np.arange(len(eligible)), 3)
    rng = np.random.default_rng(seed)
    chosen = []
    for group in groups:
        pool = [eligible[int(i)][0] for i in group if eligible[int(i)][0] not in excluded]
        if len(pool) < count:
            raise ValueError(f'Only {len(pool)} new eligible episodes in one stratum; need {count}.')
        chosen.append(rng.choice(pool, size=count, replace=False).tolist())
    panels = [list(map(int, x)) for x in zip(*chosen)]
    flat = [ep for panel in panels for ep in panel]
    assert len(set(flat)) == 3*count and not set(flat).intersection(excluded)
    return panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=Path('results/joint32_500m_1000ep'))
    p.add_argument('--out-dir', type=Path, default=Path('results/joint32_500m_paths_triplets_extra10'))
    p.add_argument('--previous-summary', type=Path, default=Path('results/joint32_500m_paths_triplets_1000ep/summary.json'))
    p.add_argument('--exclude-episodes', type=int, nargs='*', default=[])
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--seed', type=int, default=20261130)
    p.add_argument('--jump-threshold', type=float, default=.15)
    p.add_argument('--near-goal', type=float, default=.25)
    p.add_argument('--expected-episodes', type=int, default=1000)
    a = p.parse_args()
    if a.out_dir.exists():
        raise FileExistsError('Output exists; choose a new --out-dir')
    if min(a.count, a.jump_threshold, a.near_goal) <= 0:
        raise ValueError('Count and thresholds must be positive')
    meta = json.loads((a.input_dir/'summary.json').read_text())
    if meta['checkpoint_frames'] != 500006400 or meta['episodes'] != a.expected_episodes:
        raise ValueError('Unexpected checkpoint or episode count')
    sign = int(meta['goal_y_sign'])
    if sign not in (-1, 1): raise ValueError('Invalid goal_y_sign')
    rows, paths, reward_dist = [], {}, []
    n = total_goals = 0
    for ep, data in episodes(a.input_dir/'step_samples.csv'):
        n += 1
        hits = data[:,5] > 0
        total_goals += int(hits.sum())
        reward_dist.extend(np.linalg.norm(data[hits,1:3] - data[hits,3:5]*[1,sign], axis=1))
        for r,q in measure(ep,data,sign,a.jump_threshold,a.near_goal):
            if r['attempt'] > 2: break
            rows.append(r)
            paths[(ep,r['attempt'])] = (r,q)
        if n%100 == 0: print(f'ANALYZED | {n}/{a.expected_episodes}',flush=True)
    if n != a.expected_episodes or total_goals != meta['behavior']['total_goals'] or not reward_dist or np.median(reward_dist) > .4:
        raise ValueError('Episode/reward/goal-axis audit failed')
    original, eligible = choose_triplets(rows)
    excluded = set(original) | set(a.exclude_episodes)
    previous = None
    if a.previous_summary.is_file():
        previous = json.loads(a.previous_summary.read_text())
        if previous['checkpoint_frames'] != meta['checkpoint_frames']:
            raise ValueError('Previous figure has different checkpoint')
        # Accept either the original single figure or an earlier batch summary.
        old = previous.get('selected_episodes', [])
        excluded.update(map(int, old))
    else:
        print('NOTE | Previous summary not found; excluding recomputed original selection.',flush=True)
    panels = select_groups(eligible,excluded,a.count,a.seed)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    selected = []
    for idx, eps in enumerate(panels, 1):
        basename = f'triplets_{idx:02d}'
        triplets = {(ep,k): paths[(ep,k)] for ep in eps for k in (0,1,2)}
        for ep in eps:
            goals = [[paths[(ep,k)][0][v] for v in ('goal_x','goal_y')] for k in (0,1,2)]
            if not np.allclose(goals,goals[0],atol=1e-6,rtol=0): raise ValueError('Goal mismatch')
        plot_triplets(a.out_dir,eps,triplets,'500M | Same-episode trajectories',basename)
        selected.append(dict(figure=basename+'.png',episodes=eps,columns=[dict(episode=ep,stratum=label,attempts=[paths[(ep,k)][0] for k in (0,1,2)]) for ep,label in zip(eps,('lower third','middle third','upper third'))]))
        print(f'SAVED | {basename}.png | episodes={eps}',flush=True)
    summary = dict(checkpoint_frames=meta['checkpoint_frames'],episodes_scanned=n,total_goals=total_goals,goal_y_sign=sign,source=str(a.input_dir),seed=a.seed,eligible_episode_count=len(eligible),excluded_episodes=sorted(excluded),selected_episodes=[ep for eps in panels for ep in eps],jump_threshold_m=a.jump_threshold,near_goal_threshold_m=a.near_goal,selection_rule='Require successful, usable #0/#1/#2 in the same episode. Rank by #1 endpoint efficiency; split into thirds; sample one per third per figure without replacement across all figures.',figures=selected)
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    readme = f"""# 500M — Additional same-episode trajectories

- Checkpoint: {meta['checkpoint_frames']:,} environment frames.
- Input: {a.input_dir}/step_samples.csv and summary.json; {n} episodes.
- Each column is one episode with the same hidden goal; rows show first hit (#0), first revisit (#1), and second revisit (#2).
- Eligible episodes must have three successful usable attempts. This is a conditional descriptive sample, not a random sample of all episodes.
- Rank by first-revisit endpoint path efficiency, divide into thirds, and randomly select without replacement (seed {a.seed}). Each figure has one episode from each third, left to right. Original figure IDs and explicitly excluded IDs are omitted.
- Path efficiency = straight-line start-to-last-observed chord / observed cumulative path length. Gray dashed line is this chord, not the exact start-to-goal line. Green star = goal center; purple x = last pre-reward observation; black dot = start.
- Time = adjusted number of actions / 15. Reward transitions are excluded from displacement. Delayed teleport trimmed using the original heuristic (jump > {a.jump_threshold} m within the first three intervals and starting within {a.near_goal} m of goal). Ambiguous starts and other jumps excluded. This is not exact teleport event reconstruction.
- Goal Y convention: {sign}. Axes are meters. Identical plotting scales in every panel.
- See summary.json for exact selected episode IDs, per-attempt metrics, and selection settings. Source CSV and checkpoints are unchanged.
"""
    (a.out_dir/'README.md').write_text(readme,encoding='utf-8')
    print(f'FINISHED | {a.out_dir} | {len(panels)} figures | {len(summary["selected_episodes"])} distinct episodes',flush=True)

if __name__ == '__main__':
    main()
