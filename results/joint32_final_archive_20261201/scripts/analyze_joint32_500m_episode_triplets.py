#!/usr/bin/env python3
"""Build same-episode 3x3 path figure for 500M Joint-32 evaluation.

Columns = representative episodes (selected by First Revisit path efficiency quantiles)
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


def plot_triplets(out: Path, selected_eps, triplets, subtitle):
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
    fig.savefig(out / '01_same_episode_triplets.png', dpi=180)
    fig.savefig(out / '01_same_episode_triplets.pdf')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=Path('results/joint32_500m_1000ep'))
    p.add_argument('--out-dir', type=Path, default=Path('results/joint32_500m_paths_triplets_1000ep'))
    p.add_argument('--jump-threshold', type=float, default=0.15)
    p.add_argument('--near-goal', type=float, default=0.25)
    p.add_argument('--expected-episodes', type=int, default=1000)
    a = p.parse_args()

    if a.out_dir.exists():
        raise FileExistsError('Output exists; use new --out-dir')
    if a.jump_threshold <= 0 or a.near_goal <= 0:
        raise ValueError('Thresholds must be positive')

    meta = json.loads((a.input_dir / 'summary.json').read_text())
    if meta['checkpoint_frames'] != 500006400:
        raise ValueError(f"Unexpected checkpoint_frames: {meta['checkpoint_frames']}")
    if meta['episodes'] != a.expected_episodes:
        raise ValueError(f"Unexpected episode count in summary.json: {meta['episodes']}")
    sign = int(meta['goal_y_sign'])
    if sign not in (-1, 1):
        raise ValueError(f'Unexpected goal_y_sign: {sign}')

    rows = []
    paths = {}
    n = 0
    reward_dist = []
    quality_counts = Counter()
    for ep, data in episodes(a.input_dir / 'step_samples.csv'):
        n += 1
        hits = data[:,5] > 0
        reward_dist.extend(np.linalg.norm(data[hits,1:3] - data[hits,3:5] * [1,sign], axis=1))
        for r, q in measure(ep, data, sign, a.jump_threshold, a.near_goal):
            rows.append(r)
            if r['attempt'] <= 2:
                paths[(ep, r['attempt'])] = q
            quality_counts[(r['phase'], r['quality'])] += 1
        if n % 100 == 0:
            print(f'ANALYZED | {n}/{a.expected_episodes}', flush=True)

    if n != a.expected_episodes:
        raise ValueError(f'Expected {a.expected_episodes} episodes, got {n}')
    if sum(r['success'] for r in rows) != meta['behavior']['total_goals']:
        raise ValueError('Goal count mismatch vs summary.json')
    if not reward_dist or np.median(reward_dist) > 0.4:
        raise ValueError('Goal-axis audit failed')

    selected_eps, eligible = choose_triplets(rows)
    selected_rows = []
    triplets = {}
    for ep in selected_eps:
        for attempt in (0,1,2):
            r = next(r for r in rows if r['episode'] == ep and r['attempt'] == attempt)
            selected_rows.append({
                'episode': ep,
                'attempt': attempt,
                'phase': ROW_PHASE[attempt],
                'duration_seconds': round(r['duration_seconds'], 6),
                'path_efficiency': round(r['path_efficiency'], 6),
                'initial_distance_m': round(r['initial_distance_m'], 6),
                'path_length_m': round(r['path_length_m'], 6),
                'quality': r['quality'],
                'selection_basis': 'same-episode triplet; episode chosen by First Revisit (#1) path_efficiency quantile',
            })
            triplets[(ep, attempt)] = (r, paths[(ep, attempt)])

    a.out_dir.mkdir(parents=True, exist_ok=False)
    write_csv(a.out_dir / 'selected_triplets.csv', selected_rows)
    eligible_rows = [
        {'rank': i+1, 'episode': ep, 'first_revisit_efficiency': eff}
        for i, (ep, eff) in enumerate(eligible)
    ]
    write_csv(a.out_dir / 'eligible_episodes_ranked.csv', eligible_rows)

    subtitle = 'Representative same-episode path triplets (episodes selected by First Revisit efficiency quantiles)'
    plot_triplets(a.out_dir, selected_eps, triplets, subtitle)

    summary = {
        'checkpoint_frames': meta['checkpoint_frames'],
        'episodes_scanned': n,
        'goal_y_sign': sign,
        'jump_threshold_m': a.jump_threshold,
        'near_goal_threshold_m': a.near_goal,
        'selection_rule': 'Require successful usable attempts #0, #1, #2 in the same episode; choose episodes at ~25th, 50th, 75th percentiles of First Revisit (#1) path_efficiency.',
        'selected_episodes': selected_eps,
        'median_pre_reward_goal_distance_m': float(np.median(reward_dist)),
        'eligible_episode_count': len(eligible),
        'quality_counts_first_three_attempts': {
            f'{phase}::{quality}': int(count)
            for (phase, quality), count in sorted(quality_counts.items())
            if phase in ('First Hit', 'First Revisit', 'Later Revisits')
        },
        'notes': [
            'Rows are not independently selected anymore: each column is a single episode triplet (#0 First Hit, #1 First Revisit, #2 Later Revisit).',
            'Figure is intended to visualize within-episode behavioral change after the first goal discovery.',
            'Path efficiency = endpoint chord / observed path length, using pre-action positions and trimming delayed teleport when detected.',
            'This is a descriptive figure, not an inferential statistical comparison.'
        ]
    }
    (a.out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'FINISHED | {a.out_dir}', flush=True)

if __name__ == '__main__':
    main()
