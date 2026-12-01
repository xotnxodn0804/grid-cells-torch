#!/usr/bin/env python3
"""Create distance-normalized efficiency figures for Joint-32 1000-episode evaluations.

Figures:
  01_actions_per_meter.png/.svg
  02_seconds_per_meter.png/.svg

Metrics are computed from successful usable revisit attempts only.
- First Revisit = attempt #1 (after first hit)
- All Revisits = attempts #1 and later
- actions_per_meter = duration_actions / initial_distance_to_goal_m
- seconds_per_meter = duration_seconds / initial_distance_to_goal_m
Lower is better for both metrics.

Default input directories:
  results/joint32_0m_1000ep_full
  results/joint32_80m_1000ep_v2
  results/joint32_226m_1000ep_v2
  results/joint32_500m_1000ep
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np

FPS = 15
ACTIONS_PER_EPISODE = 1350
LABELS = ['0M', '~100M', '~200M', '500M']
FRAMES = [0, 80_000_000, 226_572_800, 500_006_400]
COLS = (
    'action_step', 'x', 'y', 'debug_goal_x', 'debug_goal_y', 'reward',
    'next_x', 'next_y', 'prior_hits', 'since_teleport_actions'
)
BAR_COLORS = {'First Revisit': '#ff7f00', 'All Revisits': '#4daf4a'}


def iter_episodes(step_csv: Path):
    seen = set()
    with step_csv.open(newline='') as f:
        rd = csv.DictReader(f)
        missing = set(COLS + ('episode',)) - set(rd.fieldnames or [])
        if missing:
            raise ValueError(f'{step_csv}: missing columns {sorted(missing)}')
        for ep, g in groupby(rd, key=lambda r: int(r['episode'])):
            if ep in seen:
                raise ValueError(f'{step_csv}: noncontiguous episode {ep}')
            seen.add(ep)
            arr = np.array([[float(r[k]) for k in COLS] for r in g], dtype=np.float64)
            if arr.shape != (ACTIONS_PER_EPISODE, len(COLS)):
                raise ValueError(f'{step_csv}: bad shape for ep {ep}: {arr.shape}')
            yield ep, arr


def measure_attempts(ep: int, a: np.ndarray, sign: int, threshold: float = 0.15, near: float = 0.25):
    hits = np.flatnonzero(a[:, 5] > 0)
    goal = a[0, 3:5] * np.array([1.0, float(sign)])
    bounds_start = np.r_[0, hits + 1]
    bounds_end = np.r_[hits + 1, ACTIONS_PER_EPISODE]
    for attempt_idx, (s, e) in enumerate(zip(bounds_start, bounds_end)):
        if s >= e:
            continue
        s = int(s)
        e = int(e)
        success = bool(a[e - 1, 5] > 0)
        p = a[s:e, 1:3]
        d = np.linalg.norm(p - goal, axis=1)
        jumps = np.flatnonzero(np.linalg.norm(np.diff(p, axis=0), axis=1) > threshold)
        trim = 0
        status = 'ok'
        if attempt_idx and len(jumps) and jumps[0] < 3 and d[0] <= near:
            trim = int(jumps[0] + 1)
            status = 'delayed_teleport_trimmed'
        if np.any(jumps >= trim):
            status = 'unresolved_jump'
        elif attempt_idx and not trim and d[0] <= near:
            status = 'near_goal_start_ambiguous'
        q = p[trim:]
        if len(q) < 1:
            continue
        start_d = float(np.linalg.norm(q[0] - goal))
        end_d = float(np.linalg.norm(q[-1] - goal))
        usable = status in ('ok', 'delayed_teleport_trimmed')
        duration_actions = e - s - trim
        yield {
            'episode': ep,
            'attempt': attempt_idx,
            'phase': 'First Hit' if attempt_idx == 0 else ('First Revisit' if attempt_idx == 1 else 'Later Revisits'),
            'success': int(success),
            'usable': int(usable),
            'quality': status,
            'initial_distance_m': start_d,
            'final_observed_distance_m': end_d,
            'duration_actions': duration_actions,
            'duration_seconds': duration_actions / FPS,
        }


def compute_metrics(src: Path, goal_y_sign: int):
    step_csv = src / 'step_samples.csv'
    out = {
        'First Revisit': {'actions_per_meter': [], 'seconds_per_meter': []},
        'All Revisits': {'actions_per_meter': [], 'seconds_per_meter': []},
    }
    qc = {}
    for ep, arr in iter_episodes(step_csv):
        for r in measure_attempts(ep, arr, goal_y_sign):
            key = f"{r['phase']}::{r['quality']}"
            qc[key] = qc.get(key, 0) + 1
            if r['attempt'] < 1:
                continue
            if not r['success'] or not r['usable']:
                continue
            dist = r['initial_distance_m']
            acts = r['duration_actions']
            secs = r['duration_seconds']
            if dist <= 1e-6 or acts <= 0:
                continue
            apm = acts / dist
            spm = secs / dist
            out['All Revisits']['actions_per_meter'].append(apm)
            out['All Revisits']['seconds_per_meter'].append(spm)
            if r['attempt'] == 1:
                out['First Revisit']['actions_per_meter'].append(apm)
                out['First Revisit']['seconds_per_meter'].append(spm)
    summary = {'quality_counts': qc}
    for phase in ('First Revisit', 'All Revisits'):
        summary[phase] = {}
        for metric in ('actions_per_meter', 'seconds_per_meter'):
            vals = out[phase][metric]
            summary[phase][metric] = {
                'n': len(vals),
                'mean': float(np.mean(vals)) if vals else None,
                'median': float(np.median(vals)) if vals else None,
                'std': float(np.std(vals, ddof=0)) if vals else None,
            }
    return summary


def savefig(fig, out_dir: Path, stem: str):
    for ext in ('png', 'svg'):
        fig.savefig(out_dir / f'{stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.15)


def make_bar_figure(out_dir: Path, stem: str, title: str, ylabel: str, labels: list[str], first_vals: list[float], all_vals: list[float]):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    x = np.arange(len(labels))
    width = 0.32
    b1 = ax.bar(x - width/2, [np.nan if v is None else v for v in first_vals], width=width,
                label='First Revisit', color=BAR_COLORS['First Revisit'])
    b2 = ax.bar(x + width/2, [np.nan if v is None else v for v in all_vals], width=width,
                label='All Revisits', color=BAR_COLORS['All Revisits'])
    for bars, vals in ((b1, first_vals), (b2, all_vals)):
        for b, v in zip(bars, vals):
            if v is not None and math.isfinite(v):
                ax.annotate(f'{v:.2f}', (b.get_x() + b.get_width()/2, v),
                            xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, out_dir, stem)
    plt.close(fig)


def write_readme(out_dir: Path):
    txt = '''# Distance-normalized efficiency figures

This directory contains revisit-efficiency figures computed from successful usable revisit attempts.

Definitions:
- First Revisit = revisit attempt #1 in an episode.
- All Revisits = revisit attempt #1 and later.
- actions_per_meter = duration_actions / initial_distance_to_goal_m.
- seconds_per_meter = duration_seconds / initial_distance_to_goal_m.
- Lower is better for both metrics.

Files:
- 01_actions_per_meter.*
- 02_seconds_per_meter.*
- summary.json

Read-only analysis. Source evaluation results are not modified.
'''
    (out_dir / 'README.md').write_text(txt, encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir0', type=Path, default=Path('results/joint32_0m_1000ep_full'))
    p.add_argument('--dir80', type=Path, default=Path('results/joint32_80m_1000ep_v2'))
    p.add_argument('--dir226', type=Path, default=Path('results/joint32_226m_1000ep_v2'))
    p.add_argument('--dir500', type=Path, default=Path('results/joint32_500m_1000ep'))
    p.add_argument('--out-dir', type=Path, default=Path('results/joint32_distance_normalized_efficiency_1000ep'))
    args = p.parse_args()

    srcs = [args.dir0, args.dir80, args.dir226, args.dir500]
    for s in srcs:
        if not (s / 'summary.json').is_file():
            raise FileNotFoundError(s / 'summary.json')
        if not (s / 'step_samples.csv').is_file():
            raise FileNotFoundError(s / 'step_samples.csv')

    if args.out_dir.exists():
        raise FileExistsError('Output directory already exists. Use a new --out-dir to preserve old results.')
    args.out_dir.mkdir(parents=True, exist_ok=False)

    summary_out = {}
    first_apm, all_apm = [], []
    first_spm, all_spm = [], []

    for label, frames, src in zip(LABELS, FRAMES, srcs):
        summ = json.loads((src / 'summary.json').read_text())
        sign = int(summ.get('goal_y_sign', -1))
        m = compute_metrics(src, sign)
        summary_out[label] = {'frames': frames, 'source_dir': str(src), **m}
        first_apm.append(m['First Revisit']['actions_per_meter']['mean'])
        all_apm.append(m['All Revisits']['actions_per_meter']['mean'])
        first_spm.append(m['First Revisit']['seconds_per_meter']['mean'])
        all_spm.append(m['All Revisits']['seconds_per_meter']['mean'])
        print(f"AUDIT PASS | {label} | first_n={m['First Revisit']['actions_per_meter']['n']} | all_n={m['All Revisits']['actions_per_meter']['n']}", flush=True)

    make_bar_figure(args.out_dir, '01_actions_per_meter', 'Distance-normalized revisit cost',
                    'Actions / meter (lower is better)', LABELS, first_apm, all_apm)
    make_bar_figure(args.out_dir, '02_seconds_per_meter', 'Time-normalized revisit cost',
                    'Seconds / meter (lower is better)', LABELS, first_spm, all_spm)

    (args.out_dir / 'summary.json').write_text(json.dumps(summary_out, indent=2, allow_nan=False), encoding='utf-8')
    write_readme(args.out_dir)
    print(f'FINISHED | {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
