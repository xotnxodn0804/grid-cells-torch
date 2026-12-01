#!/usr/bin/env python3
"""Read-only training curve for the accepted Joint-32 history (0 -> target)."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('data/checkpoints/joint_nav_32actors_200m')
RECOVERY=80_000_000
RESUME=168_985_600
RESUME_226=226_572_800

def read(path):
    # Snapshot text in memory; ignore a possibly incomplete final live-log row.
    data=path.read_text(encoding='utf-8').splitlines(keepends=True)
    if data and not data[-1].endswith('\n'): data.pop()
    out=[]
    for r in csv.DictReader(data):
        try: f=int(r['frames']); h=int(r['goal_hits_since_last_log'])
        except (TypeError,ValueError,KeyError): raise ValueError(f'Malformed row in {path}: {r}')
        if h<0 or f<=0: raise ValueError(f'Invalid row: {r}')
        out.append((f,h))
    return out

def intervals(rows,start,stop,label):
    # First count starts at actual run/resume boundary. Counts crossing a boundary
    # are discarded, never prorated. Duplicate/nonmonotonic rows stop the analysis.
    prev=start; result=[]; skipped=[]
    for end,hits in rows:
        if end<=start: continue
        if end>stop: break
        if end<=prev: raise ValueError(f'Non-increasing frame count in {label}: {end}')
        delta=end-prev
        # Normal records are 128k; first after fresh warmup can be longer.
        # Known boundary at resume starts fresh logging. Reject unusually long
        # gaps (other than first fresh log) instead of assigning missing counts.
        if (delta>128_000 and not (label=='original' and prev==0)) or delta%12_800:
            skipped.append((prev,end)); prev=end; continue
        result.append(dict(segment=label,start_frame=prev,end_frame=end,frames=delta,goal_hits=hits,goals_per_trial=hits*5400/delta))
        prev=end
    return result,skipped

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--end-frame',type=int,default=500_006_400); p.add_argument('--out-dir',type=Path,default=Path('results/joint32_training_curve_500006400')); p.add_argument('--window-frames',type=int,default=5_000_000); a=p.parse_args()
    if a.end_frame<RESUME_226 or a.window_frames<=0: p.error('expected target >= 169M and positive window')
    old=read(a.root/'metrics_32actors.csv'); new=read(a.root/'metrics_recovered_from_000080000000.csv')
    segments=[('original',old,0,RECOVERY),('recovered',new,RECOVERY,RESUME),('continued_169m',new,RESUME,RESUME_226),('continued_226m',new,RESUME_226,a.end_frame)]
    rows=[]; gaps=[]; summaries=[]
    for label,data,start,stop in segments:
        rr,sk=intervals(data,start,stop,label); rows.extend(rr); gaps.extend((label,*s) for s in sk)
        summaries.append(dict(segment=label,expected_start=start,expected_end=stop,first_observed_start=rr[0]['start_frame'] if rr else None,last_observed_end=rr[-1]['end_frame'] if rr else None,intervals=len(rr)))
    if not rows: raise RuntimeError('No valid log intervals')
    if a.out_dir.exists(): raise FileExistsError(f'Choose a new output directory: {a.out_dir}')
    a.out_dir.mkdir(parents=True)
    fig,ax=plt.subplots(figsize=(11,5.5))
    for label,_,_,_ in segments:
        rr=[r for r in rows if r['segment']==label]
        # Split at gaps; rolling rate uses all complete intervals in trailing window.
        blocks=[]
        for r in rr:
            if not blocks or blocks[-1][-1]['end_frame']!=r['start_frame']: blocks.append([])
            blocks[-1].append(r)
        for k,block in enumerate(blocks):
            x=np.array([r['end_frame'] for r in block]); start=np.array([r['start_frame'] for r in block]); h=np.array([r['goal_hits'] for r in block]); d=x-start
            y=h*5400/d; smooth=[]
            for i in range(len(x)):
                j=int(np.searchsorted(start,x[i]-a.window_frames,side='left')); j=min(j,i)
                smooth.append(h[j:i+1].sum()*5400/d[j:i+1].sum())
            for r,s in zip(block,smooth): r['rolling_goals_per_trial']=float(s)
            ax.plot(x/1e6,y,color='0.65',alpha=.35,lw=.65)
            ax.plot(x/1e6,smooth,lw=1.9,label=f'{label} (~{a.window_frames/1e6:g}M trailing frames)' if k==0 else None)
    for f,lab in [(RECOVERY,'80M replay reset'),(RESUME,'169M resume'),(RESUME_226,'226M resume')]: ax.axvline(f/1e6,ls='--',color='0.4',lw=1,label=lab)
    ax.set(xlim=(0,a.end_frame/1e6),ylim=(0,None),xlabel='Aggregate environment frames (millions)',ylabel='Training goals / 90-s episode equivalent',title='Joint-32 online learning curve'); ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=9); fig.tight_layout()
    fig.savefig(a.out_dir/'training_curve.png',dpi=220); fig.savefig(a.out_dir/'training_curve.svg'); plt.close(fig)
    with (a.out_dir/'training_curve.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
    report={'target_frame':a.end_frame,'last_logged_frame':rows[-1]['end_frame'],'segments':summaries,'skipped_gaps':gaps,'last_interval_goals_per_trial':rows[-1]['goals_per_trial'],'last_rolling_goals_per_trial':rows[-1]['rolling_goals_per_trial'],'note':'Training episode equivalents, not frozen-policy evaluation. No invented values at missing intervals. Warmup included in first logged original interval.'}
    (a.out_dir/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('SAVED',a.out_dir)
if __name__=='__main__':main()
