#!/usr/bin/env python3
"""Two 500M heading figures from existing CSV; no DMLab or training.
Standalone: embeds required heading calibration and path-selection helpers.
"""
import argparse, csv, json
from pathlib import Path
from itertools import groupby
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from types import SimpleNamespace

FPS = 15
N = 1350
COLS = ('action_step','x','y','debug_goal_x','debug_goal_y','reward','next_x','next_y','prior_hits','since_teleport_actions')
ROW_PHASE = {0:'First Hit', 1:'First Revisit', 2:'Later Revisits'}

def angle(x): return np.arctan2(np.sin(x),np.cos(x))

def episodes(path):
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        required={'episode','action_step','x','y','yaw_rad','debug_goal_x','debug_goal_y','action','reward','next_x','next_y'}
        if not required.issubset(reader.fieldnames or []): raise ValueError('Missing columns: '+str(required-set(reader.fieldnames or [])))
        seen=set()
        for key,rows in groupby(reader,key=lambda r:int(r['episode'])):
            if key in seen: raise ValueError('Non-contiguous episode '+str(key))
            seen.add(key)
            a=np.array([[float(r[k]) for k in ('action_step','x','y','yaw_rad','debug_goal_x','debug_goal_y','action','reward','next_x','next_y')] for r in rows],dtype=float)
            if len(a)!=N or not np.array_equal(a[:,0],np.arange(1,N+1)) or not np.isfinite(a).all(): raise ValueError(f'Invalid episode {key}: {len(a)} rows')
            yield key,a

def calibrate(path):
    combos=[(s,o) for s in (1,-1) for o in (0,90,180,270)]
    sums=np.zeros(len(combos)); count=0
    hitdist={1:[],-1:[]}
    for _,a in episodes(path):
        dx=a[:,8]-a[:,1];dy=a[:,9]-a[:,2];d=np.hypot(dx,dy)
        ok=np.isin(a[:,6],[2,3]) & (a[:,7]<=0) & (a[:,0]<N) & (d>=.003) & (d<=.08)
        yaw=a[ok,3]; direct=np.arctan2(dy[ok],dx[ok])+np.pi*(a[ok,6]==3)
        for j,(s,o) in enumerate(combos): sums[j]+=np.cos(s*yaw+np.deg2rad(o)-direct).sum()
        count+=int(ok.sum())
        hits=a[:,7]>0
        for s in hitdist: hitdist[s].extend(np.hypot(a[hits,1]-a[hits,4],a[hits,2]-s*a[hits,5]))
    if count<20 or not hitdist[1]: raise ValueError('Insufficient calibration samples')
    scores=sums/count; i=int(np.argmax(scores)); s,o=combos[i]
    if scores[i]<.30: raise ValueError('Heading calibration failed')
    med={k:float(np.median(v)) for k,v in hitdist.items()}; gs=min(med,key=med.get)
    if med[gs]>.40: raise ValueError('Goal coordinate audit failed')
    return dict(yaw_sign=s,yaw_offset_deg=o,forward_cosine=float(scores[i]),calibration_samples=count,goal_y_sign=gs,goal_hit_median_m=med)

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

hd = SimpleNamespace(calibrate=calibrate, angle=angle)
paths = SimpleNamespace(COLS=COLS, ROW_PHASE=ROW_PHASE, measure=measure, choose_triplets=choose_triplets)

GROUPS=('First Hit','First Revisit','All Revisits')
COLORS=('#377eb8','#ff7f00','#4daf4a')
T=np.arange(76); FPS=15; N=1350

def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(out/(name+'.svg'),bbox_inches='tight')
    plt.close(fig)

def records(path):
    cols=paths.COLS+('yaw_rad','action')
    with path.open(newline='') as f:
        rd=csv.DictReader(f)
        if not set(cols+('episode',))<=set(rd.fieldnames or []): raise ValueError('Missing required columns')
        seen=set()
        for ep, group in groupby(rd,key=lambda r:int(r['episode'])):
            if ep in seen: raise ValueError('Noncontiguous episode')
            seen.add(ep)
            a=np.array([[float(r[k]) for k in cols] for r in group])
            if a.shape!=(N,len(cols)) or not np.isfinite(a).all() or not np.array_equal(a[:,0],np.arange(1,N+1)): raise ValueError(f'Bad episode {ep}')
            hit=a[:,5]>0
            if not np.array_equal(a[:,8],np.cumsum(hit)-hit) or not np.allclose(a[:-1,6:8],a[1:,1:3],atol=1e-5,rtol=0) or not np.allclose(a[:,3:5],a[0,3:5],atol=1e-6,rtol=0): raise ValueError(f'Observation/reward/goal audit failed {ep}')
            yield ep,a

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('results/joint32_500m_1000ep'))
    p.add_argument('--out-dir',type=Path,default=Path('results/joint32_500m_hd_figures'))
    p.add_argument('--triplet-summary',type=Path,default=Path('results/joint32_500m_paths_triplets_1000ep/summary.json'))
    a=p.parse_args()
    if a.out_dir.exists(): raise FileExistsError('Use a new --out-dir')
    meta=json.loads((a.input_dir/'summary.json').read_text()); src=a.input_dir/'step_samples.csv'
    if meta['checkpoint_frames']!=500006400 or meta['episodes']!=1000: raise ValueError('Expected 500M / 1000 EP')
    cal=hd.calibrate(src); sign=cal['goal_y_sign']
    if sign!=meta['goal_y_sign']: raise ValueError('Goal sign mismatch')
    print('CALIBRATION |',cal,flush=True)
    # fields: HD error all valid positions; HD/goal and movement/goal cosine on SAME moving samples.
    sums=np.zeros((3,76,3)); counts=np.zeros_like(sums,dtype=int); active=np.zeros((3,76),int); totals=np.zeros(3,int)
    quality=Counter(); candidates=[]; stored={}; n=0; goals=0
    for ep,z in records(src):
        n+=1; goals+=int((z[:,5]>0).sum())
        for r,xy in paths.measure(ep,z[:,:10],sign,.15,.25):
            ix=r['attempt']; quality[r['quality']]+=1
            if not r['usable']: continue
            s=r['analysis_start_action']-1; seg=z[s:s+r['duration_actions']]; yaw=cal['yaw_sign']*seg[:,10]+np.deg2rad(cal['yaw_offset_deg'])
            if ix<=2 and r['success'] and r['path_efficiency'] is not None:
                candidates.append(r); stored[(ep,ix)]=(r,xy,yaw)
            xy=seg[:,1:3]; delta=seg[:,6:8]-xy; goal=seg[:,3:5]*[1,sign]; gd=goal-xy
            angle=np.arctan2(gd[:,1],gd[:,0]); dist=np.linalg.norm(gd,axis=1); move=np.linalg.norm(delta,axis=1)
            e=np.abs(np.rad2deg(hd.angle(yaw-angle))); valid=dist>=.15
            moving=valid&(seg[:,5]<=0)&(seg[:,0]<N)&(move>=.003)&(move<=.15)
            # Last pre-action position is used for HD. Movement samples require a valid nonreward transition.
            mc=np.cos(np.arctan2(delta[:,1],delta[:,0])-angle)
            v=np.column_stack([np.where(valid,e,np.nan),np.where(moving,np.cos(yaw-angle),np.nan),np.where(moving,mc,np.nan)])[:76]
            mask=np.isfinite(v); k=len(v)
            gs=[0] if ix==0 else ([1,2] if ix==1 else [2])
            for g in gs:
                totals[g]+=1; active[g,:k]+=1; sums[g,:k]+=np.where(mask,v,0); counts[g,:k]+=mask
        if n%100==0: print(f'ANALYZED | {n}/1000',flush=True)
    if n!=1000 or goals!=meta['behavior']['total_goals']: raise ValueError('Episode/reward count mismatch')
    picks, eligible=paths.choose_triplets(candidates)
    if a.triplet_summary.is_file():
        old=json.loads(a.triplet_summary.read_text()); proposed=old['selected_episodes']
        if len(proposed)!=3 or len(set(proposed))!=3 or not all((ep,i) in stored for ep in proposed for i in range(3)): raise ValueError('Prior selected episodes not eligible')
        picks=proposed; selection='Existing same-episode trajectory figure'
    else: selection='First Revisit efficiency 25/50/75% representative episodes among eligible triplets'
    a.out_dir.mkdir(parents=True,exist_ok=False)
    vals=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
    fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True)
    for j,(ax,ylabel,baseline,ylim) in enumerate(zip(axs.flat,['Mean absolute HD error (deg)','Head–goal alignment (cosine)','Movement–goal alignment (cosine)','Active attempts (%)'],[90,0,0,None],[(0,180),(-1,1),(-1,1),(0,100)])):
        for g,(name,c) in enumerate(zip(GROUPS,COLORS)):
            y=vals[g,:,j] if j<3 else 100*active[g]/totals[g] if totals[g] else np.full(76,np.nan)
            ax.plot(T/FPS,y,color=c,label=name,lw=2)
        if baseline is not None: ax.axhline(baseline,color='gray',ls='--',lw=1)
        ax.set(xlim=(0,5),ylim=ylim,ylabel=ylabel); ax.grid(alpha=.18); ax.set_title('ABCD'[j],loc='left',fontweight='bold')
    for ax in axs[1]: ax.set_xlabel('Time since spawn / adjusted teleport (s)')
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.96)); fig.suptitle('500M | Head orientation and goal-directed movement (1,000 episodes)',fontsize=13);fig.tight_layout(rect=(0,0,1,.90));save(fig,a.out_dir,'01_heading_and_movement')
    fig,axs=plt.subplots(3,3,figsize=(10,10)); selected=[]
    for col,ep in enumerate(picks):
        for i in range(3):
            ax=axs[i,col];r,xy,yaw=stored[(ep,i)];goal=np.array([r['goal_x'],r['goal_y']]); ax.plot(xy[:,0],xy[:,1],color=COLORS[i],lw=1.5)
            # At most 10 evenly spaced time samples, not arc-length sampling. HD arrows have fixed length.
            idx=np.unique(np.linspace(0,len(xy)-1,min(10,len(xy)),dtype=int)); ax.quiver(xy[idx,0],xy[idx,1],np.cos(yaw[idx]),np.sin(yaw[idx]),angles='xy',scale_units='xy',scale=1/.18,color='#252525',width=.005,headwidth=3.5,headlength=4,zorder=4)
            ax.scatter(*xy[0],c='black',s=22,zorder=5);ax.scatter(*xy[-1],c='purple',marker='x',s=30,zorder=5);ax.scatter(*goal,c='green',marker='*',s=95,zorder=5)
            ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal');ax.grid(alpha=.18);ax.set_title(f"{paths.ROW_PHASE[i] if i<2 else 'Second Revisit'} | ep {ep}, #{i}\n{r['duration_seconds']:.1f}s, efficiency={r['path_efficiency']:.2f}",fontsize=10)
            selected.append(dict(episode=ep,attempt=i,goal=goal.tolist(),duration_s=r['duration_seconds'],efficiency=r['path_efficiency'],quality=r['quality'],arrow_samples=[dict(action=int(r['analysis_start_action']+k),x=float(xy[k,0]),y=float(xy[k,1]),yaw_deg=float(np.rad2deg(yaw[k])%360)) for k in idx]))
    fig.legend(handles=[Line2D([0],[0],color='#252525',marker='>',label='Head direction (arrows)'),Line2D([0],[0],color='black',marker='o',ls='',label='Start'),Line2D([0],[0],color='purple',marker='x',ls='',label='Last observed'),Line2D([0],[0],color='green',marker='*',ls='',label='Hidden goal')],loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.96),fontsize=9);fig.suptitle('500M | Head direction along same-episode trajectories',fontsize=13);fig.tight_layout(rect=(0,0,1,.92));save(fig,a.out_dir,'02_heading_on_trajectories')
    def clean(v):return float(v) if np.isfinite(v) else None
    summary=dict(checkpoint_frames=500006400,episodes=n,calibration=cal,quality_counts=dict(quality),selection=selection,eligible_triplets=len(eligible),selected_episodes=picks,selected_paths=selected,groups=list(GROUPS),time_s=(T/FPS).tolist(),total_attempts=totals.tolist(),active=active.tolist(),metric_names=['hd_error_deg','matched_hd_goal_cos','matched_movement_goal_cos'],metric_counts=counts.tolist(),metric_values=[[[clean(x) for x in row] for row in group] for group in vals])
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (a.out_dir/'README.md').write_text('''# 500M head direction figures\n\nSource: existing Joint-32 500,006,400-frame checkpoint evaluation, 1,000 episodes, 15 actions/s, 2.5 m square arena, hidden goal, goal memory on (see source summary). No new simulation.\n\n## Figure 1\nA: absolute wrapped angular error between calibrated physical yaw and goal bearing (positions >=0.15 m from goal). B/C: cosine alignment of head and actual displacement with goal bearing, calculated on the **same moving samples** (displacement 0.003–0.15 m, no reward or terminal transition, >=0.15 m from goal). D: proportion of usable attempts still active. All panels use time relative to adjusted spawn/teleport and exclude ambiguous relocation segments. First Revisit is included in All Revisits. Uniform direction references: 90 degrees and cosine 0; not empirical nulls. Each point is a descriptive attempt-weighted mean conditional on still active and valid samples; counts change over time and repeated attempts within an episode are dependent.\n\n## Figure 2\nEach column is one episode, each row attempts #0, #1, #2. The goal is fixed within each column. Black arrows indicate calibrated actual head orientation, not movement, and have fixed length 0.18 m for display only. Up to ten time-spaced observations per path. Goal hidden in actual environment. Path ends at last observed pre-reward position; endpoint efficiency = observed endpoint displacement / observed path length. Selection requires three successful usable paths; this conditions on success.\n\n## Limitations\nTeleport timing is heuristically corrected using the same earlier path analysis (0.15 m jump, near goal 0.25 m). Ambiguous segments excluded; results can differ from original untrimmed heading graphs. No statistical test or causal conclusion about active sensing or HD-like units. Exact values, sample counts, selected episodes and yaw calibration in summary.json.\n''',encoding='utf-8')
    print('FINISHED |',a.out_dir)
if __name__=='__main__':main()
