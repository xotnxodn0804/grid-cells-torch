#!/usr/bin/env python3
"""Generate five same-episode 3x3 trajectory figures for each of 0M, 80M, 226M.
Read-only evaluation CSV analysis; no external project-module imports.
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




MODELS=[('0M',0,'0m','joint32_0m_1000ep_full'),('~100M',80000000,'80m','joint32_80m_1000ep_v2'),('~200M',226572800,'226m','joint32_226m_1000ep_v2')]

def scan(src,meta,expected,sign):
    paths={}; counts={}; dist=[]
    for ep,a in episodes(src/'step_samples.csv'):
        hits=np.flatnonzero(a[:,5]>0); counts[ep]=len(hits)
        if len(hits):dist.extend(np.linalg.norm(a[hits,1:3]-a[hits,3:5]*[1,sign],axis=1).tolist())
        # Same segmentation, teleport heuristic and efficiency as final analysis.
        paths[ep]={i:(r,q) for r,q in measure(ep,a,sign,.15,.25) if (i:=r['attempt'])<3}
        if len(counts)%100==0:print(f'READ | {src.name} | {len(counts)}/{expected}',flush=True)
    if sorted(counts)!=list(range(expected)) or sum(counts.values())!=meta['behavior']['total_goals']:
        raise ValueError(f'{src}: episode/reward audit failed')
    with (src/'episode_metrics.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    if len(rows)!=expected or {int(r['episode']):int(r['goals']) for r in rows}!=counts:
        raise ValueError(f'{src}: episode_metrics audit failed')
    if dist and np.median(dist)>.4:raise ValueError(f'{src}: goal coordinate audit failed')
    return paths,counts,float(np.median(dist)) if dist else None

def select(paths,counts,n,seed):
    rng=np.random.default_rng(seed)
    complete=sorted([ep for ep,d in paths.items() if all(i in d and d[i][0]['path_efficiency'] is not None for i in range(3))],key=lambda ep:(paths[ep][1][0]['path_efficiency'],ep))
    if len(paths)<3*n:raise ValueError(f'Need at least {3*n} distinct episodes')
    if len(complete)>=3*n:
        groups=np.array_split(complete,3)
        picks=[rng.choice(g,size=n,replace=False).tolist() for g in groups]
        panels=[[int(ep) for ep in col] for col in zip(*picks)]
        method='Random without replacement: one episode per first-revisit efficiency tercile per figure, among complete usable triplets.'
    else:
        # Retain every available complete case; fill from real episodes with fewer usable successes.
        used=set(complete)
        remaining=[ep for ep in paths if ep not in used]
        rng.shuffle(remaining)
        remaining.sort(key=lambda ep:(sum(r['path_efficiency'] is not None for r,_ in paths[ep].values()),min(counts[ep],3)),reverse=True)
        chosen=complete+remaining[:3*n-len(complete)]
        rng.shuffle(chosen)
        panels=[chosen[i:i+3] for i in range(0,3*n,3)]
        method='Insufficient complete usable triplets: retain all complete cases, fill with distinct real episodes prioritized by number of usable successful paths, then reward count; shuffle across figures. No synthetic paths.'
    flat=[ep for panel in panels for ep in panel]
    assert len(flat)==3*n and len(set(flat))==3*n
    return panels,complete,method

def draw(folder,label,idx,eps,paths,counts,dpi):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,ax=plt.subplots(3,3,figsize=(10,10),squeeze=False)
    panel_records=[]
    for j,ep in enumerate(eps):
        d=paths[ep]; goal=[d[0][0]['goal_x'],d[0][0]['goal_y']]
        for i in range(3):
            a=ax[i,j];phase=ROW_PHASE[i]
            a.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal');a.grid(alpha=.2)
            if j==0:a.set_ylabel(phase,fontsize=10)
            a.scatter(*goal,marker='*',c='green',s=105,zorder=5)
            if i not in d:
                a.set_title(f'{phase} | ep {ep}, #{i}\nN/A',fontsize=10)
                a.text(.5,.5,'Attempt not started',ha='center',va='center',transform=a.transAxes,fontsize=10)
                panel_records.append({'episode':ep,'attempt':i,'status':'not_started','goal_x':goal[0],'goal_y':goal[1]});continue
            r,p=d[i]; assert np.allclose(goal,[r['goal_x'],r['goal_y']])
            if not r['usable']:
                a.set_title(f'{phase} | ep {ep}, #{i}\nPath excluded',fontsize=10)
                a.text(.5,.5,r['quality'].replace('_','\n'),ha='center',va='center',transform=a.transAxes,fontsize=9)
            else:
                a.plot(p[:,0],p[:,1],color=ROW_COLOR[i],lw=1.5)
                a.plot([p[0,0],p[-1,0]],[p[0,1],p[-1,1]],'--',color='gray',lw=1)
                a.scatter(*p[0],c='black',s=24,zorder=4);a.scatter(*p[-1],marker='x',c='purple',s=34,zorder=6)
                eff=r['path_efficiency']; value=f'efficiency={eff:.2f}' if eff is not None else ('no hit; eff=N/A' if not r['success'] else 'efficiency=N/A')
                a.set_title(f"{phase} | ep {ep}, #{i}\n{r['duration_seconds']:.1f}s, {value}",fontsize=10)
            panel_records.append(dict(r,status='success' if r['success'] and r['usable'] else ('no_hit' if r['usable'] else 'excluded')))
    handles=[Line2D([],[],marker=m,color=c,linestyle='None',label=l) for m,c,l in [('o','black','Start'),('x','purple','Last observed'),('*','green','Goal')]]
    ax[0,0].legend(handles=handles,fontsize=8,loc='upper left')
    fig.suptitle(f'{label} | Same-episode trajectories',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.97))
    for ext in ('png','svg'):fig.savefig(folder/f'triplets_{idx:02d}.{ext}',dpi=dpi,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    return {'figure':idx,'episodes':eps,'episode_goal_counts':[counts[e] for e in eps],'panels':panel_records}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for (_,_,key,default),arg in zip(MODELS,['0','80','226']):p.add_argument('--dir'+arg,type=Path,default=Path('results')/default)
    p.add_argument('--out-dir',type=Path,default=Path('results/joint32_0m_80m_226m_triplets_5each'))
    p.add_argument('--figures-per-model',type=int,default=5);p.add_argument('--seed',type=int,default=20261201);p.add_argument('--expected-episodes',type=int,default=1000);p.add_argument('--dpi',type=int,default=300);a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError(f'{a.out_dir} exists; use a new --out-dir')
    if a.figures_per_model<1 or a.expected_episodes<3*a.figures_per_model or a.dpi<1:raise ValueError('Invalid arguments')
    sources=[a.dir0,a.dir80,a.dir226];metas=[]
    for src,(_,frames,_,_) in zip(sources,MODELS):
        for f in ('summary.json','episode_metrics.csv','step_samples.csv'):
            if not (src/f).is_file():raise FileNotFoundError(src/f)
        m=json.loads((src/'summary.json').read_text())
        if m['checkpoint_frames']!=frames or m['episodes']!=a.expected_episodes or m['goal_memory']!='on' or m['vision_rate']!=.05 or m['seeds']!=[70000,80000,90000] or m['renderer']!='software':raise ValueError(f'{src}: evaluation metadata mismatch')
        if m['goal_y_sign'] not in (-1,1) and m['behavior']['total_goals']!=0:raise ValueError(f'{src}: uncalibrated goal axis with hits')
        metas.append(m)
    signs={m['goal_y_sign'] for m in metas if m['goal_y_sign'] in (-1,1)}
    if len(signs)!=1:raise ValueError(f'Goal coordinate convention not consistent/calibrated: {signs}')
    sign=next(iter(signs))
    import matplotlib;matplotlib.use('Agg')
    prepared=[]
    for k,(src,m,model) in enumerate(zip(sources,metas,MODELS)):
        paths,counts,dist=scan(src,m,a.expected_episodes,sign)
        panels,complete,method=select(paths,counts,a.figures_per_model,a.seed+k)
        chosen={ep:paths[ep] for panel in panels for ep in panel}
        prepared.append((chosen,counts,dist,panels,len(complete),method))
        print(f'AUDIT PASS | {model[0]} | goals={sum(counts.values())} | complete candidates={len(complete)} | selected={panels}',flush=True)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    summary={}
    for k,((label,frames,key,_),src,m,prep) in enumerate(zip(MODELS,sources,metas,prepared)):
        paths,counts,dist,panels,ncomplete,method=prep;folder=a.out_dir/key;folder.mkdir()
        figures=[draw(folder,label,i,eps,paths,counts,a.dpi) for i,eps in enumerate(panels,1)]
        record={'label':label,'checkpoint_frames':frames,'source':str(src),'source_metadata':m,'episode_count':len(counts),'complete_eligible_count':ncomplete,'selection_seed':a.seed+k,'selection_method':method,'goal_y_sign':sign,'goal_sign_from_other_models':m['goal_y_sign'] is None,'median_pre_reward_goal_distance_m':dist,'figures':figures}
        (folder/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
        (folder/'README.md').write_text(f'# {label} ({frames:,} frames)\n\nSource: {src}\n\nComplete usable triplets: {ncomplete} / {len(counts)}.\n\nSelection: {method}\n\nSame episode and goal in each column. Rows #0, #1, #2 (first hit, first revisit, second revisit). Failed paths are labeled no hit; absent attempts N/A; unusable paths excluded. Goal star is researcher-only. Dashed line connects observed endpoints. Efficiency = endpoint chord / observed path length for successful usable attempts. Pre-action coordinates; delayed teleport heuristic identical to final analysis (0.15 m jump, first 3 intervals, within 0.25 m of goal at raw start). Duration excludes detected teleport delay. Goal sign {sign}; if no hits, sign transferred from other checkpoints under shared coordinate convention. Descriptive selection conditional on success; not representative of population. 0M reconstructed actor with pretrained Grid/Vision. Seed {a.seed+k}.\n',encoding='utf-8')
        summary[key]=record
        print(f'SAVED | {folder} | {len(figures)} PNG + SVG',flush=True)
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(f'FINISHED | {a.out_dir}',flush=True)
if __name__=='__main__':main()
