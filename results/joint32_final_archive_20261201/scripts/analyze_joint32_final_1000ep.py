#!/usr/bin/env python3
"""Joint-32 four-checkpoint behavioral comparison, read-only, no simulator."""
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



LABELS=['0M','~100M','~200M','500M']
FRAMES=[0,80000000,226572800,500006400]
H=[75,150,300,600]
PHASES=['First Hit','First Revisit','All Revisits']
COLORS=['#377eb8','#ff7f00','#4daf4a']

def stat(vals):
    return {'n':len(vals),'mean':float(np.mean(vals)) if vals else None,'median':float(np.median(vals)) if vals else None}

def rate(s,n):return s/n if n else None

def analyze(src,frames,expected):
    meta=json.loads((src/'summary.json').read_text())
    if (meta['checkpoint_frames']!=frames or meta['episodes']!=expected or meta['seeds']!=[70000,80000,90000] or meta['goal_memory']!='on' or meta['vision_rate']!=.05 or meta['renderer']!='software'):
        raise ValueError(f'{src}: evaluation settings mismatch: {meta}')
    sign=meta['goal_y_sign']
    if sign not in (-1,1) and meta['behavior']['total_goals']!=0:raise ValueError('Missing goal axis with positive rewards')
    # If no reward, no successful path metrics exist; do not infer goal sign.
    rows=[]; paths={}; first=[]; returns=[]; goals=[]; ids=[]; dists=[]; audit=Counter()
    for ep,a in episodes(src/'step_samples.csv'):
        ids.append(ep); hits=np.flatnonzero(a[:,5]>0)+1;goals.append(len(hits));first.append(int(hits[0]) if len(hits) else None)
        for i,t in enumerate(hits):
            if t==N:continue
            success=i+1<len(hits); elapsed=int(hits[i+1]-t) if success else N-int(t)
            returns.append({'episode':ep,'attempt':i+1,'start':int(t),'elapsed':elapsed,'success':success})
        if sign in (-1,1):
            dists.extend(np.linalg.norm(a[hits-1,1:3]-a[hits-1,3:5]*[1,sign],axis=1).tolist())
            for r,q in measure(ep,a,sign,.15,.25):
                audit[f"{r['phase']}::{r['quality']}"]+=1
                rows.append(r)
                if r['attempt']<=2 and r['path_efficiency'] is not None:paths[(ep,r['attempt'])]=(r,q)
        if len(ids)%100==0:print(f'ANALYZED | {frames:,} | {len(ids)}/{expected}',flush=True)
    if sorted(ids)!=list(range(expected)) or sum(goals)!=meta['behavior']['total_goals'] or sum(max(g-1,0) for g in goals)!=sum(r['success'] for r in returns):raise ValueError(f'{src}: episode/reward audit failed')
    if dists and np.median(dists)>.4:raise ValueError(f'{src}: goal-axis audit failed')
    # independent audit against episode summary CSV
    with (src/'episode_metrics.csv').open(newline='') as f: ep_rows=list(csv.DictReader(f))
    if len(ep_rows)!=expected or sorted(int(r['episode']) for r in ep_rows)!=list(range(expected)):raise ValueError('episode CSV IDs mismatch')
    lookup={ep:(g,t) for ep,g,t in zip(ids,goals,first)}
    for r in ep_rows:
        if lookup[int(r['episode'])]!=(int(r['goals']),int(r['first_hit_action']) if r['first_hit_action'] else None):raise ValueError('episode CSV reward mismatch')
    horizons={}
    for phase in PHASES:
        horizons[phase]={}
        rr=[r for r in returns if phase!='First Revisit' or r['attempt']==1]
        for h in H+[1350] if phase=='First Hit' else H:
            if phase=='First Hit':
                s=sum(t is not None and t<=h for t in first); n=expected; v={'successes':s,'eligible':n,'rate':rate(s,n)};methods={'full_horizon_at_start':v,'legacy':v}
            else:
                methods={}
                for method in ('full_horizon_at_start','legacy'):
                    good=lambda r:r['success'] and r['elapsed']<=h
                    elig=[r for r in rr if (r['start']<=N-h if method=='full_horizon_at_start' else good(r) or r['elapsed']>=h)]
                    s=sum(good(r) for r in elig);n=len(elig);methods[method]={'successes':s,'eligible':n,'rate':rate(s,n),'excluded':len(rr)-n}
            horizons[phase][str(h//15)]=methods
            old=meta[{'First Hit':'first_hit_horizons','First Revisit':'first_revisit_horizons','All Revisits':'all_revisit_horizons'}[phase]][str(h)]
            for method,v in methods.items():
                ov=old if phase=='First Hit' else old[method]
                if v['successes']!=ov['successes'] or v['eligible']!=ov.get('eligible',ov.get('observable_attempts',ov.get('episodes'))):raise ValueError(f'{src}: saved horizon mismatch {phase} {h} {method}')
    efficiency={}
    for phase in PHASES+['Later Revisits']:
        def matches(r):return (r['attempt']==0 if phase=='First Hit' else r['attempt']==1 if phase=='First Revisit' else r['attempt']>=2 if phase=='Later Revisits' else r['attempt']>=1)
        ok=[r for r in rows if matches(r) and r['success'] and r['usable']]
        ev=[r['path_efficiency'] for r in ok if r['path_efficiency'] is not None]
        dv=[100*r['initial_distance_m']/r['duration_actions'] for r in ok if r['duration_actions']>0 and r['attempt']>0]
        pv=[100*(r['initial_distance_m']-r['final_observed_distance_m'])/r['duration_actions'] for r in ok if r['duration_actions']>0 and r['attempt']>0]
        bins=[]
        for lo,hi in zip([0,.5,1,1.5,2,2.5,3],[.5,1,1.5,2,2.5,3,4]):
            b=[r for r in ok if lo<=r['initial_distance_m']<hi and r['attempt']>0 and r['duration_actions']>0]
            bins.append({'range_m':[lo,hi],'distance_per_action_cm':stat([100*r['initial_distance_m']/r['duration_actions'] for r in b])})
        rr=[r for r in returns if r['success'] and (phase=='All Revisits' or (phase=='First Revisit' and r['attempt']==1) or (phase=='Later Revisits' and r['attempt']>=2))]
        efficiency[phase]={'usable_successes':len(ok),'endpoint_efficiency':stat(ev),'distance_per_action_cm':stat(dv),'observed_progress_per_action_cm':stat(pv),'raw_success_time_s':stat([r['elapsed']/15 for r in rr]) if phase!='First Hit' else stat([t/15 for t in first if t is not None]),'distance_bins':bins}
    eligible=sorted([ep for ep in ids if all((ep,i) in paths for i in (0,1,2))],key=lambda ep:(paths[ep,1][0]['path_efficiency'],ep))
    picks=[]
    for q in (.25,.5,.75):
        if len(picks)==len(eligible):break
        idx=round((len(eligible)-1)*q); candidates=[i for i,ep in enumerate(eligible) if ep not in picks];picks.append(eligible[min(candidates,key=lambda i:abs(i-idx))])
    picks.sort(key=lambda ep:eligible.index(ep))
    selected=[paths[ep,i][0] for ep in picks for i in (0,1,2)]
    result={'source':str(src),'metadata':meta,'episodes':expected,'goals_per_trial':float(np.mean(goals)),'first_hit_success':sum(g>0 for g in goals)/expected,'no_goal_episodes':sum(g==0 for g in goals),'mean_first_hit_time_s':stat([t/15 for t in first if t is not None])['mean'],'horizons':horizons,'efficiency':efficiency,'quality_counts':dict(audit),'eligible_triplet_episodes':len(eligible),'selected_episodes':picks,'selected_paths':selected}
    print(f'AUDIT PASS | {frames:,} | {expected} EP | goals={sum(goals)} | triplet candidates={len(eligible)}',flush=True)
    return result,{(ep,i):paths[ep,i] for ep in picks for i in (0,1,2)}

def savefig(fig,out,name):
    for ext in ('png','svg'):
        fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.15)
    import matplotlib.pyplot as plt
    plt.close(fig)

def trajectory(out,label,result,paths):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(3,3,figsize=(10,10),squeeze=False)
    picks=result['selected_episodes']
    for j in range(3):
        for i,phase in enumerate(['First Hit','First Revisit','Second Revisit']):
            ax=axes[i,j];ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal');ax.grid(alpha=.2)
            if j>=len(picks):ax.set_title(f'{phase} | N/A',fontsize=10);ax.text(.5,.5,'No eligible episode',ha='center',va='center',transform=ax.transAxes,fontsize=9);continue
            r,p=paths[picks[j],i];ax.plot(p[:,0],p[:,1],color=COLORS[i],lw=1.5);ax.plot([p[0,0],p[-1,0]],[p[0,1],p[-1,1]],'--',color='gray',lw=1);ax.scatter(*p[0],c='black',s=24);ax.scatter(*p[-1],marker='x',c='purple',s=34);ax.scatter(r['goal_x'],r['goal_y'],marker='*',c='green',s=105);ax.set_title(f"{phase} | ep {picks[j]}, #{i}\n{r['duration_seconds']:.1f}s, efficiency={r['path_efficiency']:.2f}",fontsize=10)
    handles=[Line2D([],[],marker=m,color=c,linestyle='None',label=l) for m,c,l in [('o','black','Start'),('x','purple','Last observed'),('*','green','Goal')]]
    axes[0,0].legend(handles=handles,fontsize=7,loc='upper left');fig.suptitle(f'{label} | Same-episode trajectories',fontsize=14);fig.tight_layout(rect=(0,0,1,.97));savefig(fig,out,'trajectory')

def table(out,name,title,rows,n,method):
    import matplotlib.pyplot as plt
    headers=['Metric']+LABELS
    fig,ax=plt.subplots(figsize=(11,1.6+.46*len(rows)),facecolor='white');ax.axis('off');ax.set_title(title,loc='left',fontsize=18,fontweight='bold',pad=15)
    tab=ax.table(cellText=rows,colLabels=headers,cellLoc='right',colLoc='right',colWidths=[.40,.15,.15,.15,.15],bbox=[0,.08,1,.84]);tab.auto_set_font_size(False);tab.set_fontsize(12)
    for (i,j),c in tab.get_celld().items():
        c.visible_edges='B';c.set_edgecolor('#d9dfe5' if i else '#83909c');c.set_linewidth(.65 if i else 1.2);c.PAD=.05;c.set_text_props(color='#17212b',weight='bold' if i==0 or j==4 else 'normal',ha='left' if j==0 else 'right')
    fig.text(.08,.04,f'{n} episodes/checkpoint | 0M reconstructed | N/A = no eligible samples | {method}',fontsize=9);savefig(fig,out,name)
    return '\n'.join(['## '+title,'| '+' | '.join(headers)+' |','|---|---:|---:|---:|---:|']+['| '+' | '.join(r)+' |' for r in rows])

def fmt(v,form='.1f',suffix=''):return 'N/A' if v is None else format(v,form)+suffix

def comparison(out,results,n,method):
    import matplotlib.pyplot as plt
    def row(label,fn,form='.1f',suffix=''):return [label]+[fmt(fn(r),form,suffix) for r in results]
    def hr(r,p,h):
        v=r['horizons'][p][str(h)][method]['rate'];return None if v is None else v*100
    nav=[row('Goals / Trial',lambda r:r['goals_per_trial'],'.2f'),row('First Hit success (90 s)',lambda r:100*r['first_hit_success'],suffix='%'),row('Mean First Hit time (success only)',lambda r:r['mean_first_hit_time_s'],suffix=' s')]+[row(f'First Hit within {h} s',lambda r,h=h:hr(r,'First Hit',h),suffix='%') for h in (5,10,20,40)]
    texts=[table(out,'01_navigation','Overall Navigation Performance',nav,n,method)]
    for name,phase in [('02_all_revisits','All Revisits'),('03_first_revisit','First Revisit')]:
        rs=[row(f'Within {h} s',lambda r,h=h:hr(r,phase,h),suffix='%') for h in (5,10,20,40)]+[row('Mean time (successful)',lambda r:r['efficiency'][phase]['raw_success_time_s']['mean'],suffix=' s'),row('Mean distance / action',lambda r:r['efficiency'][phase]['distance_per_action_cm']['mean'],'.2f',' cm')]
        texts.append(table(out,name,phase+' Performance',rs,n,method))
    (out/'comparison_tables.md').write_text('\n\n'.join(texts)+'\n',encoding='utf-8');print('\n\n'.join(texts))
    for key,name,title,ylabel,phases in [('distance_per_action_cm','04_distance_per_step','Distance per action (successful revisits)','Distance / action (cm)',['First Revisit','All Revisits']),('endpoint_efficiency','05_path_efficiency','Observed path straightness (successful attempts)','Endpoint chord / path length',PHASES)]:
        fig,ax=plt.subplots(figsize=(8,4.8));x=np.arange(4);w=.75/len(phases)
        for i,p in enumerate(phases):
            vals=[r['efficiency'][p][key]['mean'] for r in results];xs=x+(i-(len(phases)-1)/2)*w;ax.bar(xs,[np.nan if v is None else v for v in vals],w,label=p,color=COLORS[PHASES.index(p)])
            for xx,v in zip(xs,vals):
                if v is not None:ax.annotate(f'{v:.2f}',(xx,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        ax.set(xticks=x,xticklabels=LABELS,ylabel=ylabel,title=title);ax.grid(axis='y',alpha=.2);ax.legend();ax.margins(y=.16);fig.tight_layout();savefig(fig,out,name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,default in zip(['0','80','226','500'],['joint32_0m_1000ep_full','joint32_80m_1000ep_v2','joint32_226m_1000ep_v2','joint32_500m_1000ep']):p.add_argument('--dir'+key,type=Path,default=Path('results')/default)
    p.add_argument('--out-dir',type=Path,default=Path('results/joint32_final_comparison_1000ep'));p.add_argument('--expected-episodes',type=int,default=1000);p.add_argument('--method',choices=['full_horizon_at_start','legacy'],default='full_horizon_at_start');a=p.parse_args()
    if a.expected_episodes<1:raise ValueError('Invalid episode count')
    if a.out_dir.exists():raise FileExistsError('Choose a new --out-dir; existing data preserved')
    srcs=[a.dir0,a.dir80,a.dir226,a.dir500]
    for src in srcs:
        for f in ['summary.json','episode_metrics.csv','step_samples.csv']:
            if not (src/f).is_file():raise FileNotFoundError(src/f)
    import matplotlib;matplotlib.use('Agg')
    results=[];paths=[]
    for src,frames in zip(srcs,FRAMES):
        r,q=analyze(src,frames,a.expected_episodes);results.append(r);paths.append(q)
    a.out_dir.mkdir(parents=True,exist_ok=False)
    for label,r,q,folder in zip(LABELS,results,paths,['0m','80m','226m','500m']):
        out=a.out_dir/folder;out.mkdir();trajectory(out,label,r,q);(out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));(out/'README.md').write_text(f'# {label}: same-episode paths\n\nSource: {r["source"]}\n\nEach column uses one episode with successful usable attempts #0, #1, #2. Episodes selected at approximately 25/50/75 percentiles of first revisit endpoint efficiency among eligible episodes; no substitution from other episodes. Blank columns if insufficient eligible episodes. Conditional on three successes, not population-representative. Dashed line joins observed endpoints, not goal center. See parent README for definitions and audit.\n',encoding='utf-8')
    comparison(a.out_dir,results,a.expected_episodes,a.method)
    (a.out_dir/'summary.json').write_text(json.dumps({'method':a.method,'models':dict(zip(LABELS,results))},indent=2,allow_nan=False))
    (a.out_dir/'README.md').write_text('''# Joint-32 final behavioral comparison

Purpose: compare goal discovery, revisit performance, path efficiency and distance per action across training checkpoints. 0M reconstructed actor with pretrained Grid/Vision, not an archived initial actor. ~100M=80,000,000; ~200M=226,572,800; 500M=500,006,400 frames. Each episode: 1350 actions, 90 s, 4 frames/action, 15 actions/s. Arena 2.5 x 2.5 m, goal memory ON, vision rate .05, software renderer, seeds 70000/80000/90000. Same seed settings do not imply identical trajectories. Single training run.

Tables: first hit denominator all episodes; revisits use full horizon available at start by default (legacy also saved). Revisit time from reward to next reward; final unfinished attempt censored. First Revisit is #1; All Revisits includes #1. Both horizon definitions use raw reward indices and are cross-checked against source summary. Missing eligible samples = N/A. Means for success time condition on success.

Path analysis: pre-action coordinates, no reward/reset transition. Delayed teleport heuristic: first jump >0.15 m within first three intervals after reward when starting within 0.25 m of goal; trim through jump. Other jumps and ambiguous near-goal starts excluded. Endpoint efficiency = chord to last observed point / observed path length; requires success and >=0.005 m observed path. Distance/action = corrected start-to-goal-center distance / corrected action count, cm/action, successful usable revisits only; includes reward action, excludes detected teleport delay. Goal-center proxy may overstate progress because goal has a collision radius; observed radial progress also saved. Distance bins saved for conditional comparisons. Means attempt-weighted; repeated revisits within episode dependent. Descriptive only, no CI. Path exclusions may differ by model. Trajectories use the same episode per column, conditional on first three hits and usable paths. No raw files modified or removed. No claim about Gridness or neural decoding.

Reproduction: use analyze_joint32_final_1000ep.py, exact checkpoint paths and evaluation metadata in summary.json. Record repository commit and evaluation environment separately if available. Source raw data must be retained until all analyses and validation are complete.
''',encoding='utf-8')
    print('FINISHED |',a.out_dir,flush=True)
if __name__=='__main__':main()
