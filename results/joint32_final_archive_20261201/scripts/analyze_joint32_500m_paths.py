#!/usr/bin/env python3
"""Read-only path analysis of existing Joint-32 evaluation CSV. No simulator required."""
import argparse,csv,json,math
from pathlib import Path
from itertools import groupby
from collections import Counter
import numpy as np
FPS=15; N=1350; H=(75,150,300,600)
PHASES=('First Hit','First Revisit','Later Revisits','All Revisits')
EDGES=np.array([0,.5,1,1.5,2,2.5,3,4,np.inf])
COLS=('action_step','x','y','debug_goal_x','debug_goal_y','reward','next_x','next_y','prior_hits','since_teleport_actions')
def episodes(path):
    seen=set()
    with path.open(newline='') as f:
        rd=csv.DictReader(f)
        if not set(COLS+('episode',)).issubset(rd.fieldnames or []): raise ValueError('Missing columns: '+str(set(COLS+('episode',))-set(rd.fieldnames or [])))
        for key,g in groupby(rd,key=lambda r:int(r['episode'])):
            if key in seen: raise ValueError('Noncontiguous episode')
            seen.add(key); a=np.array([[float(r[k]) for k in COLS] for r in g])
            if a.shape!=(N,len(COLS)) or not np.isfinite(a).all() or not np.array_equal(a[:,0],np.arange(1,N+1)):raise ValueError(f'Bad episode {key}')
            hits=a[:,5]>0
            if not np.array_equal(a[:,8],np.cumsum(hits)-hits):raise ValueError(f'Bad reward indexing {key}')
            if not np.allclose(a[:-1,6:8],a[1:,1:3],atol=1e-5,rtol=0):raise ValueError(f'Post/pre observation discontinuity {key}')
            if not np.allclose(a[:,3:5],a[0,3:5],atol=1e-6,rtol=0):raise ValueError(f'Goal changed {key}')
            yield key,a

def measure(ep,a,sign,threshold,near):
    hits=np.flatnonzero(a[:,5]>0); goal=a[0,3:5]*[1,sign]
    for ix,(s,e) in enumerate(zip(np.r_[0,hits+1],np.r_[hits+1,N])):
        if s>=e:continue
        s,e=int(s),int(e); success=bool(a[e-1,5]>0); p=a[s:e,1:3]; d=np.linalg.norm(p-goal,axis=1)
        jumps=np.flatnonzero(np.linalg.norm(np.diff(p,axis=0),axis=1)>threshold)
        trim=0; status='ok'
        # A delayed relocation is plausible only just after reward and near old goal.
        # Do not silently treat later jumps or ambiguous near-goal starts as locomotion.
        if ix and len(jumps) and jumps[0]<3 and d[0]<=near:
            trim=int(jumps[0]+1); status='delayed_teleport_trimmed'
        if np.any(jumps>=trim):status='unresolved_jump'
        elif ix and not trim and d[0]<=near:status='near_goal_start_ambiguous'
        q=p[trim:]; start_d=float(np.linalg.norm(q[0]-goal)); end_d=float(np.linalg.norm(q[-1]-goal)); length=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()); direct=float(np.linalg.norm(q[-1]-q[0]));
        valid=status in ('ok','delayed_teleport_trimmed'); eligible_eff=valid and success and length>=.005 and len(q)>=2
        r=dict(episode=ep,attempt=ix,phase=PHASES[min(ix,2)],success=int(success),raw_start_action=s+1,analysis_start_action=s+trim+1,trim_actions=trim,duration_actions=e-s-trim,duration_seconds=(e-s-trim)/FPS,available_actions=N-s-trim,raw_initial_distance_m=float(d[0]),initial_distance_m=start_d,final_observed_distance_m=end_d,path_length_m=length if valid else None,direct_endpoint_distance_m=direct if valid else None,path_efficiency=min(1.,direct/length) if eligible_eff else None,radial_efficiency=(start_d-end_d)/length if eligible_eff else None,quality=status,usable=int(valid),goal_x=float(goal[0]),goal_y=float(goal[1]))
        yield r,q.copy()

def mean(x):return float(np.mean(x)) if len(x) else None
def median(x):return float(np.median(x)) if len(x) else None
def write_csv(path,rows):
    if not rows:raise ValueError('Empty output '+str(path))
    with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def subsets(rows,g):return [r for r in rows if r['usable'] and (r['phase']==g or (g==PHASES[3] and r['attempt']>0))]
def summarize(rows):
    eff=[]; bins=[]
    for g in PHASES:
        sub=subsets(rows,g); ok=[r for r in sub if r['success']]; vals=[r['path_efficiency'] for r in ok if r['path_efficiency'] is not None]; rad=[r['radial_efficiency'] for r in ok if r['radial_efficiency'] is not None]
        eff.append(dict(phase=g,attempts=len(sub),successes=len(ok),censored=len(sub)-len(ok),efficiency_n=len(vals),mean_efficiency=mean(vals),median_efficiency=median(vals),mean_radial_efficiency=mean(rad),median_radial_efficiency=median(rad),mean_success_time_s=mean([r['duration_seconds'] for r in ok]),median_success_time_s=median([r['duration_seconds'] for r in ok]),mean_initial_distance_m=mean([r['initial_distance_m'] for r in sub])))
        for lo,hi in zip(EDGES[:-1],EDGES[1:]):
            b=[r for r in sub if lo<=r['initial_distance_m']<hi]; label=f'{lo:g}–{hi:g}' if np.isfinite(hi) else f'{lo:g}+'; successes=[r for r in b if r['success']]; vv=[r['path_efficiency'] for r in successes if r['path_efficiency'] is not None]
            row=dict(phase=g,distance_bin=label,lo_m=float(lo),hi_m=float(hi) if np.isfinite(hi) else None,attempts=len(b),successes=len(successes),censored=len(b)-len(successes),efficiency_n=len(vv),median_efficiency=median(vv),median_success_time_s=median([r['duration_seconds'] for r in successes]),mean_success_time_s=mean([r['duration_seconds'] for r in successes]))
            for h in H:
                eligible=[r for r in b if r['available_actions']>=h]; n=sum(r['success'] and r['duration_actions']<=h for r in eligible); k=f'{h//FPS}s';row[k+'_eligible']=len(eligible);row[k+'_successes']=n;row[k+'_rate']=n/len(eligible) if eligible else None
            bins.append(row)
    return eff,bins

def plots(out,rows,bins,examples):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    phases=PHASES[:3]; colors=['#377eb8','#ff7f00','#4daf4a']
    fig,ax=plt.subplots(3,3,figsize=(10,10),squeeze=False)
    for j,(g,items) in enumerate(zip(phases,examples)):
        for i,axis in enumerate(ax[j]):
            axis.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect='equal');axis.grid(alpha=.2)
            if i>=len(items):axis.set_title(g+' | no sample');continue
            r,p=items[i]; goal=np.array([r['goal_x'],r['goal_y']]);axis.plot(p[:,0],p[:,1],color=colors[j],lw=1.3);axis.plot([p[0,0],p[-1,0]],[p[0,1],p[-1,1]],'--',color='gray',lw=1);axis.scatter(*p[0],marker='o',c='black',s=22,label='Start');axis.scatter(*p[-1],marker='x',c='purple',s=30,label='Last observed');axis.scatter(*goal,marker='*',c='green',s=90,label='Goal');axis.set_title(f"{g} | ep {r['episode']}, #{r['attempt']}\n{r['duration_seconds']:.1f}s, efficiency={r['path_efficiency']:.2f}",fontsize=9)
    ax[0,0].legend(fontsize=7,loc='upper left');fig.tight_layout();fig.savefig(out/'01_representative_paths.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));data=[[r['path_efficiency'] for r in subsets(rows,g) if r['path_efficiency'] is not None] for g in phases];ax.boxplot([v if v else [np.nan] for v in data],tick_labels=phases,showfliers=False);ax.set(ylabel='Endpoint path efficiency',ylim=(0,1.04));ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'02_path_efficiency.png',dpi=170);plt.close(fig)
    def lines(field,filename,ylabel,groups=phases,ylim=None):
        fig,ax=plt.subplots(figsize=(9,5));
        for g in groups:
            b=[r for r in bins if r['phase']==g];ax.plot([r['distance_bin'] for r in b],[np.nan if r[field] is None else r[field] for r in b],marker='o',label=g)
        ax.set(xlabel='Initial goal distance (m)',ylabel=ylabel);ax.grid(alpha=.2);ax.legend();
        if ylim:ax.set_ylim(*ylim)
        fig.tight_layout();fig.savefig(out/filename,dpi=170);plt.close(fig)
    lines('median_efficiency','03_efficiency_by_distance.png','Median endpoint efficiency (successful attempts)',ylim=(0,1.04));lines('median_success_time_s','04_time_by_distance.png','Median arrival time (successful attempts, s)')
    for g,tag in [('First Revisit','first'),('All Revisits','all')]:
        b=[r for r in bins if r['phase']==g];fig,ax=plt.subplots(figsize=(9,5))
        for h in H:
            k=f'{h//FPS}s';ax.plot([r['distance_bin'] for r in b],[np.nan if r[k+'_rate'] is None else r[k+'_rate'] for r in b],marker='o',label=k)
        ax.set(xlabel='Initial goal distance (m)',ylabel='Arrival fraction (full horizon eligible)',ylim=(0,1.04),title=g);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'05_revisit_success_{tag}.png',dpi=170);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',type=Path,default=Path('results/joint32_500m_1000ep'));p.add_argument('--out-dir',type=Path,default=Path('results/joint32_500m_paths_1000ep'));p.add_argument('--jump-threshold',type=float,default=.15);p.add_argument('--near-goal',type=float,default=.25);p.add_argument('--expected-episodes',type=int,default=1000);a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError('Output exists; use new --out-dir')
    if a.jump_threshold<=0 or a.near_goal<=0:raise ValueError('Thresholds must be positive')
    src=a.input_dir/'step_samples.csv'; meta=json.loads((a.input_dir/'summary.json').read_text());sign=int(meta['goal_y_sign']);
    if sign not in (-1,1) or meta['checkpoint_frames']!=500006400 or meta['episodes']!=a.expected_episodes:raise ValueError('Unexpected evaluation metadata')
    rows=[];n=0; reward_dist=[]
    for ep,data in episodes(src):
        n+=1; h=data[:,5]>0;reward_dist.extend(np.linalg.norm(data[h,1:3]-data[h,3:5]*[1,sign],axis=1));rows.extend(r for r,_ in measure(ep,data,sign,a.jump_threshold,a.near_goal))
        if n%100==0:print(f'ANALYZED | {n}/{a.expected_episodes}',flush=True)
    if n!=a.expected_episodes or sum(r['success'] for r in rows)!=meta['behavior']['total_goals'] or not reward_dist or np.median(reward_dist)>.4:raise ValueError('Episode/reward/goal-axis audit failed')
    eff,bins=summarize(rows); selected=[]
    for g in PHASES[:3]:
        q=sorted([r for r in subsets(rows,g) if r['path_efficiency'] is not None],key=lambda r:(r['path_efficiency'],r['episode'],r['attempt']));selected.append([q[round((len(q)-1)*v)] for v in (.25,.5,.75)] if q else [])
    wanted={(r['episode'],r['attempt']) for group in selected for r in group}; paths={}
    for ep,data in episodes(src):
        if any(k[0]==ep for k in wanted):
            for r,q in measure(ep,data,sign,a.jump_threshold,a.near_goal):
                k=(ep,r['attempt'])
                if k in wanted:paths[k]=q
    examples=[[(r,paths[(r['episode'],r['attempt'])]) for r in group] for group in selected]
    a.out_dir.mkdir(parents=True,exist_ok=False);write_csv(a.out_dir/'attempt_paths.csv',rows);write_csv(a.out_dir/'path_efficiency_summary.csv',eff);write_csv(a.out_dir/'distance_binned_metrics.csv',bins)
    audit={g:dict(Counter(r['quality'] for r in rows if r['phase']==g or (g==PHASES[3] and r['attempt']>0))) for g in PHASES}
    summary=dict(episodes=n,checkpoint_frames=meta['checkpoint_frames'],goal_y_sign=sign,median_pre_reward_goal_distance_m=float(np.median(reward_dist)),jump_threshold_m=a.jump_threshold,near_goal_threshold_m=a.near_goal,quality_counts=audit,phase_metrics=eff,distance_bins=bins,example_selection='successful usable attempts at 25th, 50th, 75th percentiles of endpoint path efficiency, separately per phase',notes=['Delayed teleport: first within-segment displacement > threshold in first 3 intervals, only if starting near goal; trim through this jump. Other large jumps and near-goal starts without detected jump are excluded as ambiguous. Heuristic, not definitive event reconstruction.','Path ends at last pre-action observation; reward and episode-reset transitions excluded. Efficiency=observed endpoint chord / observed path length, not exact center-to-center goal efficiency. Radial efficiency=(initial goal distance-final observed distance)/observed path length.','Successful attempts only for efficiency and arrival time; horizon success uses available episode time at adjusted start, excludes insufficient horizon at start. Rates may differ from previous unadjusted report.','Descriptive attempt-weighted results; All Revisits includes First Revisit. Repeated attempts within an episode are dependent. No inferential CI.','Distance bins 0.5m; thresholds chosen for diagnostic purposes. Check quality counts and sensitivity to threshold before interpreting.'])
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));plots(a.out_dir,rows,bins,examples);print(json.dumps({'quality_counts':audit,'phase_metrics':eff},indent=2));print('FINISHED |',a.out_dir,flush=True)
if __name__=='__main__':main()
