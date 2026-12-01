#!/usr/bin/env python3
"""Fixed-denominator revisit completion curves and PPT tables (read-only)."""
import argparse, csv, json
from pathlib import Path
from collections import Counter, defaultdict
import math

MODELS=[('0M',0,'joint32_0m_1000ep_full'),('~100M',80000000,'joint32_80m_1000ep_v2'),('~200M',226572800,'joint32_226m_1000ep_v2'),('500M',500006400,'joint32_500m_1000ep')]
N=1350

def readcsv(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def yes(x):
    if str(x).strip().lower() in ('1','1.0','true'): return True
    if str(x).strip().lower() in ('0','0.0','false'): return False
    raise ValueError(f'Unknown success value: {x!r}')

def ratio(s,n): return 100*s/n if n else None

def analyze(src,label,frames,n):
    meta=json.loads((src/'summary.json').read_text())
    if meta['checkpoint_frames']!=frames or meta['episodes']!=n: raise ValueError(f'{src}: checkpoint/episode mismatch')
    eps=readcsv(src/'episode_metrics.csv')
    goals={int(r['episode']):int(r['goals']) for r in eps}
    if len(eps)!=n or len(goals)!=n or set(goals)!=set(range(n)) or min(goals.values())<0 or sum(goals.values())!=meta['behavior']['total_goals']: raise ValueError(f'{src}: episode/goal audit failed')
    attempts=defaultdict(list)
    for r in readcsv(src/'return_attempts.csv'):
        ep=int(r['episode']); ix=int(r['attempt']); start=int(r['start_step']); elapsed=int(r['elapsed_actions']); success=yes(r['success'])
        if ep not in goals or ix<1 or not 1<=start<=N or not 0<=elapsed<=N-start: raise ValueError(f'{src}: invalid revisit row {r}')
        if start==N:
            if success or elapsed!=0: raise ValueError(f'{src}: invalid terminal row')
            continue # no action remains; no revisit opportunity
        if elapsed<1: raise ValueError(f'{src}: empty attempt')
        attempts[ep].append((ix,start,elapsed,success))
    for ep,g in goals.items():
        rr=sorted(attempts[ep]); successes=sum(r[3] for r in rr)
        if successes!=max(g-1,0) or [r[0] for r in rr]!=list(range(1,len(rr)+1)) or len(rr)-successes not in (0,1) or (g==0 and rr): raise ValueError(f'{src}: revisit/goal count mismatch ep {ep}')
        for i,(_,start,elapsed,success) in enumerate(rr):
            if not success and (i!=len(rr)-1 or start+elapsed!=N): raise ValueError(f'{src}: invalid unfinished attempt ep {ep}')
            if i+1<len(rr) and start+elapsed!=rr[i+1][1]: raise ValueError(f'{src}: broken reward chain ep {ep}')
        # An episode with a first reward before the terminal action must have a first attempt.
        # A last successful reward before terminal action must have a subsequent attempt.
        if rr and rr[-1][3] and rr[-1][1]+rr[-1][2]!=N: raise ValueError(f'{src}: missing final attempt ep {ep}')
    for r in eps:
        ep=int(r['episode']); first=r['first_hit_action']
        if goals[ep]>0:
            t=int(first)
            if not 1<=t<=N or (t<N and not attempts[ep]) or (attempts[ep] and attempts[ep][0][1]!=t): raise ValueError(f'{src}: first hit mismatch ep {ep}')
        elif first!='': raise ValueError(f'{src}: unexpected first hit ep {ep}')
    hit=sum(g>=1 for g in goals.values()); first=sum(g>=2 for g in goals.values()); second=sum(g>=3 for g in goals.values())
    first_attempts=sum(bool(rr) for rr in attempts.values()); all_n=sum(len(rr) for rr in attempts.values()); all_s=sum(max(g-1,0) for g in goals.values())
    result=dict(model=label,checkpoint_frames=frames,source=str(src),episodes=n,first_hit_episodes=hit,first_revisit_episodes=first,first_revisit_ep_percent=ratio(first,n),second_revisit_episodes=second,second_revisit_ep_percent=ratio(second,n),first_revisit_attempts=first_attempts,first_revisit_conditional_percent=ratio(first,first_attempts),all_revisit_successes=all_s,all_revisit_attempts=all_n,all_revisit_unfinished=all_n-all_s,all_revisit_percent=ratio(all_s,all_n),revisits_per_episode=all_s/n)
    print(f'AUDIT PASS | {label}: first revisit {first}/{n} EP; all revisits {all_s}/{all_n} attempts',flush=True)
    groups = {'First Revisit': [r for rr in attempts.values() for r in rr if r[0]==1],
              'All Revisits': [r for rr in attempts.values() for r in rr]}
    result['metrics'] = {}
    for phase, rr in groups.items():
        denom = n if phase == 'First Revisit' else len(rr)
        successes = [r[2] for r in rr if r[3]]
        if len(successes) != (first if phase == 'First Revisit' else all_s):
            raise ValueError(f'{src}: success count mismatch {phase}')
        counts = [sum(t <= h*15 for t in successes) for h in (5,10,20,40)] + [len(successes)]
        if counts != sorted(counts) or counts[-1] > denom:
            raise ValueError(f'{src}: non-monotone or invalid counts {phase}')
        old_key = 'first_revisit_horizons' if phase == 'First Revisit' else 'all_revisit_horizons'
        old_audit = {}
        for h in (5,10,20,40):
            eligible = [r for r in rr if r[1] <= N-h*15]
            old_count = sum(r[3] and r[2] <= h*15 for r in eligible)
            old = meta[old_key][str(h*15)]['full_horizon_at_start']
            if (old_count,len(eligible)) != (old['successes'],old['eligible']):
                raise ValueError(f'{src}: old horizon audit failed {phase} {h}s')
            old_audit[str(h)] = dict(successes=old_count,eligible=len(eligible))
        result['metrics'][phase] = dict(denominator=denom, counts=dict(zip(('5','10','20','40','overall'),counts)),
            rates_percent=dict(zip(('5','10','20','40','overall'),[ratio(c,denom) for c in counts])),
            mean_success_time_s=sum(successes)/len(successes)/15 if successes else None,
            old_full_horizon_audit=old_audit)
    result['first_revisit_given_first_hit_percent'] = {k:ratio(v,hit) for k,v in result['metrics']['First Revisit']['counts'].items()}
    return result


KEYS=('5','10','20','40','overall')
PHASES=('First Revisit','All Revisits')
COLORS=['#4daf4a','#377eb8','#ff7f00','#984ea3','#34495e']

def plot(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    for i,phase in enumerate(PHASES,1):
        fig,ax=plt.subplots(figsize=(11,5.5)); x=np.arange(len(rows)); width=.155
        for j,k in enumerate(KEYS):
            vals=[r['metrics'][phase]['rates_percent'][k] for r in rows]
            xx=x+(j-2)*width
            ax.bar(xx,[np.nan if v is None else v for v in vals],width=width,color=COLORS[j],label=f'Within {k} s' if k!='overall' else 'Overall (episode end)')
            for pos,v in zip(xx,vals):
                ax.annotate('N/A' if v is None else f'{v:.1f}%',(pos,0 if v is None else v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
        ax.set(xticks=x,xticklabels=[r['model'] for r in rows],ylim=(0,115),ylabel='Completion rate (%)',title=f'{phase}: fixed-denominator success rates')
        ax.set_yticks(range(0,101,20));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.legend(loc='upper left',ncols=3,fontsize=9)
        note='Denominator: all evaluated episodes' if i==1 else 'Denominator: all initiated revisit attempts (fixed within checkpoint)'
        fig.text(.5,.015,note+' | 90 s/episode | 0M reconstructed',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.045,1,1))
        for ext in ('png','svg'):fig.savefig(out/f'{i:02d}_{phase.lower().replace(" ","_")}_fixed.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)

def tables(out,rows):
    headers=['Metric']+[r['model'] for r in rows]
    lines=[]; csvrows=[]
    for phase in PHASES:
        lines += ['## '+phase,'| '+' | '.join(headers)+' |','|---|---:|---:|---:|---:|']
        for k in ('overall','5','10','20','40'):
            cells=[]
            for r in rows:
                m=r['metrics'][phase]; c=m['counts'][k]; d=m['denominator']; v=m['rates_percent'][k]
                cells.append('N/A' if v is None else f'{v:.1f}% ({c:,}/{d:,})')
                csvrows.append(dict(model=r['model'],checkpoint_frames=r['checkpoint_frames'],phase=phase,horizon_seconds=k,successes=c,denominator=d,rate_percent=v))
            lines.append('| '+('Overall' if k=='overall' else f'Within {k} s')+' | '+' | '.join(cells)+' |')
        lines.append('| Mean successful time | '+' | '.join('N/A' if r['metrics'][phase]['mean_success_time_s'] is None else f"{r['metrics'][phase]['mean_success_time_s']:.1f} s" for r in rows)+' |')
        lines.append('')
    lines+=['## Supplement: First Revisit given First Hit','| '+' | '.join(headers)+' |','|---|---:|---:|---:|---:|']
    for k in ('overall','5','10','20','40'):
        lines.append('| '+('Overall' if k=='overall' else f'Within {k} s')+' | '+' | '.join('N/A' if r['first_revisit_given_first_hit_percent'][k] is None else f"{r['first_revisit_given_first_hit_percent'][k]:.1f}% ({r['metrics']['First Revisit']['counts'][k]}/{r['first_hit_episodes']})" for r in rows)+' |')
    text='\n'.join(lines)+'\n';(out/'comparison_tables.md').write_text(text,encoding='utf-8');print(text)
    with (out/'success_counts.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for (_,frames,folder),tag in zip(MODELS,['0','80','226','500']):p.add_argument('--dir'+tag,type=Path,default=Path('results')/folder)
    p.add_argument('--out-dir',type=Path,default=Path('results/joint32_revisit_fixed_denominator_1000ep'))
    p.add_argument('--expected-episodes',type=int,default=1000);a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError(f'Output exists: {a.out_dir}; choose --out-dir')
    rows=[analyze(src,label,frames,a.expected_episodes) for src,(label,frames,_) in zip([a.dir0,a.dir80,a.dir226,a.dir500],MODELS)]
    a.out_dir.mkdir(parents=True,exist_ok=False)
    tables(a.out_dir,rows);plot(a.out_dir,rows)
    (a.out_dir/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    (a.out_dir/'README.md').write_text('''# Fixed-denominator revisit completion rates

First Revisit: number of episodes with a successful first revisit within h seconds after first hit, divided by ALL evaluated episodes. Overall = episodes reaching goal at least twice before episode end / all episodes. Episodes without first hit or observed revisit success contribute zero. All Revisits: successful returns within h seconds of previous reward / all initiated revisit attempts, including final unfinished attempts; no attempt starts after a reward at the final action. Overall = all observed successful returns / all initiated returns. Same denominator for 5/10/20/40s and overall within each model/phase. 15 actions/s, 4 frames/action, 90s episode. Success includes every observed completion within h, even if less than h time remained at the start. Incomplete attempts are counted as not completed within the observed episode, NOT assumed permanently failed; these are observed completion fractions under the actual episode protocol, not censoring-adjusted estimates of intrinsic revisit probability. The supplementary conditional table uses all first-hit episodes as denominator, also fixed. Mean time uses all successful returns only (raw reward-to-reward durations). All Revisits includes First Revisit and is attempt-weighted; repeated attempts are dependent. Old full_horizon_at_start counts verified against source summary, not used in new percentages. 0M reconstructed with pretrained Grid/Vision and untrained actor. ~100M=80000000; ~200M=226572800; 500M=500006400 frames. No raw files changed. No statistical significance claim.
''',encoding='utf-8')
    print('FINISHED |',a.out_dir,flush=True)
if __name__=='__main__':main()
