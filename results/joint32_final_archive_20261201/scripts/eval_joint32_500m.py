#!/usr/bin/env python3
"""Evaluate a frozen Joint-32 checkpoint using the existing 80M/169M evaluator."""
import argparse, csv, json, sys
from itertools import groupby
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
import eval_joint32_80m_vs_169m as base
from train_joint_nav_online import make_models, GridCodeActorCritic
from train_joint_nav_32actors import seed_all, choose_device, digest, ALGORITHM

ROOT=Path('data/checkpoints/joint_nav_32actors_200m')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','eval'],default='check');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--expected-frames',type=int,required=True)
    p.add_argument('--initial-checkpoint',type=Path,default=Path('data/checkpoints/grid1350_online_B_seq_run1/grid_78k_analysis.pt'))
    p.add_argument('--reference-checkpoint',type=Path,default=ROOT/'latest_backup_169m.pt')
    p.add_argument('--episodes',type=int,default=1000);p.add_argument('--device',default='cuda',choices=['cuda','cpu','auto']);p.add_argument('--renderer',default='software',choices=['software','hardware']);p.add_argument('--vision-rate',type=float,default=.05);p.add_argument('--goal-memory',choices=['on','off'],default='on');p.add_argument('--env-seed-base',type=int,default=70000);p.add_argument('--motion-seed-base',type=int,default=80000);p.add_argument('--action-seed-base',type=int,default=90000);p.add_argument('--out-dir',type=Path,default=Path('results/joint32_500m_1000ep'));a=p.parse_args()
    if a.episodes<1 or not 0<=a.vision_rate<=1: p.error('invalid episodes or vision rate')
    if a.checkpoint.name=='latest.pt' or a.checkpoint.resolve().name=='latest.pt':p.error('Use frozen copy, never live latest.pt')
    ck=base.read_ckpt(a.checkpoint); ref=base.read_ckpt(a.reference_checkpoint)
    frames=int(ck['frames']); seed=int(ck['args']['seed'])
    if frames!=a.expected_frames or frames<=int(ref['frames']):raise ValueError(f'Unexpected frame count: {frames}')
    if ck['algorithm']!=ALGORITHM or ref['algorithm']!=ALGORITHM or int(ck['num_envs'])!=32 or int(ref['num_envs'])!=32:raise ValueError('Not Joint-32')
    if ck['initial_sha256']!=ref['initial_sha256'] or ck['initial_sha256']!=digest(a.initial_checkpoint) or seed!=int(ref['args']['seed']):raise ValueError('Model provenance mismatch')
    for k in ['n_step','warmup_per_actor','vision_rate','actor_lr','grid_lr','vision_lr','gamma','value_cost','entropy_cost']:
        if ck['args'][k]!=ref['args'][k]:raise ValueError('Training config mismatch: '+k)
    if a.vision_rate!=float(ck['args']['vision_rate']):raise ValueError('Evaluation vision rate differs from recorded training rate')
    label=f'{frames:,}F';print('CHECKPOINT',label,a.checkpoint,flush=True);del ref
    device=choose_device(a.device);seed_all(seed)
    cfg,_,_,grid,vision=make_models(device,a.initial_checkpoint);actor=GridCodeActorCritic().to(device)
    for model,key in [(grid,'grid'),(vision,'vision'),(actor,'actor')]:model.load_state_dict(ck[key],strict=True);model.eval()
    del ck
    print('CHECK PASS | strict weights and checkpoint provenance; read-only',flush=True)
    if a.mode=='check':return
    if a.out_dir.exists():raise FileExistsError('Choose new output dir: '+str(a.out_dir))
    a.out_dir.mkdir(parents=True)
    with (a.out_dir/'step_samples.csv').open('x',newline='') as sf,(a.out_dir/'episode_metrics.csv').open('x',newline='') as ef:
        sw=csv.DictWriter(sf,fieldnames=base.RAW_FIELDS);sw.writeheader();ew=csv.DictWriter(ef,fieldnames=base.EP_FIELDS);ew.writeheader()
        ep=base.evaluate_one(label,(grid,vision,actor),cfg,a,device,sw,ew)
    # Stream the potentially large step CSV, keeping at most one episode in memory
    # (except sparse reward records for the goal-axis audit).
    rawpath=a.out_dir/'step_samples.csv'
    with rawpath.open(newline='') as f:
        hitrows=[r for r in csv.DictReader(f) if float(r['reward'])>0]
    sign,axis=base.goal_y_sign(hitrows) if hitrows else (None,None)
    del hitrows
    s=base.episode_summary(ep)
    first=[int(r['first_hit_action']) for r in ep if r['first_hit_action']!='']
    first_horizons={str(n):{'successes':sum(t<=n for t in first),'episodes':len(ep),'rate':sum(t<=n for t in first)/len(ep)} for n in (75,150,300,600,1350)}
    attempts=[]
    with rawpath.open(newline='') as f, (a.out_dir/'return_attempts.csv').open('x',newline='') as af:
        w=csv.DictWriter(af,fieldnames=base.ATTEMPT_FIELDS);w.writeheader()
        for _,group in groupby(csv.DictReader(f),key=lambda r:(r['model'],r['episode'])):
            rows=list(group)
            if sign is not None:
                batch=base.extract_returns(rows,sign)
                w.writerows(batch);attempts.extend(batch)
    def horizons(rows):
        h={}
        for n in (75,150,300,600):
            eligible=[r for r in rows if r['start_step']<=1350-n]
            successes=sum(r['success'] and r['elapsed_actions']<=n for r in eligible)
            h[str(n)]={'legacy':base.horizons(rows,n),'full_horizon_at_start':{'eligible':len(eligible),'successes':successes,'rate':successes/len(eligible) if eligible else None}}
        return h
    first_returns=[r for r in attempts if r['attempt']==1]
    result={'checkpoint_frames':frames,'checkpoint':str(a.checkpoint),'episodes':len(ep),'goal_memory':a.goal_memory,'vision_rate':a.vision_rate,'renderer':a.renderer,'seeds':[a.env_seed_base,a.motion_seed_base,a.action_seed_base],'behavior':s,'first_hit_horizons':first_horizons,'first_revisit_horizons':horizons(first_returns),'all_revisit_horizons':horizons(attempts),'goal_axis_median_hit_distance_m':axis,'goal_y_sign':sign,'note':'Step CSV contains true yaw, pre-action position, post-action position, goal, action and reward for later heading/trajectory analysis. Episode-clustered uncertainty and heading analysis not performed by this script.'}
    (a.out_dir/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('FINISHED',a.out_dir)
if __name__=='__main__':main()
