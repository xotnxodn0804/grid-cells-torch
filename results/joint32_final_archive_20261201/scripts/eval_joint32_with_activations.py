#!/usr/bin/env python3
"""Evaluate any frozen Joint-32 checkpoint or reconstructed 0M baseline, read-only."""
import argparse, csv, json, sys, shutil, os
from itertools import groupby
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
import eval_joint32_80m_vs_169m as base
from train_joint_nav_online import make_models, GridCodeActorCritic
from train_joint_nav_32actors import seed_all, choose_device, digest, ALGORITHM

class ActivationRecorder:
    """Keep the original evaluator's policy and RNG intact; record pre-action code
    and the post-LSTM hidden state used to compute this action's logits.
    One atomic NPY per completed episode, columns [grid512, actor256]."""
    def __init__(self, actor, device, out):
        self.actor=actor
        self.buf=torch.empty((1350,768),dtype=torch.float32,device=device)
        self.n=0; self.ep=0; self.out=out
        out.mkdir()
    def step(self, code, memory, pa, pr, hidden):
        logits,value,new_hidden=self.actor.step(code,memory,pa,pr,hidden)
        if self.n>=1350 or tuple(code.shape)!=(1,512) or tuple(new_hidden[0].shape)!=(1,1,256):
            raise RuntimeError('Unexpected activation shape or episode length')
        self.buf[self.n,:512].copy_(code[0].detach())
        self.buf[self.n,512:].copy_(new_hidden[0][0,0].detach())
        self.n+=1
        return logits,value,new_hidden
    def finish(self, row):
        if int(row['episode'])!=self.ep or self.n!=1350:
            raise RuntimeError(f'Activation/episode alignment failure: {self.ep}, {self.n}')
        arr=self.buf.cpu().numpy()
        if not np.isfinite(arr).all(): raise RuntimeError('Non-finite activation')
        dest=self.out/f'episode_{self.ep:04d}.npy'
        tmp=dest.with_suffix('.tmp')
        with tmp.open('xb') as f: np.save(f,arr,allow_pickle=False)
        os.replace(tmp,dest)
        self.ep+=1; self.n=0

class EpisodeWriter:
    def __init__(self, writer, recorder, sf, ef):
        self.writer=writer; self.recorder=recorder; self.sf=sf; self.ef=ef
    def writerow(self,row):
        self.recorder.finish(row)
        self.writer.writerow(row)
        self.sf.flush(); self.ef.flush()

ROOT=Path('data/checkpoints/joint_nav_32actors_200m')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['check','eval'],default='check');p.add_argument('--checkpoint',type=Path);p.add_argument('--reconstruct-zero',action='store_true');p.add_argument('--threads',type=int,default=2);p.add_argument('--expected-frames',type=int,required=True)
    p.add_argument('--initial-checkpoint',type=Path,default=Path('data/checkpoints/grid1350_online_B_seq_run1/grid_78k_analysis.pt'))
    p.add_argument('--reference-checkpoint',type=Path,default=ROOT/'latest_backup_169m.pt')
    p.add_argument('--episodes',type=int,default=1000);p.add_argument('--device',default='cuda',choices=['cuda','cpu','auto']);p.add_argument('--renderer',default='software',choices=['software','hardware']);p.add_argument('--vision-rate',type=float,default=.05);p.add_argument('--goal-memory',choices=['on','off'],default='on');p.add_argument('--env-seed-base',type=int,default=70000);p.add_argument('--motion-seed-base',type=int,default=80000);p.add_argument('--action-seed-base',type=int,default=90000);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    if a.episodes<1 or a.threads<1 or not 0<=a.vision_rate<=1: p.error('invalid episodes, threads or vision rate')
    if a.reconstruct_zero == (a.checkpoint is not None): p.error('Specify exactly one of --checkpoint or --reconstruct-zero')
    if a.reconstruct_zero and a.expected_frames!=0: p.error('Reconstructed baseline must be 0 frames')
    if a.checkpoint and (a.checkpoint.name=='latest.pt' or a.checkpoint.resolve().name=='latest.pt'):p.error('Use frozen copy, never live latest.pt')
    if a.mode=='eval' and a.out_dir.exists():raise FileExistsError('Choose new output dir: '+str(a.out_dir))
    torch.set_num_threads(a.threads)
    ref=base.read_ckpt(a.reference_checkpoint)
    if ref['algorithm']!=ALGORITHM or int(ref['num_envs'])!=32:raise ValueError('Reference is not Joint-32')
    initial_hash=digest(a.initial_checkpoint)
    if ref['initial_sha256']!=initial_hash:raise ValueError('Initial supervised checkpoint SHA256 mismatch')
    seed=int(ref['args']['seed']); frames=a.expected_frames
    ck=None if a.reconstruct_zero else base.read_ckpt(a.checkpoint)
    if ck is not None:
        if int(ck['frames'])!=frames:raise ValueError(f'Unexpected frame count: {ck["frames"]}')
        if ck['algorithm']!=ALGORITHM or int(ck['num_envs'])!=32:raise ValueError('Not Joint-32')
        if ck['initial_sha256']!=initial_hash or int(ck['args']['seed'])!=seed:raise ValueError('Model provenance mismatch')
        for k in ['n_step','warmup_per_actor','vision_rate','actor_lr','grid_lr','vision_lr','gamma','value_cost','entropy_cost']:
            if ck['args'][k]!=ref['args'][k]:raise ValueError('Training config mismatch: '+k)
    if a.vision_rate!=float(ref['args']['vision_rate']):raise ValueError('Evaluation vision rate differs from recorded training rate')
    label=f'{frames:,}F'; print('CHECKPOINT',label,'RECONSTRUCTED 0M' if ck is None else a.checkpoint,flush=True)
    device=choose_device(a.device); seed_all(seed)
    cfg,_,_,grid,vision=make_models(device,a.initial_checkpoint)
    grid.eval(); vision.eval()
    actor=GridCodeActorCritic().to(device)
    if ck is not None:
        for model,key in [(grid,'grid'),(vision,'vision'),(actor,'actor')]:model.load_state_dict(ck[key],strict=True)
    for model in (grid,vision,actor):model.eval()
    training_args=dict(ref['args']); del ck,ref
    provenance={'baseline':'reconstructed' if a.reconstruct_zero else 'saved_checkpoint','seed':seed,'initial_checkpoint':str(a.initial_checkpoint),'initial_sha256':initial_hash,'reference_checkpoint':str(a.reference_checkpoint),'torch_version':str(torch.__version__),'device':str(device),'torch_threads':a.threads}
    print('CHECK PASS | reconstructed initialization' if a.reconstruct_zero else 'CHECK PASS | strict weights and checkpoint provenance; read-only',flush=True)
    if a.mode=='check':return
    if a.out_dir.resolve().is_relative_to(ROOT.resolve()): raise ValueError('Output cannot be inside checkpoint tree')
    if a.out_dir.exists():raise FileExistsError('Choose new output dir: '+str(a.out_dir))
    a.out_dir.parent.mkdir(parents=True,exist_ok=True)
    needed=a.episodes*(1350*768*4+350000)+100_000_000
    if shutil.disk_usage(a.out_dir.parent).free<needed:
        raise OSError(f'Insufficient disk space: need at least {needed/1e9:.2f} GB')
    a.out_dir.mkdir(parents=True)
    if a.reconstruct_zero:
        with (a.out_dir/'reconstructed_0m.pt').open('xb') as f:
            torch.save({'algorithm':ALGORITHM,'frames':0,'num_envs':32,'initial_sha256':initial_hash,'args':training_args,'grid':grid.state_dict(),'vision':vision.state_dict(),'actor':actor.state_dict(),'provenance':provenance},f)
    (a.out_dir/'provenance.json').write_text(json.dumps(provenance,indent=2))
    with (a.out_dir/'step_samples.csv').open('x',newline='') as sf,(a.out_dir/'episode_metrics.csv').open('x',newline='') as ef:
        sw=csv.DictWriter(sf,fieldnames=base.RAW_FIELDS);sw.writeheader();ew=csv.DictWriter(ef,fieldnames=base.EP_FIELDS);ew.writeheader()
        rec=ActivationRecorder(actor,device,a.out_dir/'activations')
        meta={'dtype':'float32','shape_per_episode':[1350,768],'grid_columns':[0,512],
              'actor_hidden_columns':[512,768],'row_index':'action_step - 1; episode filename matches CSV episode',
              'grid_timing':'pre-action bottleneck, same code passed to actor',
              'actor_timing':'post-LSTM hidden h, used for current action logits',
              'expected_episodes':a.episodes,'complete':False}
        (a.out_dir/'activation_manifest.json').write_text(json.dumps(meta,indent=2))
        ep=base.evaluate_one(label,(grid,vision,rec),cfg,a,device,sw,EpisodeWriter(ew,rec,sf,ef))
        if rec.ep!=a.episodes or rec.n!=0 or len(ep)!=a.episodes:
            raise RuntimeError('Incomplete activation collection')
        meta['complete']=True; meta['completed_episodes']=rec.ep
        (a.out_dir/'activation_manifest.json').write_text(json.dumps(meta,indent=2))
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
    result={'checkpoint_frames':frames,'checkpoint':str(a.out_dir/'reconstructed_0m.pt') if a.reconstruct_zero else str(a.checkpoint),'provenance':provenance,'episodes':len(ep),'goal_memory':a.goal_memory,'vision_rate':a.vision_rate,'renderer':a.renderer,'seeds':[a.env_seed_base,a.motion_seed_base,a.action_seed_base],'behavior':s,'first_hit_horizons':first_horizons,'first_revisit_horizons':horizons(first_returns),'all_revisit_horizons':horizons(attempts),'goal_axis_median_hit_distance_m':axis,'goal_y_sign':sign,'activations':'activations/episode_XXXX.npy; see activation_manifest.json','note':'Step CSV contains true yaw, pre-action position, post-action position, goal, action and reward for later heading/trajectory analysis. Episode-clustered uncertainty and heading analysis not performed by this script.'}
    (a.out_dir/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('FINISHED',a.out_dir)
if __name__=='__main__':main()
