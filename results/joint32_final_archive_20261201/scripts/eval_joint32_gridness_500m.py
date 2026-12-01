#!/usr/bin/env python3
"""Read-only 500M Grid bottleneck screening. Run from WSL repository root."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
from eval_joint32_80m_vs_169m import make_runner, model_observation, read_ckpt
from eval_joint32_gridness_80m_vs_169m import (
    BINS, UNITS, CUTOFF, allocate, spatial_bin, rate_maps, split_corr, grid_scores)
from train_joint_nav_online import make_models, GridCodeActorCritic
from train_joint_nav_32actors import (ALGORITHM, digest, seed_all, choose_device,
    batched_motions, batched_grid_step, actor_hidden, grid_hidden_init)

ROOT = Path('data/checkpoints/joint_nav_32actors_200m')

def plot(out, maps, sac, mean, minmax, stability, occ, order):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(occ.reshape(BINS, BINS).T, origin='lower', cmap='viridis')
    fig.colorbar(im, ax=ax, label='Samples per bin')
    ax.set(title='500M policy occupancy', xlabel='X bin', ylabel='Y bin')
    fig.tight_layout(); fig.savefig(out/'occupancy.png', dpi=180); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, scores, label in zip(axs, (mean, minmax), ('Mean', 'Min-max')):
        ax.hist(scores[np.isfinite(scores)], bins=35)
        ax.axvline(CUTOFF, color='black', ls='--', label='0.37 descriptive')
        ax.set(title=f'{label} gridness', xlabel='Score', ylabel='Units'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'gridness_distribution.png', dpi=180); plt.close(fig)
    for data, name, cmap in [(maps,'ratemaps','viridis'), (sac,'autocorrelograms','RdBu_r')]:
        fig, axs = plt.subplots(4, 8, figsize=(18, 9.6))
        for ax, u in zip(axs.flat, order[:32]):
            kw = {'vmin':-1, 'vmax':1} if name=='autocorrelograms' else {}
            ax.imshow(data[u].T, origin='lower', interpolation='nearest', cmap=cmap, **kw)
            ax.set_title(f'Unit {u} | G={mean[u]:.2f} | r={stability[u]:.2f}', fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f'500M: top 32 by mean gridness ({name})')
        fig.tight_layout(); fig.savefig(out/f'top32_{name}.png', dpi=170); plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('check','eval'), default='check')
    p.add_argument('--checkpoint', type=Path, default=ROOT/'latest_backup_500m.pt')
    p.add_argument('--reference-checkpoint', type=Path, default=ROOT/'latest_backup_226m.pt')
    p.add_argument('--expected-frames', type=int, default=500006400)
    p.add_argument('--initial-checkpoint', type=Path, default=Path('data/checkpoints/grid1350_online_B_seq_run1/grid_78k_analysis.pt'))
    p.add_argument('--device', choices=('auto','cuda','cpu'), default='cuda')
    p.add_argument('--renderer', choices=('software','hardware'), default='software')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--vision-rate', type=float, default=.05)
    p.add_argument('--env-seed-base', type=int, default=70000)
    p.add_argument('--motion-seed-base', type=int, default=80000)
    p.add_argument('--action-seed-base', type=int, default=90000)
    p.add_argument('--out-dir', type=Path, default=None)
    a = p.parse_args()
    if a.out_dir is None: a.out_dir = Path(f'results/joint32_gridness_500m_{a.episodes}ep')
    if a.out_dir.resolve().is_relative_to(ROOT.resolve()): p.error('Output directory must not be inside checkpoint directory')
    if a.episodes < 2 or not 0 <= a.vision_rate <= 1: p.error('Invalid episodes or vision rate')
    for path in (a.checkpoint,a.reference_checkpoint):
        if path.name=='latest.pt' or path.resolve().name=='latest.pt': p.error('Frozen checkpoints only')
    ck = read_ckpt(a.checkpoint); ref = read_ckpt(a.reference_checkpoint)
    frames = int(ck['frames']); seed = int(ck['args']['seed'])
    if frames != a.expected_frames or int(ref['frames']) != 226572800: raise ValueError('Checkpoint frame mismatch')
    for c in (ck,ref):
        if c['algorithm'] != ALGORITHM or int(c['num_envs']) != 32: raise ValueError('Not Joint-32')
    if ck['initial_sha256'] != ref['initial_sha256'] or ck['initial_sha256'] != digest(a.initial_checkpoint): raise ValueError('Pretrained B provenance mismatch')
    for k in ('seed','num_envs','n_step','warmup_per_actor','replay_per_actor','vision_updates_per_rollout','grid_updates_per_rollout','vision_rate','actor_lr','grid_lr','vision_lr','gamma','value_cost','entropy_cost'):
        if ck['args'][k] != ref['args'][k]: raise ValueError('Training setting differs: '+k)
    if a.vision_rate != float(ck['args']['vision_rate']): raise ValueError('Vision rate differs from training')
    print(f'CHECKPOINT | {frames:,} frames | {a.checkpoint}',flush=True)
    device = choose_device(a.device); seed_all(seed)
    cfg, _, _, grid, vision = make_models(device, a.initial_checkpoint)
    actor = GridCodeActorCritic().to(device)
    for m,k in ((grid,'grid'),(vision,'vision'),(actor,'actor')):
        m.load_state_dict(ck[k],strict=True); m.eval()
    del ck, ref
    print('CHECK PASS | strict checkpoint and provenance; read-only',flush=True)
    if a.mode=='check': return
    a.out_dir.mkdir(parents=True,exist_ok=False)
    occ = np.zeros(BINS*BINS,np.int64); half_occ = np.zeros((2,BINS*BINS),np.int64)
    acc = allocate(); visits=[]; episode_hits=[]; hits_all=seen_all=steps_all=0
    runner = make_runner(cfg,a.renderer,a.env_seed_base)
    try:
        obs=runner.reset()
        with torch.inference_mode():
            for ep in range(a.episodes):
                gh=grid_hidden_init(1,device); ah=actor_hidden(1,device)
                pa=torch.zeros(1,dtype=torch.long,device=device); pr=torch.zeros(1,1,device=device)
                memory=torch.zeros(1,UNITS,device=device); known=False
                last=None; force=True; done=False; bins=set(); hits=0
                rng=np.random.default_rng(a.motion_seed_base+ep)
                action_rng=torch.Generator(device=device); action_rng.manual_seed(a.action_seed_base+ep)
                for t in range(1,1351):
                    ob=model_observation(obs); prev=None if last is None else model_observation(last)
                    reset=np.array([force],dtype=np.bool_)
                    if last is not None and np.linalg.norm(obs['pos']-last['pos'])>.35: reset[0]=True
                    motion=batched_motions(ob,prev,reset,rng)
                    # Match training/behavior evaluator: consume RNG even when reset is true.
                    mask=reset | (rng.random(1)<a.vision_rate)
                    seen_all+=int(mask[0]); steps_all+=1
                    code,gh=batched_grid_step(grid,vision,ob,motion,mask,gh,reset,device)
                    loc=spatial_bin(obs['pos'])
                    if loc is not None:
                        v=code[0].detach().cpu().numpy(); occ[loc]+=1; half_occ[ep%2,loc]+=1
                        acc['sums'][loc]+=v; acc['halves'][ep%2,loc]+=v; bins.add(loc)
                    logits,_,ah=actor.step(code,memory,pa,pr,ah)
                    prob=torch.softmax(logits,dim=-1)
                    if not bool(torch.isfinite(prob).all()): raise RuntimeError('Non-finite policy')
                    action=int(torch.multinomial(prob[0],1,generator=action_rng).item())
                    nxt,reward,done=runner.step(action)
                    if reward>0:
                        hits+=1; hits_all+=1
                        if not known: memory=code.detach().clone(); known=True
                    pa=torch.tensor([action],dtype=torch.long,device=device)
                    pr=torch.tensor([[reward]],dtype=torch.float32,device=device)
                    force=bool(reward>0 or done); last,obs=obs,nxt
                    if done: break
                if not done or t!=1350: raise RuntimeError(f'Episode {ep}: unexpected length {t}')
                visits.append(len(bins)); episode_hits.append(hits)
                if ep==0 or (ep+1)%5==0: print(f'COLLECT | {ep+1}/{a.episodes} | hits={hits} bins={len(bins)}/400',flush=True)
    finally: runner.close()
    occupied=int((occ>0).sum()); print(f'OCCUPANCY | {occupied}/400 | samples={occ.sum():,}',flush=True)
    if occupied<360: print('WARNING | <90% occupancy: interpret gridness cautiously',flush=True)
    maps=rate_maps(acc['sums'],occ)
    halves=[rate_maps(acc['halves'][i],half_occ[i]) for i in range(2)]
    stability=np.array([split_corr(halves[0][u],halves[1][u]) for u in range(UNITS)])
    mean,minmax,sac=grid_scores(maps)
    order=np.argsort(np.nan_to_num(mean,nan=-np.inf))[::-1]
    np.savez_compressed(a.out_dir/'gridness_data.npz',maps=maps,autocorrelograms=sac,scores_mean=mean,scores_minmax=minmax,split_half_r=stability,occupancy=occ.reshape(BINS,BINS),half_occupancy=half_occ.reshape(2,BINS,BINS),half_maps=np.stack(halves))
    with (a.out_dir/'gridness_sorted.csv').open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['unit','gridness_mean','gridness_minmax','split_half_r','mean_gt_037','minmax_gt_037'])
        for u in order: w.writerow([int(u),float(mean[u]),float(minmax[u]),float(stability[u]),int(mean[u]>CUTOFF),int(minmax[u]>CUTOFF)])
    def val(x): return float(x) if np.isfinite(x) else None
    summary={'checkpoint_frames':frames,'checkpoint':str(a.checkpoint),'reference_checkpoint':str(a.reference_checkpoint),'renderer':a.renderer,'episodes':a.episodes,'samples':int(occ.sum()),'occupied_bins':occupied,'bins_with_at_least_20_samples':int((occ>=20).sum()),'mean_bins_per_episode':float(np.mean(visits)),'goal_hits':hits_all,'vision_rate':a.vision_rate,'actual_vision_fraction':seen_all/steps_all,'seeds':[a.env_seed_base,a.motion_seed_base,a.action_seed_base], 'valid_mean':int(np.isfinite(mean).sum()),'mean_gt_037':int((mean>CUTOFF).sum()),'mean_gt_037_and_split_half_ge_05':int(((mean>CUTOFF)&(stability>=.5)).sum()),'minmax_gt_037_and_split_half_ge_05':int(((minmax>CUTOFF)&(stability>=.5)).sum()),'stability_cutoff_caution':'0.5 is an exploratory descriptive stability cutoff, not significance.','minmax_gt_037':int((minmax>CUTOFF).sum()),'top10':[{'unit':int(u),'mean':val(mean[u]),'minmax':val(minmax[u]),'split_half_r':val(stability[u])} for u in order[:10]],'caution':'Descriptive screening only, no shuffle significance. 500M policy trajectories; not a matched-path cross-checkpoint comparison. Signed linear bottleneck, raw occupancy-normalized maps, original scorer. Vision mask RNG follows behavior evaluator.'}
    with (a.out_dir/'episode_hits.csv').open('x', newline='') as f:
        w=csv.writer(f); w.writerow(['episode','goals']); w.writerows(enumerate(episode_hits))
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    plot(a.out_dir,maps,sac,mean,minmax,stability,occ,order)
    print(json.dumps(summary,indent=2),flush=True)
    print('FINISHED |',a.out_dir,'| checkpoint and replay untouched',flush=True)

if __name__=='__main__': main()
