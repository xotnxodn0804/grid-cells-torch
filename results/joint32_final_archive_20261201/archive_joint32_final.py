#!/usr/bin/env python3
"""Plan or create a read-only archive of local Joint-32 results. No Git writes."""
import argparse, csv, hashlib, json, shutil, subprocess, tempfile
from pathlib import Path

DEST = Path('results/joint32_final_archive_20261201')
MODELS = [('0M',0,'joint32_0m_1000ep_full'),('~100M',80000000,'joint32_80m_1000ep_v2'),('~200M',226572800,'joint32_226m_1000ep_v2'),('500M',500006400,'joint32_500m_1000ep')]
FIXED='joint32_revisit_fixed_denominator_1000ep'
FINAL='joint32_final_comparison_1000ep'
COST='joint32_distance_normalized_efficiency_1000ep'
REQUIRED=[FIXED,FINAL,COST]
OPTIONAL=['joint32_training_curve_500006400','joint32_500m_hd_figures','joint32_500m_paths_triplets_1000ep','joint32_500m_paths_triplets_extra10','joint32_0m_80m_226m_triplets_5each','joint32_500m_paths_1000ep_v2','joint32_overall_revisit_success_1000ep','joint32_revisit_figures_1000ep_v2','joint32_226m_100ep','joint32_gridness_226m_100ep']
SCRIPTS=['eval_joint32_any_1000ep.py','eval_joint32_with_activations.py','eval_joint32_500m.py','eval_joint32_226m.py','analyze_joint32_final_1000ep.py','make_joint32_fixed_denominator_revisit.py','make_joint32_distance_normalized_efficiency_figures.py','make_joint32_overall_revisit_success.py','make_revisit_success_and_efficiency_figures_v2.py','make_joint32_0m_80m_226m_triplets.py','analyze_joint32_500m_episode_triplets.py','analyze_joint32_500m_triplets_extra10.py','analyze_joint32_500m_paths.py','analyze_joint32_500m_heading.py','make_joint32_500m_hd_figures_standalone.py','eval_joint32_gridness_500m.py','eval_joint32_gridness_226m.py','plot_joint32_learning_curve_500m.py']
# Explicitly preserve only useful small CSVs; never copy step_samples or activation arrays.
CSV_NAMES={'episode_metrics.csv','return_attempts.csv','success_counts.csv','training_curve.csv','gridness_sorted.csv','episode_hits.csv','selected_triplets.csv','eligible_episodes_ranked.csv','path_efficiency_summary.csv','distance_binned_metrics.csv','attempt_paths.csv'}
LIMIT=25*1024*1024

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true',help='Copy archive; default is plan only')
    p.add_argument('--code-dir',type=Path,default=Path('/mnt/c/Users/xotnd/GitHubProjects/grid-cells-torch'))
    p.add_argument('--extra-dir',action='append',default=[],help='Additional existing result folder name (not a path)')
    a=p.parse_args()
    root=Path(git('rev-parse','--show-toplevel')).resolve()
    if root!=Path.cwd().resolve():raise SystemExit('Run from repository root: cd ~/grid-cells-torch')
    if 'grid-cells-torch' not in git('remote','get-url','origin'):raise SystemExit('Unexpected origin repository')
    if DEST.exists():raise SystemExit(f'Archive already exists: {DEST}. No overwrite.')
    source=Path('results'); copies={}; warnings=[]; errors=[]
    def add(src,dst):
        if not src.is_file() or src.is_symlink():return False
        if src.stat().st_size>LIMIT:
            warnings.append(f'SKIP >25 MiB: {src}');return False
        if dst in copies:raise ValueError(f'Duplicate destination: {dst}')
        copies[dst]=src;return True
    for name,frames,folder in MODELS:
        d=source/folder
        try:
            m=read_json(d/'summary.json')
            if m['checkpoint_frames']!=frames or m['episodes']!=1000:raise ValueError('wrong checkpoint/episode count')
            for f in ('summary.json','episode_metrics.csv','return_attempts.csv'):
                if not add(d/f,Path('evaluation')/folder/f):raise ValueError(f'missing/oversize {f}')
        except (OSError,ValueError,KeyError) as e:errors.append(f'{folder}: {e}')
    # Verify the corrected fixed-denominator output matches episode counts and is monotone.
    try:
        rows=read_json(source/FIXED/'summary.json')
        if len(rows)!=4:raise ValueError('expected four models')
        for row,(_,frames,folder) in zip(rows,MODELS):
            if row['checkpoint_frames']!=frames or row['episodes']!=1000:raise ValueError('wrong model or episode count')
            for phase in ('First Revisit','All Revisits'):
                m=row['metrics'][phase]; c=[m['counts'][k] for k in ('5','10','20','40','overall')]
                d=m['denominator'];expected=1000 if phase=='First Revisit' else row['all_revisit_attempts']
                overall=row['first_revisit_episodes'] if phase=='First Revisit' else row['all_revisit_successes']
                if d!=expected or c!=sorted(c) or not 0<=c[0]<=c[-1]<=d or c[-1]!=overall:raise ValueError(f'bad counts: {frames} {phase}')
        for f in ('comparison_tables.md','success_counts.csv','01_first_revisit_fixed.png','02_all_revisits_fixed.png'):
            if not (source/FIXED/f).is_file():raise ValueError(f'missing {f}')
    except (OSError,ValueError,KeyError,TypeError) as e:errors.append(f'{FIXED}: {e}')
    for folder in (FINAL,COST):
        if not (source/folder/'summary.json').is_file():errors.append(f'{folder}: missing summary.json')
    discovered=[x.name for x in source.glob('joint32_gridness_500m_*ep') if x.is_dir()]
    folders=list(dict.fromkeys(REQUIRED+OPTIONAL+discovered+a.extra_dir))
    for folder in folders:
        if Path(folder).name!=folder or folder in ('.','..'):raise SystemExit('extra-dir must be one folder name')
        d=source/folder
        if not d.is_dir() or d.is_symlink():
            if folder not in REQUIRED:warnings.append(f'Optional result not found: {folder}')
            continue
        if not (d/'summary.json').is_file():
            warnings.append(f'No completion summary; skipped: {folder}');continue
        for f in sorted(d.rglob('*')):
            if not f.is_file() or f.is_symlink() or any(q.is_symlink() for q in f.parents if q!=source.parent):continue
            if f.suffix.lower() in ('.png','.svg','.pdf','.md','.json') or f.name in CSV_NAMES:
                add(f,Path('artifacts')/folder/f.relative_to(d))
    for name in SCRIPTS:
        # Prefer exact file used in Windows command, then repo-local copy.
        candidates=[a.code_dir/name,root/name]
        src=next((q for q in candidates if q.is_file()),None)
        if src is None:warnings.append(f'Code not found: {name}')
        else:add(src,Path('scripts')/name)
    for name in ('make_joint32_fixed_denominator_revisit.py','make_joint32_distance_normalized_efficiency_figures.py','analyze_joint32_final_1000ep.py'):
        if Path('scripts')/name not in copies:errors.append(f'Missing core analysis code: {name}')
    for name in ('train_joint_nav_32actors.py','train_joint_nav_32actors_recover.py','train_joint_nav_online.py','joint_nav_replay.py','eval_joint32_80m_vs_169m.py','eval_joint32_gridness_80m_vs_169m.py','levels/square_arena_oracle.lua','grid_cells/rl_common.py'):
        if not add(root/name,Path('source_snapshot')/name):warnings.append(f'Source snapshot missing: {name}')
    for f in sorted((Path(__file__).resolve().parent/'concepts').glob('*.png')):add(f,Path('concepts')/f.name)
    add(Path(__file__).resolve(),Path('archive_joint32_final.py'))
    for x in warnings:print('NOTE |',x)
    for x in errors:print('ERROR |',x)
    size=sum(q.stat().st_size for q in copies.values())
    print(f'PLAN | {len(copies)} files | {size/1024**2:.1f} MiB | {DEST}')
    for folder in sorted({str(q.parent) for q in copies}):print('  ',folder)
    if errors:raise SystemExit('Required results missing or inconsistent. Nothing copied.')
    if not a.apply:print('PLAN PASS | no files changed. Run with --apply to copy.');return
    # Stage in a temporary folder, then rename only after successful verification.
    with tempfile.TemporaryDirectory(prefix='.joint32_archive_',dir=source) as tmp:
        stage=Path(tmp)/'archive';stage.mkdir()
        manifest=[]
        for dst,src in sorted(copies.items()):
            target=stage/dst;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
            sha=digest(target)
            if sha!=digest(src):raise ValueError(f'Copy verification failed: {src}')
            manifest.append({'path':str(dst),'source':str(src.resolve().relative_to(root)) if src.resolve().is_relative_to(root) else 'external_code_or_bundle/'+src.name,'bytes':target.stat().st_size,'sha256':sha})
        # Save a compact index from actual fixed-denominator results, not rounded screenshot values.
        lines=['# Joint-32: final 500M training and 4,000-episode evaluation','',f'Repository HEAD at archival: `{git("rev-parse","HEAD")}`. This is archival HEAD, not necessarily the training commit.','', '## Main results','', '| Model | Actual training frames | First Hit EP | First Revisit EP | First Revisit / all EP | First Revisit / First Hit EP | Revisits / EP |','|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            h=r['first_hit_episodes']; s=r['first_revisit_episodes']; n=r['episodes']; cond=f'{100*s/h:.1f}%' if h else 'N/A'
            lines.append(f"| {r['model']} | {r['checkpoint_frames']:,} | {h}/{n} | {s}/{n} | {100*s/n:.1f}% | {cond} | {r['revisits_per_episode']:.3f} |")
        lines += ['',f'- [Corrected revisit tables](artifacts/{FIXED}/comparison_tables.md): fixed denominators. Use these for presentation.','- [Overall navigation and path metrics](artifacts/'+FINAL+'/README.md): original comparison; its time-specific revisit rates use varying eligibility denominators and are retained for provenance, NOT interchangeable with corrected rates.','- [Distance-normalized costs](artifacts/'+COST+'/README.md): successful usable returns only; mean of per-attempt actions/distance and seconds/distance. Since 15 actions/s, these are equivalent up to a factor of 15.','', '## Methods and limits','', '2.5 m square arena; hidden goal fixed within episode; reward-triggered teleport and goal memory. 1,350 actions (90 s), 4 frames/action. 0M is a reconstructed actor initialization with pretrained Grid/Vision, not fully untrained. Each checkpoint evaluated on 1,000 episodes. Single training run; descriptive comparisons, not independent training replicates.', '', 'First Revisit: all 1,000 episodes are the fixed denominator for every time horizon. All Revisits: all started return attempts; final incomplete attempts are included, except no attempt starts after a terminal reward. Overall All Revisits completion fraction is structurally coupled to number of returns; prefer fixed-time completion and returns per episode for interpretation. The historical full-horizon method answers a different question.','', 'Path length, heading and distance-normalized costs use position records and heuristic teleport correction; excluded/ambiguous attempts and sample counts are in corresponding summaries. Head direction is physical orientation, not evidence of HD-like neural firing. Visual cue use and causal role of grid code require ablations; do not claim demonstrated mechanisms. Gridness is separate from behavior; consult archived scores and methods.','', '## ROS follow-up (proposed, not implemented)', '', 'Integrate ROS-based sensor input, mapping and pose estimation (SLAM); separately test exploration and remembered-goal navigation. The concept images are illustrative, not simulation screenshots or measured trajectories. Distal cues are distant skybox landmarks in the current simulator; drawn cue icons are schematic, and goal markers are researcher-only even after discovery. ROS map/obstacles depict a future task, not the current empty arena.', '', '## Archive scope', '', 'Contains small tables, figures, summary/episode/return data, analysis scripts and selected local source snapshots. Raw step_samples.csv, activation arrays, checkpoints, replay buffers and datasets are deliberately excluded and remain local. Some analyses require those raw files to rerun; preserve them until verification and retention decisions. No source file was removed. Scripts are copies of local versions and may require repository imports (run from repo root with PYTHONPATH=$PWD).', '', 'See `manifest.json` for file hashes, source locations and omitted optional artifacts.']
        (stage/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        (stage/'manifest.json').write_text(json.dumps({'archive_head':git('rev-parse','HEAD'),'files':manifest,'warnings':warnings},indent=2,ensure_ascii=False),encoding='utf-8')
        if DEST.exists():raise FileExistsError(DEST)
        stage.rename(DEST)
    print(f'ARCHIVE PASS | {DEST} | verified {len(manifest)} copies. No git add/commit/push performed.')

if __name__=='__main__':main()
