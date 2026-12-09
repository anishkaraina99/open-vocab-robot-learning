"""Unvalidated legacy-DINO box ablation matched to the completed SAM test_1 run.

This is a negative/control experiment, NOT approval of the failed grounding repair.
The validated-perception pilot and all its gates remain separate and unchanged.
No SAM weights or simulator labels enter box cache generation or box-policy actions.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from scripts.libero.cache_batches import publish,restore
from scripts.libero.cache_grounding import cache_task
from scripts.libero.ood_rollout_protocol import write_json,load_records
from scripts.libero.train_sam_test1 import validate_split
from scripts.libero.evaluate_sam_test1 import diagnostic_cases
from scripts.libero.run_grounded import validate_perception_metadata
from src.perception.mask_cache import sha256
from src.perception.candidate_selection import detector_from_metadata
from src.policies.libero_images import IMAGE_TRANSFORM

ROOT=Path(__file__).resolve().parents[2]
SCOPE='Unvalidated historical DINO ablation; failed repair remains blocked; seen-state single-trial diagnostics'


def implementation_hashes():
    files=['scripts/libero/dino_box_ablation.py','scripts/libero/train_sam_test1.py',
        'scripts/libero/run_grounded.py','scripts/libero/cache_grounding.py','scripts/libero/cache_batches.py',
        'scripts/libero/evaluate_sam_ood.py','scripts/libero/ood_rollout_protocol.py',
        'src/policies/grounded_lc_model.py','src/policies/lc_model.py','src/policies/grounded_inference.py',
        'src/policies/grounded_libero_dataset.py','src/policies/dataset_libero.py',
        'src/policies/libero_images.py','src/perception/grounding_dino.py','src/perception/candidate_selection.py']
    return {p:sha256(ROOT/p) for p in files}


def load_reference(path):
    cp=torch.load(path,map_location='cpu',weights_only=True)
    validate_split(cp['splits'])
    protocol=cp['training_protocol']
    if cp['config']['policy']!='masks' or cp['epoch']!=protocol['epochs'] or protocol['checkpoint_selection']!='fixed_final_epoch_no_validation':
        raise ValueError('Use the completed fixed-budget SAM test_1 final.pt for matching')
    if cp['selected_training_demos']!=cp['splits']['train'] or cp['config']['image_transform']!=IMAGE_TRANSFORM:
        raise ValueError('Reference training selection or image preprocessing differs')
    metadata=cp['perception_metadata'];first=next(iter(metadata.values()))['detector']
    if first.get('selection')!='highest_score_per_separate_query' or not first.get('revision') or 'selector' in first:
        raise ValueError('This ablation uses historical highest-confidence DINO only, never the failed repair selector')
    if any(m['detector']!=first for m in metadata.values()):raise ValueError('Reference uses inconsistent detectors')
    required={d.split('/')[0] for d in cp['splits']['train']}|{c['target_task'] for c in diagnostic_cases()}
    if not required<=metadata.keys() or not required<=cp['language_embeddings'].keys():raise ValueError('Reference lacks task prompts/embeddings')
    for task in required:
        if metadata[task]['image_transform']!=IMAGE_TRANSFORM or metadata[task]['image_shape']!=[128,128,3]:
            raise ValueError('Expected native 128 RGB reference metadata')
    return cp


def prepare(reference,splits,dataset_dir,output):
    cp=load_reference(reference);split=json.loads(Path(splits).read_text())
    if split!=cp['splits']:raise ValueError('Shared split differs from reference SAM run')
    tasks=sorted({d.split('/')[0] for d in split['train']})
    # Held-out instructions/prompts are permitted, but held-out trajectories are never loaded for training.
    metadata={task:{k:v for k,v in m.items() if k!='sam'} for task,m in cp['perception_metadata'].items()}
    plan=dict(protocol='legacy_dino_box_ablation_v1',scope=SCOPE,grounding_validated=False,
        reference_checkpoint_sha256=sha256(reference),splits_sha256=sha256(splits),
        training={k:cp['training_protocol'][k] for k in ('splits','epochs','batch_size','lr','seed')},
        perception_metadata=metadata,dimensions=cp['dimensions'],
        cases=diagnostic_cases(),render_size=128,horizon=400,evaluation_seed=0,
        dataset_sha256={t:sha256(Path(dataset_dir)/f'{t}_demo.hdf5') for t in tasks},
        source_sha256=implementation_hashes(),
        versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','numpy','transformers')},
        architecture='Shared ResNet18 + language + normalized robot state + 10 separate normalized XYXY/presence features; head 256/256/7',
        initial_state_seen_in_training=True,validation_used=False)
    output=Path(output);output.mkdir(parents=True,exist_ok=True);path=output/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Existing ablation plan differs; preserve results and use a separate output directory')
    write_json(path,plan);write_json(output/'splits.json',split)
    print('Plan:',path,'\n'+SCOPE,flush=True)
    return plan


def check_plan(path,reference,dataset_dir):
    plan=json.loads(Path(path).read_text())
    if plan['protocol']!='legacy_dino_box_ablation_v1' or plan['grounding_validated'] is not False or plan['scope']!=SCOPE:
        raise ValueError('Expected explicit unvalidated legacy-DINO ablation plan')
    if sha256(reference)!=plan['reference_checkpoint_sha256'] or implementation_hashes()!=plan['source_sha256']:
        raise ValueError('Ablation reference or source changed; do not mix runs')
    if any(importlib.metadata.version(n)!=v for n,v in plan['versions'].items()):
        raise ValueError('Training library versions changed; restore the recorded environment')
    for task,digest in plan['dataset_sha256'].items():
        if sha256(Path(dataset_dir)/f'{task}_demo.hdf5')!=digest:raise ValueError('Source dataset changed: '+task)
    return plan


def box_progress(source,cache,names):
    done=total=0
    with h5py.File(source,'r') as src:
        counts={name:len(src[f'data/{name}/actions']) for name in names}
    total=sum(counts.values())
    if Path(cache).exists():
        with h5py.File(cache,'r') as f:
            for name,n in counts.items():
                key=f'data/{name}/boxes_complete'
                if key in f:
                    if f[key].shape!=(n,):raise ValueError('Cache/source trajectory length mismatch')
                    done+=int(f[key][:].sum())
    return done,total


def check_cache(path,task,plan):
    with h5py.File(path,'r') as f:meta=json.loads(f.attrs['metadata'])
    validate_perception_metadata({task:meta},plan['perception_metadata'],'boxes')


def extract_boxes(source_cache,output,names):
    """Copy only measured DINO tensors. Never read masks or infer boxes from them."""
    temporary=Path(output).with_suffix('.partial');temporary.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(source_cache,'r') as src,h5py.File(temporary,'w') as dst:
        dst.attrs['metadata']=src.attrs['metadata']
        for name in names:
            key=f'data/{name}'
            if key not in src:continue
            group=dst.require_group(key)
            for field in ('boxes','dino_scores','boxes_complete'):
                if field not in src[key]:raise ValueError('Legacy cache lacks DINO fields')
                group.create_dataset(field,data=src[key][field][:])
    temporary.replace(output)


def cache_boxes(plan,dataset_dir,cache_dir,backup_dir,reuse_backup,max_hours,chunk_frames,device):
    deadline=time.monotonic()+max_hours*3600;detector=None;jobs=[]
    tasks={}
    for item in plan['training']['splits']['train']:
        task,name=item.split('/');tasks.setdefault(task,[]).append(name)
    for task,names in sorted(tasks.items()):
        source=Path(dataset_dir)/f'{task}_demo.hdf5';output=Path(cache_dir)/f'{task}.hdf5'
        backup=Path(backup_dir)/task;digest=plan['dataset_sha256'][task]
        restored=restore(backup,output,source,digest)
        if not restored:
            # Restore legacy snapshots into a temporary file; never mutate the original backup.
            imported=Path(cache_dir)/f'{task}.import.hdf5'
            if reuse_backup and restore(Path(reuse_backup)/task,imported,source,digest):
                check_cache(imported,task,plan);extract_boxes(imported,output,names)
                publish(output,backup,digest);imported.unlink()
                print('REUSED historical DINO boxes:',task,flush=True)
            elif output.exists():
                raise ValueError('Unverified local cache exists without backup; preserve it and choose a new cache directory')
        if output.exists():check_cache(output,task,plan)
        done,total=box_progress(source,output,names)
        jobs.append([task,names,source,output,backup,digest,done,total])
    for task,names,source,output,backup,digest,done,total in jobs:
        while done<total and time.monotonic()<deadline:
            if detector is None:
                detector=detector_from_metadata(plan['perception_metadata'][task]['detector'],device)
            cache_task(source,output,names,plan['perception_metadata'][task]['prompts'],detector,
                sam=None,max_new_frames=chunk_frames,inference_batch_size=2,deadline=deadline)
            publish(output,backup,digest)
            newer,_=box_progress(source,output,names)
            if newer==done and time.monotonic()<deadline:raise RuntimeError('DINO cache made no progress')
            done=newer;print(f'BACKUP VERIFIED: {task}: {done}/{total} boxes',flush=True)
    counts=[box_progress(j[2],j[3],j[1]) for j in jobs]
    report=dict(done=sum(x for x,_ in counts),total=sum(y for _,y in counts),representation='boxes',sam_used=False)
    report['complete']=report['done']==report['total'];write_json(Path(backup_dir)/'status.json',report)
    print(json.dumps(report),flush=True)
    return report


def matched_checkpoint(path,plan,plan_path,reference):
    cp=torch.load(path,map_location='cpu',weights_only=True)
    validate_split(cp['splits']);policy=cp['config']['policy']
    if policy=='masks':
        if sha256(path)!=plan['reference_checkpoint_sha256']:raise ValueError('Use the exact reference SAM checkpoint')
    elif policy in ('boxes','rgb'):
        if cp['training_protocol'].get('ablation_plan_sha256')!=sha256(plan_path):raise ValueError('Checkpoint belongs to another ablation plan')
    else:raise ValueError('Unsupported comparison policy')
    if cp['epoch']!=plan['training']['epochs'] or cp['dimensions']!=plan['dimensions']:
        raise ValueError('Training incomplete or architecture dimensions differ')
    for key,value in plan['training'].items():
        if cp['training_protocol'][key]!=value:raise ValueError('Training protocol differs: '+key)
    if cp['selected_training_demos']!=reference['selected_training_demos']:raise ValueError('Training demonstrations differ')
    for key in ('state_mean','state_std'):
        if not torch.equal(cp['model_state_dict'][key],reference['model_state_dict'][key]):raise ValueError('State statistics differ')
    for task in reference['language_embeddings']:
        if not torch.equal(cp['language_embeddings'][task],reference['language_embeddings'][task]):raise ValueError('Language embeddings differ')
    if policy!='rgb':validate_perception_metadata(cp['perception_metadata'],plan['perception_metadata'],'boxes')
    return cp


def evaluate(plan,plan_path,reference_path,checkpoint,dataset_dir,output,device,max_hours,max_episodes,sam_checkpoint=None):
    from scripts.libero.evaluate_sam_ood import rollout
    from src.policies.grounded_inference import GroundedPolicyRunner
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    reference=load_reference(reference_path);cp=matched_checkpoint(checkpoint,plan,plan_path,reference)
    policy=cp['config']['policy'];cases=plan['cases'];out=Path(output)
    if policy=='masks' and not sam_checkpoint:raise ValueError('SAM weights are needed only for explicitly requested SAM control evaluation')
    suite=benchmark.get_benchmark_dict()['libero_object']()
    task=next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name==cases[0]['task_name'])
    bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    manifest=dict(plan_sha256=sha256(plan_path),checkpoint_sha256=sha256(checkpoint),policy=policy,cases=cases,
        device=device,
        render_size=plan['render_size'],horizon=plan['horizon'],seed=plan['evaluation_seed'],
        bddl_sha256=sha256(bddl),dataset_sha256=plan['dataset_sha256'][task.name],
        libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'),
        versions={n:importlib.metadata.version(n) for n in ('robosuite','mujoco','opencv-python')},
        sam_sha256=sha256(sam_checkpoint) if policy=='masks' else None)
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=manifest:
        raise ValueError('Rollout protocol changed; choose separate output directory')
    write_json(out/'manifest.json',manifest);records=load_records(out/'episodes',cases)
    def summary():
        write_json(out/'summary.json',dict(scope=SCOPE,policy=policy,completed=len(records),expected=len(cases),
            complete=len(records)==len(cases),initial_state_seen_in_training=True,episodes=records))
    summary();pending=[c for c in cases if c['id'] not in {r['id'] for r in records}]
    if not pending:print('All three trials already saved.');return
    runner=GroundedPolicyRunner(checkpoint,device,sam_checkpoint if policy=='masks' else None)
    deadline=time.monotonic()+max_hours*3600
    for case in pending[:max_episodes]:
        if time.monotonic()>=deadline:break
        # Fresh environment and identical seed/state per case, regardless of resume/order/policy.
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=plan['render_size'],camera_widths=plan['render_size'])
        env.seed(plan['evaluation_seed'])
        try:result=rollout(env,runner,case,dataset_dir,plan['horizon'],deadline,out/'videos'/(case['id']+'.mp4'))
        finally:env.close()
        if result is None:break  # Interrupted trials are retried, never counted as failures.
        write_json(out/'episodes'/(case['id']+'.json'),result);records.append(result);summary()
        print(case['target_object'],'success:',result['success'],'steps:',result['steps'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['prepare','cache','evaluate'])
    p.add_argument('--reference-checkpoint',required=True)
    p.add_argument('--output-dir',required=True,help='Persistent experiment root; plan.json is stored here')
    p.add_argument('--splits',default='configs/ood_experiments/test_1.json')
    p.add_argument('--dataset-dir',default='data/libero/libero_object')
    p.add_argument('--cache-dir',default='data/libero/dino_box_ablation')
    p.add_argument('--reuse-backup',help='Read-only source of compatible historical perception snapshots')
    p.add_argument('--checkpoint');p.add_argument('--rollout-dir');p.add_argument('--sam-checkpoint')
    p.add_argument('--max-hours',type=float,default=3.)
    p.add_argument('--max-episodes',type=int,default=3);p.add_argument('--chunk-frames',type=int,default=200)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.max_hours<=0 or min(a.max_episodes,a.chunk_frames)<1:p.error('Positive work limits required')
    path=Path(a.output_dir)/'plan.json'
    if a.stage=='prepare':prepare(a.reference_checkpoint,a.splits,a.dataset_dir,a.output_dir);return
    plan=check_plan(path,a.reference_checkpoint,a.dataset_dir)
    if a.stage=='cache':
        cache_boxes(plan,a.dataset_dir,a.cache_dir,Path(a.output_dir)/'box-backups',a.reuse_backup,a.max_hours,a.chunk_frames,a.device)
    else:
        if not a.checkpoint or not a.rollout_dir:p.error('evaluate requires --checkpoint and --rollout-dir')
        evaluate(plan,path,a.reference_checkpoint,a.checkpoint,a.dataset_dir,a.rollout_dir,a.device,a.max_hours,a.max_episodes,a.sam_checkpoint)


if __name__=='__main__':main()
