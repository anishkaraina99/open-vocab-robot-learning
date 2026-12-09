"""Small matched RGB/boxes/masks pilot after independently validated grounding.

All policies use identical complete demonstrations, validation selection, training
budget, and rollout states. This pilot is not the full OOD or data-efficiency study.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from scripts.libero.ood_rollout_protocol import write_json, load_records
from scripts.libero.repair_sam_perception import validation_gate
from src.perception.mask_cache import sha256

POLICIES = ('rgb','boxes','masks')
ROOT = Path(__file__).resolve().parents[2]


def pilot_split(shared, audit_samples, seed=42):
    """Select complete demos; avoid previously inspected audit states in eval sets."""
    inspected = {f"{s['task']}/{s['demo']}" for s in audit_samples}
    tasks = sorted({x.split('/')[0] for x in shared['train']})
    rng = np.random.default_rng(seed)
    result = {k:[] for k in ('train','val','test')}
    for task in tasks:
        for partition, count in [('train',5),('val',1),('test',1)]:
            choices = sorted(x for x in shared[partition] if x.split('/')[0] == task
                             and (partition == 'train' or x not in inspected))
            if len(choices)<count:
                raise ValueError(f'Insufficient uninspected {partition} demos for {task}')
            result[partition].extend(str(x) for x in rng.permutation(choices)[:count])
    return result


def checked_validation(directory):
    directory = Path(directory)
    report = json.loads((directory/'report.json').read_text())
    if report['stage'] != 'validation' or not report['completed']:
        raise ValueError('A completed independent validation report is required')
    tasks = sorted(report['summary']['clip_candidate'])
    if len(tasks)!=8 or not validation_gate(report['summary'],tasks)['eligible_for_pilot']:
        raise ValueError('Grounding validation failed. Inspect report; do not cache/train yet.')
    if sha256(directory/'detector.json') != report['detector_sha256']:
        raise ValueError('Validated detector changed')
    if report['manifest']['development_detector_sha256'] != report['detector_sha256']:
        raise ValueError('Validation did not use the frozen development selector')
    for path,digest in report['manifest']['source_sha256'].items():
        if sha256(ROOT/path)!=digest:
            raise ValueError('Perception implementation changed since validation; validate the new version first')
    return report


def implementation_hashes():
    paths = ['scripts/libero/compare_grounded_policies.py','scripts/libero/run_grounded.py',
             'scripts/libero/evaluate_sam_ood.py','scripts/libero/ood_rollout_protocol.py',
             'src/perception/candidate_selection.py','src/perception/grounding_dino.py',
             'src/perception/sam.py','src/policies/grounded_inference.py',
             'src/policies/grounded_lc_model.py','src/policies/grounded_libero_dataset.py',
             'src/policies/libero_images.py','src/policies/lc_model.py']
    return {p:sha256(ROOT/p) for p in paths}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','train','rollout'],required=True)
    p.add_argument('--validation-dir',required=True)
    p.add_argument('--audit-dir',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--splits',default='configs/ood_experiments/experiment_5.json')
    p.add_argument('--cache-dir',default='data/libero/grounding_repair_pilot')
    p.add_argument('--dataset-dir',default='data/libero/libero_object')
    p.add_argument('--sam-checkpoint',default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--device',default='cuda')
    p.add_argument('--reviewed',action='store_true',help='Confirm manual review of validation overlays')
    p.add_argument('--max-hours',type=float,default=3)
    a=p.parse_args()
    if a.max_hours<=0:p.error('Positive session duration required')
    if not a.reviewed:p.error('Inspect the validation HTML, then pass --reviewed')
    validation=checked_validation(a.validation_dir)
    prior=json.loads((Path(a.audit_dir)/'audit.json').read_text())
    if sha256(Path(a.audit_dir)/'audit.json')!=validation['manifest']['audit_sha256']:
        raise ValueError('Audit differs from validation source')
    if sha256(a.splits)!=validation['manifest']['splits_sha256']:
        raise ValueError('Shared split differs from validation source')
    shared=json.loads(Path(a.splits).read_text())
    split=pilot_split(shared,prior['samples'])
    out=Path(a.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    detector=json.loads((Path(a.validation_dir)/'detector.json').read_text())
    prompts=validation['manifest']['prompts']
    # Frozen pilot budget: 5 full trajectories per training task, 5 epochs.
    plan=dict(protocol='grounding_repair_matched_id_pilot_v1',splits=split,seed=42,epochs=5,
              batch_size=32,lr=.0001,policies=list(POLICIES),render_size=128,horizon=400,
              validation_sha256=sha256(Path(a.validation_dir)/'report.json'),detector=detector,prompts=prompts,
              source_sha256=implementation_hashes(),sam_sha256=sha256(a.sam_checkpoint),
              dataset_sha256={t:sha256(Path(a.dataset_dir)/f'{t}_demo.hdf5') for t in sorted({x.split('/')[0] for x in split['train']})},
              versions={n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','numpy')},
              note='40 train / 8 validation / 8 test demos across eight familiar tasks. No held-out-task OOD claims.')
    if plan['sam_sha256']!=validation['manifest']['sam_sha256'] or plan['dataset_sha256']!=validation['manifest']['dataset_sha256']:
        raise ValueError('SAM weights or source datasets changed since perception validation')
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
        raise ValueError('Pilot source/settings changed; preserve prior output and use a new directory')
    write_json(out/'plan.json',plan)
    write_json(out/'splits.json',split)
    write_json(out/'detector.json',detector)
    write_json(out/'prompts.json',prompts)
    if a.stage=='prepare':
        print('Pilot plan:',out/'plan.json','; cache these splits next.',flush=True);return
    if a.stage=='train':
        # Validate data joins and exact selector settings before training any policy.
        from src.policies.grounded_libero_dataset import GroundedLIBERODataset
        from src.perception.quality import initial_cache_quality,require_distinct_initial_masks
        for partition in ('train','val','test'):
            data=GroundedLIBERODataset(a.dataset_dir,out/'splits.json',partition,'masks',a.cache_dir)
            for task,meta in data.cache_metadata.items():
                if meta['detector']!=detector or meta['prompts']!=prompts[task] or meta['sam']['checkpoint_sha256']!=plan['sam_sha256']:
                    raise ValueError('Pilot cache does not use the validated perception settings')
            data.close()
        quality=initial_cache_quality(a.cache_dir,split['train'])
        write_json(out/'perception_quality.json',quality);require_distinct_initial_masks(quality)
        for policy in POLICIES:
            run='repair_'+policy
            best=out/'checkpoints'/run/'best.pt';history=out/'results'/run/'history.json'
            common=[sys.executable,str(ROOT/'scripts/libero/run_grounded.py'),'--policy',policy,
                    '--splits',str(out/'splits.json'),'--dataset-dir',str(Path(a.dataset_dir).resolve()),
                    '--cache-dir',str(Path(a.cache_dir).resolve()),'--epochs','5','--batch-size','32',
                    '--lr','.0001','--seed','42','--device',a.device,'--run-name',run,'--output-root',str(out)]
            if history.exists() or best.exists():
                if not history.exists() or not best.exists() or len(json.loads(history.read_text()))!=5:
                    raise ValueError('Incomplete pilot training: use a new output directory for a fresh matched run; do not silently reuse a partial model.')
            else:
                subprocess.run(common,check=True,cwd=ROOT)
            subprocess.run(common+['--mode','evaluate','--checkpoint',str(best)],check=True,cwd=ROOT)
        checkpoints=[torch.load(out/'checkpoints'/('repair_'+p)/'best.pt',map_location='cpu',weights_only=True) for p in POLICIES]
        for cp in checkpoints[1:]:
            if cp['selected_training_demos']!=checkpoints[0]['selected_training_demos']:
                raise ValueError('Policy training selections differ')
            for key in ('state_mean','state_std'):
                if not torch.equal(cp['model_state_dict'][key],checkpoints[0]['model_state_dict'][key]):
                    raise ValueError('Policy state normalization differs')
        write_json(out/'offline_comparison.json',{p:json.loads((out/'results'/('repair_'+p)/'test_results.json').read_text()) for p in POLICIES})
        print('Offline comparison saved. These MSEs are not rollout success rates.',flush=True);return
    from scripts.libero.evaluate_sam_ood import rollout
    from src.policies.grounded_inference import GroundedPolicyRunner
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite=benchmark.get_benchmark_dict()['libero_object']()
    tasks={suite.get_task(i).name:suite.get_task(i) for i in range(suite.n_tasks)}
    cases=[]
    for obj in ('alphabet soup','ketchup','milk'):
        task=f'pick_up_the_{obj.replace(" ","_")}_and_place_it_in_the_basket'
        demo=next(d.split('/')[1] for d in split['test'] if d.split('/')[0]==task)
        cases.append(dict(id=f'{task}/{demo}',scene_id=len(cases)+1,task_name=task,initial_demo=demo,
                          target_task=task,target_object=obj,condition='familiar_task_unseen_demo',demonstrated_pair=True))
    checkpoint_paths={p:out/'checkpoints'/('repair_'+p)/'best.pt' for p in POLICIES}
    # Fail before running any policy if the matched training is unfinished.
    for policy,path in checkpoint_paths.items():
        history=out/'results'/('repair_'+policy)/'history.json'
        if not path.is_file() or not history.is_file() or len(json.loads(history.read_text()))!=5:
            raise ValueError('Complete all three fixed-budget pilot trainings before rollouts')
        cp=torch.load(path,map_location='cpu',weights_only=True)
        if cp['splits']!=split or cp['config']['policy']!=policy or cp['selected_training_demos']!=split['train']:
            raise ValueError('Checkpoint does not match pilot policy/splits')
    rollout_manifest=dict(plan_sha256=sha256(out/'plan.json'),cases=cases,
        checkpoint_sha256={p:sha256(path) for p,path in checkpoint_paths.items()},
        bddl_sha256={c['task_name']:sha256(Path(get_libero_path('bddl_files'))/tasks[c['task_name']].problem_folder/tasks[c['task_name']].bddl_file) for c in cases},
        libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'),
        simulator_versions={n:importlib.metadata.version(n) for n in ('robosuite','mujoco','opencv-python')})
    manifest_path=out/'rollouts/manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=rollout_manifest:
        raise ValueError('Rollout environment/checkpoint changed; use a new output directory')
    write_json(manifest_path,rollout_manifest)
    deadline=time.monotonic()+a.max_hours*3600
    def summary():
        rows={p:load_records(out/'rollouts'/p/'episodes',cases) for p in POLICIES}
        write_json(out/'rollout_comparison.json',dict(scope='Three matched single trials per policy; diagnostic only',
            expected_per_policy=3,policies={p:dict(completed=len(v),successes=sum(x['success'] for x in v),episodes=v) for p,v in rows.items()}))
    summary()
    for policy in POLICIES:
        saved=load_records(out/'rollouts'/policy/'episodes',cases)
        pending=[c for c in cases if c['id'] not in {r['id'] for r in saved}]
        if not pending:continue
        if time.monotonic()>=deadline:return
        runner=GroundedPolicyRunner(checkpoint_paths[policy],a.device,a.sam_checkpoint)
        for case in pending:
            spec=tasks[case['task_name']]
            env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/spec.problem_folder/spec.bddl_file),camera_heights=128,camera_widths=128)
            env.seed(0)
            try:
                result=rollout(env,runner,case,a.dataset_dir,400,deadline,out/'rollouts'/policy/'videos'/(case['id']+'.mp4'))
                if result is None:return
                write_json(out/'rollouts'/policy/'episodes'/(case['id']+'.json'),result)
                summary();print(policy,case['target_object'],'success:',result['success'],flush=True)
            finally:env.close()
        del runner
        if a.device.startswith('cuda'):torch.cuda.empty_cache()


if __name__=='__main__':main()
