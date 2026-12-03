"""Three video diagnostics from alphabet-soup demo_1, which is included in training."""
import argparse
import importlib.metadata
import os
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from scripts.libero.evaluate_sam_ood import rollout
from scripts.libero.train_sam_test1 import validate_split
from scripts.libero.ood_rollout_protocol import write_json,load_records
from src.policies.grounded_inference import GroundedPolicyRunner
from src.perception.mask_cache import sha256


def diagnostic_cases():
    scene='pick_up_the_alphabet_soup_and_place_it_in_the_basket'
    return [dict(id=f'01/demo_1/{obj.replace(" ","_")}',scene_id=1,task_name=scene,initial_demo='demo_1',
                 target_object=obj,target_task=f'pick_up_the_{obj.replace(" ","_")}_and_place_it_in_the_basket',
                 condition=condition,demonstrated_pair=obj=='alphabet soup')
            for obj,condition in [('alphabet soup','demonstrated_target'),('milk','novel_scene_target_pair'),
                                  ('salad dressing','held_out_target')]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--dataset-dir',default='data/libero/libero_object')
    p.add_argument('--sam-checkpoint',default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--device',default='cuda')
    p.add_argument('--horizon',type=int,default=400)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--render-size',type=int,choices=(128,512),default=512,
                   help='128 matches native training renders; 512 preserves the original trial setup')
    p.add_argument('--target',choices=('alphabet soup','milk','salad dressing'),
                   help='Run one diagnostic target instead of all three')
    a=p.parse_args()
    if a.horizon<1:p.error('Horizon must be positive')
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    validate_split(checkpoint['splits'])
    if checkpoint['epoch']!=checkpoint['training_protocol']['epochs']:
        raise ValueError('Use final.pt after the fixed training budget completes')
    if checkpoint['config']['policy']!='masks':raise ValueError('Expected SAM mask policy')
    cases=[c for c in diagnostic_cases() if a.target is None or c['target_object']==a.target]
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite=benchmark.get_benchmark_dict()['libero_object']()
    task=next(suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name==cases[0]['task_name'])
    bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    manifest=dict(protocol='test_1_all_demo_training_three_video_diagnostic',checkpoint_sha256=sha256(a.checkpoint),
        cases=cases,horizon=a.horizon,seed=a.seed,training_epochs=checkpoint['epoch'],
        render_size=a.render_size,policy_size=128,
        device=a.device,libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'),
        versions={name:importlib.metadata.version(name) for name in ('torch','robosuite','mujoco','opencv-python')},
        initial_state_seen_in_training=True,validation_used=False,sam_sha256=sha256(a.sam_checkpoint),
        bddl_sha256=sha256(bddl),dataset_sha256=sha256(Path(a.dataset_dir)/f'{task.name}_demo.hdf5'),
        source_sha256={p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('evaluate_sam_ood.py'),
            Path(__file__).resolve().parents[2]/'src/policies/grounded_inference.py']})
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=manifest:
        raise ValueError('Existing diagnostic uses different settings; choose another output directory')
    write_json(out/'manifest.json',manifest)
    records=load_records(out/'episodes',cases)
    def save_summary():
        write_json(out/'summary.json',dict(scope='Single-trial video diagnostics; not benchmark success rates',
            initial_state_seen_in_training=True,completed=len(records),expected=len(cases),
            render_size=a.render_size,
            training_epochs=checkpoint['epoch'],validation_used=False,episodes=records))
    save_summary()
    pending=[c for c in cases if c['id'] not in {r['id'] for r in records}]
    if not pending:
        print('All selected diagnostics already saved.',flush=True);return
    runner=GroundedPolicyRunner(a.checkpoint,a.device,a.sam_checkpoint)
    env=OffScreenRenderEnv(bddl_file_name=str(bddl),camera_heights=a.render_size,camera_widths=a.render_size)
    env.seed(a.seed)
    try:
        for case in pending:
            print(f"Running {case['target_object']} from alphabet-soup demo_1; up to {a.horizon} steps.",flush=True)
            result=rollout(env,runner,case,a.dataset_dir,a.horizon,float('inf'),out/'videos'/(case['id']+'.mp4'))
            write_json(out/'episodes'/(case['id']+'.json'),result)
            records.append(result);save_summary()
            print(f"SAVED {len(records)}/{len(cases)}: {case['target_object']}, success={result['success']}, steps={result['steps']}",flush=True)
    finally:env.close()


if __name__=='__main__':main()
