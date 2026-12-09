"""Bounded oracle-box diagnosis, proposal ranking, and independent training-demo validation.

No training cache or policy checkpoint is written. Reference labels are passed to
scoring and the explicitly labeled oracle SAM control only, never the selector.
"""
import argparse
import base64
import html
import importlib.metadata
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from scripts.libero.audit_sam_perception import score_prediction
from scripts.libero.ood_rollout_protocol import write_json
from src.perception.candidate_selection import (CropScorer, default_selector, select_candidates,
                                                detector_from_metadata, SELECTION)
from src.perception.mask_cache import sha256
from src.perception.quality import mask_box, reference_masks
from src.perception.sam import BoxPromptedSAM, save_overlay
from src.policies.libero_images import policy_image

BASE = 'IDEA-Research/grounding-dino-base'
TINY = 'IDEA-Research/grounding-dino-tiny'
ROOT = Path(__file__).resolve().parents[2]
GATES = dict(min_scorable_fraction=.5, min_box_hit_rate=.75, min_mean_mask_iou=.5)


def task_name(item):
    return item.split('/')[0]


def training_samples(samples, split):
    training = set(split['train'])
    return [s for s in samples if f"{s['task']}/{s['demo']}" in training]


def validation_demos(split, previous, per_task=2):
    used = {f"{s['task']}/{s['demo']}" for s in previous}
    tasks = sorted({task_name(x) for x in split['train']})
    selected = []
    for task in tasks:
        choices = sorted({x for x in split['train'] if task_name(x) == task} - used,
                         key=lambda x: int(x.rsplit('_', 1)[1]))
        if len(choices) < per_task:
            raise ValueError(f'Not enough additional training demos for {task}')
        selected.extend(choices[:per_task])
    return selected


def stage_frames(length):
    if length < 4:
        raise ValueError('Need at least four frames for stage coverage')
    frames = sorted({round((length-1)*f) for f in (0., .25, .5, .75)})
    if len(frames) < 4:
        frames = np.linspace(0, length-1, 4, dtype=int).tolist()
    return frames


def aggregate(rows):
    result = {}
    for method in sorted({r['method'] for r in rows}):
        tasks = {}
        for task in sorted({r['task'] for r in rows if r['method'] == method}):
            selected = [r for r in rows if r['method'] == method and r['task'] == task]
            metrics = [r['metrics'][0] for r in selected if r['metrics'][0]['selected_mask_iou'] is not None]
            tasks[task] = dict(frames=len(selected), scorable=len(metrics),
                box_hits=sum(m['selected_box_iou'] >= .5 for m in metrics),
                proposal_hits=sum((m['best_proposal_box_iou'] or 0.) >= .5 for m in metrics),
                mean_mask_iou=float(np.mean([m['selected_mask_iou'] for m in metrics])) if metrics else None)
        result[method] = tasks
    return result


def validation_gate(summary, expected_tasks):
    failures = []
    for task in expected_tasks:
        r = summary.get('clip_candidate', {}).get(task)
        if not r or r['scorable'] < r['frames'] * GATES['min_scorable_fraction']:
            failures.append(task + ': insufficient visible reference frames')
        elif (r['box_hits']/r['scorable'] < GATES['min_box_hit_rate'] or
              r['mean_mask_iou'] < GATES['min_mean_mask_iou']):
            failures.append(task + ': grounding below predeclared pilot thresholds')
    return dict(eligible_for_pilot=not failures, failures=failures, thresholds=GATES,
                note='Engineering screening thresholds, not proof of task success. Visual review is also required.')


def save_report(out, report):
    report['summary'] = aggregate(report['rows'])
    write_json(out/'report.json', report)
    parts = ['<!doctype html><meta charset="utf-8"><title>SAM repair diagnostics</title>',
             '<style>body{font:16px system-ui;max-width:1100px;margin:24px auto}img{width:384px;image-rendering:pixelated}pre{white-space:pre-wrap}</style>',
             '<h1>'+html.escape(report['stage'])+'</h1><p>Green: target. Blue: basket. Oracle boxes are simulator labels, not deployable perception. Candidate selection uses no reference labels.</p>',
             '<pre>'+html.escape(json.dumps(report['summary'],indent=2))+'</pre>']
    for sample in report['samples']:
        parts.append('<h2>'+html.escape(sample['id'])+'</h2>')
        paths = [('Simulator reference', sample['id']+'/reference.png')]
        paths += [(r['method'], r['overlay']) for r in report['rows'] if r['id'] == sample['id'] and r.get('overlay')]
        for label, path in paths:
            file = out/path
            if file.exists():
                parts.append('<h3>'+html.escape(label)+'</h3><img src="data:image/png;base64,'+base64.b64encode(file.read_bytes()).decode()+'">')
        for row in report['rows']:
            if row['id'] != sample['id'] or not row.get('selection_details'):
                continue
            parts.append('<h3>Target proposal ranking</h3><p>Reference IoU is diagnostic only; it never enters selection.</p>'
                         '<table border="1" cellpadding="6"><tr><th>DINO rank</th><th>DINO score</th>'
                         '<th>CLIP margin</th><th>Excluded</th><th>Selected</th><th>Reference box IoU</th></tr>')
            ious = row['metrics'][0]['proposal_box_ious']
            for detail in row['selection_details']:
                values = [detail['rank'], round(detail['dino_score'],4), detail.get('clip_margin'),
                          detail['excluded'], detail.get('selected',False),
                          ious[detail['rank']-1] if ious else None]
                parts.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>')
            parts.append('</table>')
    (out/'review.html').write_text('\n'.join(parts))


def sample_reference(sample, dataset_dir, env):
    with h5py.File(Path(dataset_dir)/f"{sample['task']}_demo.hdf5",'r') as f:
        demo = f["data/"+sample['demo']]
        state = np.asarray(demo['states'][sample['frame']])
        stored = policy_image(np.asarray(demo['obs/agentview_rgb'][sample['frame']]))
    env.reset()
    if env.get_sim_state().shape != state.shape:
        raise ValueError('Simulator state layout mismatch')
    obs = env.set_init_state(state)
    target = sample['task'][len('pick_up_the_'):-len('_and_place_it_in_the_basket')]+'_1'
    if env.env.parsed_problem['goal_state'][0][1] != target:
        raise ValueError('Simulator goal and task identity mismatch')
    rgb = policy_image(np.asarray(obs['agentview_image']))
    reference = reference_masks(obs, env.instance_to_id, target)
    return rgb, reference, float(np.abs(rgb.astype(float)-stored).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['development','validation'], required=True)
    p.add_argument('--audit-dir', required=True, help='Original complete audit folder including reference.npz files')
    p.add_argument('--checkpoint', required=True, help='Original test_1 checkpoint, for exact prompts and SAM identity')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--development-dir', help='Frozen configuration from development; required for validation')
    p.add_argument('--splits', default='configs/ood_experiments/experiment_5.json')
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    prior_dir, out = Path(a.audit_dir), Path(a.output_dir)
    prior = json.loads((prior_dir/'audit.json').read_text())
    if not prior['completed'] or prior['models'][BASE]['status'] != 'complete':
        raise ValueError('Use a completed tiny/base audit')
    if sha256(a.checkpoint) != prior['checkpoint_sha256']:
        raise ValueError('Checkpoint must match the original audit')
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    split = json.loads(Path(a.splits).read_text())
    prompts = {t:m['prompts'] for t,m in checkpoint['perception_metadata'].items()}
    tasks = sorted({task_name(d) for d in split['train']})
    forbidden = {'pick_up_the_salad_dressing_and_place_it_in_the_basket',
                 'pick_up_the_tomato_sauce_and_place_it_in_the_basket'}
    if set(tasks) & forbidden or len(tasks) != 8:
        raise ValueError('Use the eight-task experiment_5 training split')
    first = checkpoint['perception_metadata'][tasks[0]]
    if any(checkpoint['perception_metadata'][t]['sam'] != first['sam'] for t in tasks):
        raise ValueError('Inconsistent training SAM metadata')
    if sha256(a.sam_checkpoint) != first['sam']['checkpoint_sha256']:
        raise ValueError('SAM checkpoint differs from original audit')
    development = None
    if a.stage == 'development':
        # Existing render outputs avoid repeating simulation and DINO inference.
        samples = prior['samples']
        selector = default_selector([prompts[t][0] for t in tasks] + ['basket'])
        frozen = dict(prior['models'][BASE]['metadata'], selection=SELECTION, selector=selector)
    else:
        if not a.development_dir:
            p.error('Validation requires --development-dir')
        development = Path(a.development_dir)
        dev_report = json.loads((development/'report.json').read_text())
        if not dev_report['completed'] or dev_report['manifest']['audit_sha256'] != sha256(prior_dir/'audit.json'):
            raise ValueError('Development must be complete and match this audit')
        if dev_report['manifest']['splits_sha256'] != sha256(a.splits):
            raise ValueError('Split changed after development')
        for path, digest in dev_report['manifest']['source_sha256'].items():
            if sha256(ROOT/path) != digest:
                raise ValueError('Perception implementation changed after development; start a new experiment')
        frozen = json.loads((development/'detector.json').read_text())
        if sha256(development/'detector.json') != dev_report['detector_sha256']:
            raise ValueError('Do not modify the frozen development configuration before validation')
        samples = []
        for item in validation_demos(split, prior['samples']):
            task, demo = item.split('/')
            with h5py.File(Path(a.dataset_dir)/f'{task}_demo.hdf5','r') as f:
                frames = stage_frames(len(f['data/'+demo+'/actions']))
            samples.extend(dict(task=task,demo=demo,frame=t,id=f'{task}/{demo}/{t}') for t in frames)
    manifest = dict(stage=a.stage, audit_sha256=sha256(prior_dir/'audit.json'),
        checkpoint_sha256=prior['checkpoint_sha256'], splits_sha256=sha256(a.splits),
        sam_sha256=sha256(a.sam_checkpoint), samples=[s['id'] for s in samples], prompts=prompts,
        source_sha256={str(f.resolve().relative_to(ROOT)):sha256(f) for f in [Path(__file__),Path('src/perception/candidate_selection.py'),
            Path('src/perception/grounding_dino.py'),Path('src/perception/sam.py'),
            Path('src/perception/quality.py'),Path('src/policies/libero_images.py'),
            Path('scripts/libero/audit_sam_perception.py')]},
        dataset_sha256={t:sha256(Path(a.dataset_dir)/f'{t}_demo.hdf5') for t in tasks} if a.stage=='validation' else {},
        development_detector_sha256=sha256(development/'detector.json') if development else None,
        reference_sha256={s['id']:sha256(prior_dir/s['id']/'reference.npz') for s in samples} if a.stage=='development' else {},
        versions={n:importlib.metadata.version(n) for n in ['torch','transformers','numpy']},
        libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'), device=a.device, gates=GATES)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():
        report = json.loads((out/'report.json').read_text())
        if report['manifest'] != manifest:
            raise ValueError('Resume inputs changed; choose a new output directory')
        if report['completed']:
            print('Already complete:',out/'review.html');return
        if (out/'detector.json').exists():
            frozen = json.loads((out/'detector.json').read_text())
            if report.get('detector_sha256') != sha256(out/'detector.json'):
                raise ValueError('Saved detector configuration changed')
    else:
        report = dict(stage=a.stage,manifest=manifest,completed=False,samples=[],rows=[],summary={},
            note='Training-only candidate experiment; oracle rows include the original diagnostic sample and are not deployable. No cache or policy training.')
        save_report(out,report)
    if a.stage=='development':
        scorer = CropScorer(frozen['selector'],a.device)
        frozen['selector'] = scorer.config
        detector = None
    else:
        detector = detector_from_metadata(frozen,a.device)
        scorer = detector.scorer
    write_json(out/'detector.json',frozen)
    write_json(out/'prompts.json',prompts)
    report['detector_sha256'] = sha256(out/'detector.json')
    save_report(out,report)
    sam = BoxPromptedSAM(a.sam_checkpoint,first['sam']['model'],a.device)
    environment = None
    env_task = None
    if a.stage=='validation':
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import SegmentationRenderEnv
        suite = benchmark.get_benchmark_dict()['libero_object']()
        specs = {suite.get_task(i).name:suite.get_task(i) for i in range(suite.n_tasks)}
    eligible = {s['id'] for s in training_samples(samples,split)}
    completed = {r['id'] for r in report['rows'] if r['method']=='oracle_box_sam'}
    try:
        for sample in samples:
            if sample['id'] in completed:
                continue
            folder = out/sample['id'];folder.mkdir(parents=True,exist_ok=True)
            if a.stage=='development':
                refpath = prior_dir/sample['id']/'reference.npz'
                if not refpath.is_file():
                    raise ValueError(f'Missing {refpath}. Select the original Drive audit folder, not only the downloaded JSON/HTML.')
                with np.load(refpath) as data:
                    rgb, reference = data['rgb'],data['masks']
                mae = sample['image_mae_0_255']
                old = next(r for r in prior['predictions'] if r['id']==sample['id'] and r['model']==BASE)
                baseline=(np.array(old['boxes'],np.float32),np.array(old['scores'],np.float32))
                candidates=old['candidates']
            else:
                if env_task != sample['task']:
                    if environment:environment.close()
                    spec = specs[sample['task']]
                    environment = SegmentationRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/spec.problem_folder/spec.bddl_file),camera_heights=128,camera_widths=128)
                    environment.seed(0);env_task=sample['task']
                rgb, reference, mae = sample_reference(sample,a.dataset_dir,environment)
                predictions, proposals = detector.detector.predict_batch([rgb],prompts[sample['task']],return_candidates=True,
                    candidate_threshold=frozen['selector']['candidate_threshold'],max_candidates=frozen['selector']['max_candidates'])
                baseline,candidates=predictions[0],proposals[0]
            boxes = np.array([mask_box(m) if m.sum()>=8 else [0]*4 for m in reference],np.float32)
            save_overlay(rgb,reference,boxes,folder/'reference.png')
            rows=[]
            def record(method,selected,details=None):
                masks,_,_ = sam(rgb,selected)
                path=folder/(method+'.png');save_overlay(rgb,masks,selected,path)
                return dict(sample,method=method,metrics=score_prediction(selected,masks,reference,candidates),
                            boxes=selected.tolist(),selection_details=details,overlay=str(path.relative_to(out)),
                            proposal_recall_is_oracle_diagnostic=True)
            if sample['id'] in eligible:
                revised, details = select_candidates(rgb,prompts[sample['task']],baseline,candidates,frozen['selector'],scorer)
                rows.append(record('clip_candidate',revised[0],details))
                rows.append(record('base_highest_score',baseline[0]))
                if a.stage=='development':
                    tiny=next(r for r in prior['predictions'] if r['id']==sample['id'] and r['model']==TINY)
                    rows.append(dict(sample,method='tiny_highest_score',metrics=tiny['metrics']))
            # Oracle last: a saved oracle row indicates the entire sample was published.
            rows.append(record('oracle_box_sam',boxes))
            report['samples'].append(dict(sample,image_mae_0_255=mae,candidate_tuning_eligible=sample['id'] in eligible))
            report['rows'].extend(rows);save_report(out,report)
            print(f"Saved {len(report['samples'])}/{len(samples)} samples: {sample['id']}",flush=True)
    finally:
        if environment:environment.close()
    report['completed']=True
    report['summary']=aggregate(report['rows'])
    if a.stage=='validation':
        report['gate']=validation_gate(report['summary'],tasks)
    save_report(out,report)
    print(json.dumps(report.get('gate',report['summary']),indent=2),flush=True)
    print('Review:',out/'review.html','; report:',out/'report.json',flush=True)


if __name__=='__main__':main()
