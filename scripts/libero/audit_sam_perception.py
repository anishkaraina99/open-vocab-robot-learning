"""Compare frozen detectors against simulator instance labels on a small training sample.

Reference labels score predictions only. This script never trains a policy, writes a
training cache, chooses a production box using reference labels, or runs a rollout.
"""
import argparse
import base64
import gc
import html
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw
from scripts.libero.ood_rollout_protocol import write_json
from src.perception.grounding_dino import GroundingDINO
from src.perception.mask_cache import sha256
from src.perception.quality import initial_cache_quality, mask_box, mask_iou, box_iou, reference_masks
from src.perception.sam import BoxPromptedSAM, save_overlay
from src.policies.libero_images import policy_image


def sample_frames(split, tasks, demos, lengths):
    selected = set(split['train'])
    rows = []
    for task in tasks:
        for demo in demos:
            if f'{task}/{demo}' not in selected:
                raise ValueError(f'Audit sample must be in training split: {task}/{demo}')
            n = lengths[(task, demo)]
            if n < 2:
                raise ValueError('Audit demonstration needs at least two frames')
            for t in sorted({0, n // 2}):
                rows.append(dict(task=task, demo=demo, frame=t,
                                 id=f'{task}/{demo}/{t}'))
    return rows


def score_prediction(boxes, masks, reference, candidates):
    metrics = []
    for i in range(2):
        pixels = int(reference[i].sum())
        ref_box = mask_box(reference[i])
        # Tiny/occluded references are reported as unscorable, not successful.
        visible = pixels >= 8
        proposals = [box_iou(r['box'], ref_box) for r in candidates[i]] if visible else []
        metrics.append(dict(channel=['target', 'destination'][i], reference_pixels=pixels,
            reference_box=ref_box, selected_box_iou=box_iou(boxes[i], ref_box) if visible else None,
            selected_mask_iou=mask_iou(masks[i], reference[i]) if visible else None,
            proposal_box_ious=proposals,
            best_proposal_box_iou=max(proposals, default=None),
            best_proposal_rank=int(np.argmax(proposals))+1 if proposals else None))
    return metrics


def summaries(rows):
    result = {}
    for model in sorted({r['model'] for r in rows}):
        by_task = {}
        for task in sorted({r['task'] for r in rows if r['model'] == model}):
            selected = [r for r in rows if r['model'] == model and r['task'] == task]
            visible = [r['metrics'][0] for r in selected if r['metrics'][0]['selected_mask_iou'] is not None]
            by_task[task] = dict(frames=len(selected), scorable_target_frames=len(visible),
                target_mask_mean_iou=float(np.mean([r['selected_mask_iou'] for r in visible])) if visible else None,
                target_box_iou_at_least_05=sum(r['selected_box_iou'] >= .5 for r in visible),
                identical_nonempty_masks=sum(r['identical_nonempty_masks'] for r in selected))
        result[model] = by_task
    return result


def render_review(out, report):
    parts = ['<!doctype html><meta charset="utf-8"><title>Perception audit</title>',
        '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto}img{width:512px;image-rendering:pixelated}section{border-top:1px solid #bbb;padding:16px 0}pre{white-space:pre-wrap}</style>',
        '<h1>Perception audit — training samples only</h1>',
        '<p>Green = target; blue = basket. Simulator labels are reference labels only, never policy inputs. '
        'Compare object identity, not just confidence. Best-proposal IoU is an oracle diagnostic, not a deployable selector. '
        'Unscorable/occluded references are excluded, not counted as correct. This is not a rollout success benchmark.</p>']
    def img(path):
        return '<img src="data:image/png;base64,' + base64.b64encode((out/path).read_bytes()).decode() + '">'
    for sample in report['samples']:
        parts.append('<section><h2>'+html.escape(sample['id'])+'</h2><h3>Simulator reference</h3>'+img(sample['reference_overlay']))
        parts.append('<p>Stored vs rendered RGB mean absolute difference: '+str(round(sample['image_mae_0_255'],3))+'</p>')
        parts.append('<h3>Original training cache</h3>'+img(sample['cache_overlay']))
        for row in report['predictions']:
            if row['id'] == sample['id']:
                parts.append('<h3>'+html.escape(row['model'])+'</h3>'+img(row['overlay'])+
                    '<p>Selected SAM masks (above); ranked target box proposals (below).</p>'+img(row['proposal_overlay'])+
                    '<pre>'+html.escape(json.dumps(row['metrics'][0],indent=2))+'</pre>')
        parts.append('</section>')
    parts.append('<h2>Status and summary</h2><pre>'+html.escape(json.dumps(report['summary'],indent=2))+'</pre>')
    (out/'review.html').write_text('\n'.join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--splits', default='configs/ood_experiments/test_1.json')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--candidate-model', default='IDEA-Research/grounding-dino-base')
    p.add_argument('--current-only', action='store_true', help='Skip candidate model download/inference')
    p.add_argument('--tasks', nargs='+', help='Restrict to named training tasks; default all training tasks')
    p.add_argument('--demos', nargs='+', default=['demo_1', 'demo_25'])
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    # Fail before hashing datasets or creating output when setup is incomplete.
    try:
        versions = {n: importlib.metadata.version(n)
                    for n in ('torch', 'transformers', 'robosuite', 'mujoco')}
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import SegmentationRenderEnv
    except (importlib.metadata.PackageNotFoundError, ImportError) as exc:
        raise RuntimeError(
            'Simulator environment is incomplete. Run the Install the simulator '
            'cell in audit_sam_perception_colab.ipynb using the same PY interpreter, '
            'then rerun this audit. No training is required.'
        ) from exc
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose a new audit output directory; preserve previous evidence')
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    split = json.loads(Path(a.splits).read_text())
    if split != checkpoint['splits']:
        raise ValueError('Audit split must match the checkpoint')
    train_tasks = sorted({d.split('/')[0] for d in split['train']})
    tasks = train_tasks if a.tasks is None else list(dict.fromkeys(a.tasks))
    if not tasks or set(tasks)-set(train_tasks):
        raise ValueError('Audit only training tasks; keep held-out tasks out of model selection')
    meta = checkpoint['perception_metadata']
    first = meta[tasks[0]]
    if any(meta[t]['detector'] != first['detector'] or meta[t]['sam'] != first['sam'] for t in tasks):
        raise ValueError('Expected consistent detector/SAM settings across tasks')
    if sha256(a.sam_checkpoint) != first['sam']['checkpoint_sha256']:
        raise ValueError('Use the training SAM weights')
    lengths = {}
    for task in tasks:
        with h5py.File(Path(a.dataset_dir)/f'{task}_demo.hdf5', 'r') as f:
            for demo in a.demos:
                lengths[(task, demo)] = len(f[f'data/{demo}/actions'])
    samples = sample_frames(split, tasks, a.demos, lengths)
    quality = initial_cache_quality(a.cache_dir, [d for d in split['train'] if d.split('/')[0] in tasks])
    report = dict(protocol='training_only_perception_audit_v1', completed=False,
        checkpoint_sha256=sha256(a.checkpoint), training_cache_quality=quality,
        samples=[], predictions=[], models={}, summary={},
        provenance=dict(libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'),
            versions=versions,
            source_sha256={str(x):sha256(x) for x in [Path(__file__),Path('src/perception/grounding_dino.py'),Path('src/perception/quality.py')]},
            dataset_sha256={t:sha256(Path(a.dataset_dir)/f'{t}_demo.hdf5') for t in tasks}),
        note='Diagnostic training sample. Reference masks never enter the policy or choose production proposals. No cache generation or training is authorized by an audit score.')
    def save():
        report['summary'] = summaries(report['predictions'])
        write_json(out/'audit.json', report)
        render_review(out, report)
    print('Initial training-mask quality:', quality, flush=True)
    print(f'Auditing {len(samples)} frames across {len(tasks)} training tasks. No rollouts or training.', flush=True)
    save()
    suite = benchmark.get_benchmark_dict()['libero_object']()
    task_lookup = {suite.get_task(i).name:suite.get_task(i) for i in range(suite.n_tasks)}
    memory = []
    # Build exact paired RGB/instance-label references before loading detector models.
    for task in tasks:
        task_spec = task_lookup[task]
        bddl = Path(get_libero_path('bddl_files'))/task_spec.problem_folder/task_spec.bddl_file
        env = SegmentationRenderEnv(bddl_file_name=str(bddl), camera_heights=128, camera_widths=128)
        env.seed(0)
        try:
            with h5py.File(Path(a.dataset_dir)/f'{task}_demo.hdf5','r') as f, h5py.File(Path(a.cache_dir)/f'{task}.hdf5','r') as c:
                target = task[len('pick_up_the_'):-len('_and_place_it_in_the_basket')]+'_1'
                for sample in [s for s in samples if s['task'] == task]:
                    d, g = f['data/'+sample['demo']], c['data/'+sample['demo']]
                    t = sample['frame']
                    env.reset()
                    if env.get_sim_state().shape != d['states'][t].shape:
                        raise ValueError('Simulator/dataset state layout mismatch')
                    obs = env.set_init_state(np.asarray(d['states'][t]))
                    if env.env.parsed_problem['goal_state'][0][1] != target:
                        raise ValueError('Task name and simulator goal target differ')
                    reference = reference_masks(obs, env.instance_to_id, target)
                    rgb = policy_image(np.asarray(obs['agentview_image']))
                    stored_rgb = policy_image(np.asarray(d['obs/agentview_rgb'][t]))
                    if rgb.shape != stored_rgb.shape or rgb.shape[:2] != reference.shape[1:]:
                        raise ValueError('Reference and RGB sizes differ')
                    folder = out/sample['id']; folder.mkdir(parents=True, exist_ok=True)
                    reference_boxes = [mask_box(m) or [0]*4 for m in reference]
                    save_overlay(rgb, reference, reference_boxes, folder/'reference.png')
                    if not g['masks_complete'][t]:
                        raise ValueError('Incomplete training cache sample')
                    save_overlay(stored_rgb, np.asarray(g['masks'][t]), np.asarray(g['boxes'][t]), folder/'cache.png')
                    np.savez_compressed(folder/'reference.npz',rgb=rgb, masks=reference)
                    report['samples'].append(dict(sample,
                        reference_overlay=str((folder/'reference.png').relative_to(out)),
                        cache_overlay=str((folder/'cache.png').relative_to(out)),
                        image_mae_0_255=float(np.abs(rgb.astype(float)-stored_rgb).mean()),
                        instance_ids={n:int(env.instance_to_id[n]) for n in (target,'basket_1')},
                        visible_pixels=reference.sum(axis=(1,2)).tolist()))
                    memory.append((sample, rgb, reference)); save()
        finally:
            env.close()
    config = first['detector']
    models = [config['model_id']]
    if not a.current_only and a.candidate_model not in models:
        models.append(a.candidate_model)
    sam = BoxPromptedSAM(a.sam_checkpoint, first['sam']['model'], a.device)
    for model_id in models:
        detector = None
        tag = model_id.replace('/','--')
        report['models'][model_id] = dict(status='running')
        save()
        try:
            detector = GroundingDINO(model_id,a.device,config['box_threshold'],config['text_threshold'])
            if model_id == config['model_id'] and detector.metadata != config:
                raise ValueError('Current detector revision/settings differ from checkpoint')
            report['models'][model_id]['metadata'] = detector.metadata
            for sample, rgb, reference in memory:
                started = time.monotonic()
                predictions, candidates = detector.predict_batch([rgb],meta[sample['task']]['prompts'],return_candidates=True)
                boxes, scores = predictions[0]
                masks, sam_scores, present = sam(rgb, boxes)
                folder = out/sample['id']
                overlay = folder/(tag+'.png')
                save_overlay(rgb,masks,boxes,overlay)
                proposals = Image.fromarray(rgb).resize((512,512),Image.Resampling.NEAREST)
                draw = ImageDraw.Draw(proposals)
                for rank, candidate in reversed(list(enumerate(candidates[0][0],1))):
                    box = np.asarray(candidate['box'])*4
                    color = 'lime' if candidate['above_production_threshold'] else 'orange'
                    draw.rectangle(tuple(box), outline=color, width=2)
                    draw.text((box[0],box[1]),str(rank),fill='white',stroke_width=1,stroke_fill='black')
                proposal_path = folder/(tag+'-proposals.png'); proposals.save(proposal_path)
                row = dict(sample,model=model_id,boxes=boxes.tolist(),scores=scores.tolist(),
                    candidates=candidates[0], sam_scores=sam_scores.tolist(),present=present.tolist(),
                    metrics=score_prediction(boxes,masks,reference,candidates[0]),
                    identical_nonempty_masks=bool(masks[0].any() and np.array_equal(masks[0],masks[1])),
                    seconds=time.monotonic()-started, overlay=str(overlay.relative_to(out)),
                    proposal_overlay=str(proposal_path.relative_to(out)))
                report['predictions'].append(row);save()
                print(f"{model_id}: {len([r for r in report['predictions'] if r['model']==model_id])}/{len(samples)}; {sample['task']}/{sample['demo']}/{sample['frame']}: target mask IoU={row['metrics'][0]['selected_mask_iou']}",flush=True)
            report['models'][model_id]['status'] = 'complete'
        except Exception as exc:
            report['models'][model_id].update(status='error',error=f'{type(exc).__name__}: {exc}')
            print(f'AUDIT MODEL FAILED: {model_id}: {exc}. Partial results saved.',flush=True)
        finally:
            del detector
            gc.collect()
            if a.device.startswith('cuda'):torch.cuda.empty_cache()
            save()
    report['completed'] = all(v['status']=='complete' for v in report['models'].values())
    save()
    print(json.dumps(report['summary'],indent=2),flush=True)
    print(f"Audit complete={report['completed']}. Review {out/'review.html'} and {out/'audit.json'}. Do not retrain based solely on these sample scores.",flush=True)
    if not report['completed']:
        raise RuntimeError('Audit incomplete; see per-model errors in audit.json')


if __name__ == '__main__':
    main()
