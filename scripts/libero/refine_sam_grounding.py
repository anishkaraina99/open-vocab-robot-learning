"""Controlled perception experiments only: no cache writer or policy training.

Plan unseen training demos before development, compare fixed variants, explicitly
freeze a reviewed passing variant, then evaluate it on the reserved demos once.
"""
import argparse
import copy
import hashlib
import html
import importlib.metadata
import json
import os
import shutil
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from scripts.libero.ood_rollout_protocol import write_json
from scripts.libero.repair_sam_perception import (BASE,TINY,GATES,aggregate,save_report,
    sample_reference,stage_frames,validation_gate)
from scripts.libero.audit_sam_perception import score_prediction
from scripts.libero.analyze_grounding_failures import metrics
from src.perception.candidate_selection import CropScorer,select_candidates
from src.perception.grounding_refinement import (configuration,select_refined,merge_proposals,
    MASK_SELECTION,masked_configuration,select_masked,masked_crop)
from src.perception.grounding_dino import GroundingDINO
from src.perception.mask_cache import sha256
from src.perception.quality import mask_box
from src.perception.sam import BoxPromptedSAM,save_overlay

ROOT=Path(__file__).resolve().parents[2]
VARIANTS=('square_same_pool','square_expanded_pool','square_expanded_confidence')
FORBIDDEN={'pick_up_the_salad_dressing_and_place_it_in_the_basket',
           'pick_up_the_tomato_sauce_and_place_it_in_the_basket'}


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def sample_plan(split, development, validation, seed=42, additional_history=()):
    tasks=sorted({d.split('/')[0] for d in split['train']})
    if len(tasks)!=8 or set(tasks)&FORBIDDEN:raise ValueError('Use experiment_5 eight-task training split')
    training=set(split['train']);used={f"{s['task']}/{s['demo']}" for r in (development,validation,*additional_history) for s in r['samples']}
    if any(f"{s['task']}/{s['demo']}" not in training for s in validation['samples']):
        raise ValueError('Historical validation must contain only eligible training demonstrations')
    rng=np.random.default_rng(seed);reserved=[];seen=[]
    for task in tasks:
        old=sorted((s for s in validation['samples'] if s['task']==task),key=lambda s:(int(s['demo'].split('_')[-1]),s['frame']))
        demo=old[0]['demo'];frames=[s for s in old if s['demo']==demo]
        seen.extend({k:s[k] for k in ('id','task','demo','frame')} for s in (frames[0],frames[-1]))
        available=sorted(d for d in training-used if d.split('/')[0]==task)
        if len(available)<2:raise ValueError('Insufficient untouched training demonstrations')
        reserved.extend(str(x) for x in rng.permutation(available)[:2])
    return dict(development=seen,validation_demos=reserved,previously_inspected_demos=sorted(used),seed=seed)


def gate_for(report,method,tasks):
    summary=aggregate(report['rows'])
    return validation_gate({'clip_candidate':summary.get(method,{})},tasks)


def freeze_choice(report,tasks):
    if not report['completed']:raise ValueError('Complete development before freezing a method')
    methods=report.get('candidate_methods',VARIANTS)
    passing=[m for m in methods if gate_for(report,m,tasks)['eligible_for_pilot']]
    if not passing:raise ValueError('No candidate passes the unchanged development screen. Stop; do not validate, cache, or train.')
    def mean_iou(method):
        return np.mean([r['metrics'][0]['selected_mask_iou'] for r in report['rows']
                        if r['method']==method and r['metrics'][0]['selected_mask_iou'] is not None])
    return max(passing,key=lambda m:(mean_iou(m),-list(methods).index(m)))


class SavedScorer:
    """Reuse compatible numerical CLIP outputs within a fixed experiment manifest."""
    def __init__(self,scorer,path,contract):
        self.scorer=scorer;self.path=path;self.contract=contract
        self.saved=json.loads(path.read_text()) if path.exists() else dict(contract=contract,values={})
        if self.saved['contract']!=contract:raise ValueError('CLIP intermediate provenance mismatch')
    def __call__(self,crops,labels):
        key=signature(dict(crops=[hashlib.sha256(c.tobytes()+str(c.size).encode()).hexdigest() for c in crops],labels=labels))
        if key not in self.saved['values']:
            # Different DINO boxes can yield identical SAM masks/crops. Encode each
            # distinct crop once, including when a resumed call has a different list.
            vectors=self.saved.setdefault('crop_scores',{})
            keys=[signature(dict(pixels=hashlib.sha256(c.tobytes()).hexdigest(),size=c.size,mode=c.mode,labels=labels)) for c in crops]
            missing={k:c for k,c in zip(keys,crops) if k not in vectors}
            items=list(missing.items())
            for i in range(0,len(items),16):
                batch=items[i:i+16];values=np.asarray(self.scorer([c for _,c in batch],labels))
                if values.shape!=(len(batch),len(labels)) or not np.isfinite(values).all():raise ValueError('Invalid CLIP intermediate')
                vectors.update({k:v.tolist() for (k,_),v in zip(batch,values)})
                write_json(self.path,self.saved)
            values=np.array([vectors[k] for k in keys])
            if not np.isfinite(values).all():raise ValueError('Nonfinite CLIP intermediate')
            self.saved['values'][key]=values.tolist();write_json(self.path,self.saved)
        return np.array(self.saved['values'][key])


def source_hashes():
    paths=['scripts/libero/refine_sam_grounding.py','scripts/libero/repair_sam_perception.py',
        'scripts/libero/audit_sam_perception.py','src/perception/grounding_refinement.py',
        'src/perception/candidate_selection.py','src/perception/grounding_dino.py','src/perception/sam.py',
        'src/perception/quality.py','src/policies/libero_images.py',
        'scripts/libero/analyze_grounding_failures.py']
    return {p:sha256(ROOT/p) for p in paths}


def publish_report(out,report):
    report['comparison']=metrics(report['rows'])
    if MASK_SELECTION in report['comparison']:
        old={r['id']:r for r in report['rows'] if r['method']=='square_expanded_pool'}
        new={r['id']:r for r in report['rows'] if r['method']==MASK_SELECTION}
        changes=dict(repaired=[],regressed=[],still_failed=[],still_correct=[])
        for identity in sorted(old.keys() & new.keys()):
            before=old[identity]['metrics'][0]['selected_box_iou']
            after=new[identity]['metrics'][0]['selected_box_iou']
            if before is None or after is None:continue
            key=('still_correct' if after>=.5 else 'regressed') if before>=.5 else ('repaired' if after>=.5 else 'still_failed')
            changes[key].append(identity)
        report['selection_changes']=changes
    save_report(out,report)
    detail='<h2>Target and basket metrics (kept separate)</h2><pre>'+html.escape(json.dumps(report['comparison'],indent=2))+'</pre>'
    detail+='<h2>Screening decisions</h2><pre>'+html.escape(json.dumps(report.get('gates',{}),indent=2))+'</pre>'
    detail+='<h2>Repairs and regressions versus expanded pool</h2><pre>'+html.escape(json.dumps(report.get('selection_changes',{}),indent=2))+'</pre>'
    # Supplement the detailed tables with one genuinely side-by-side strip per frame.
    import base64
    detail+='<h2>Side-by-side comparison</h2><style>.comparison{display:flex;overflow-x:auto;gap:12px}.comparison figure{margin:0}.comparison img{width:256px}</style>'
    for sample in report['samples']:
        detail+='<h3>'+html.escape(sample['id'])+'</h3><div class="comparison">'
        for row in report['rows']:
            if row['id']!=sample['id'] or not row.get('overlay'):continue
            path=out/row['overlay']
            if path.exists():detail+='<figure><figcaption>'+html.escape(row['method'])+'</figcaption><img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"></figure>'
        crop=out/sample['id']/'selected_masked_crop.png'
        if crop.exists():detail+='<figure><figcaption>Selected CLIP foreground input</figcaption><img src="data:image/png;base64,'+base64.b64encode(crop.read_bytes()).decode()+'"></figure>'
        detail+='</div>'
    with (out/'review.html').open('a') as f:f.write(detail)


def ranking_plan(a):
    """Reuse the failed development round, never reuse inspected validation labels."""
    prior=Path(a.ranking_from);out=Path(a.output_dir)
    if prior.resolve()==out.resolve():raise ValueError('Preserve the old round; choose a separate output directory')
    old=json.loads((prior/'plan.json').read_text())
    report=json.loads((prior/'development/report.json').read_text())
    if old.get('protocol')!='grounding_refinement_v2' or not report['completed'] or report['stage']!='development':
        raise ValueError('Use the completed expanded-pool development round')
    if report['manifest']['plan_sha256']!=sha256(prior/'plan.json'):
        raise ValueError('Prior development plan changed')
    # Reserve the same untouched demos. Even partial validation makes them ineligible.
    if (prior/'validation/report.json').exists():
        previous=json.loads((prior/'validation/report.json').read_text())
        if previous.get('samples') or previous.get('rows'):
            raise ValueError('Reserved validation was already run; stop and reserve fresh training demos explicitly')
    if a.inspected_reports:raise ValueError('Additional inspected reports require an explicit fresh validation plan')
    split=json.loads(Path(a.splits).read_text());training=set(split['train'])
    tasks=sorted({d.split('/')[0] for d in training})
    samples=old['samples']
    dev={f"{s['task']}/{s['demo']}" for s in samples['development']}
    reserved=set(samples['validation_demos'])
    if (len(tasks)!=8 or set(tasks)&FORBIDDEN or sorted(old['prompts'])!=tasks or len(samples['development'])!=16
        or len(reserved)!=16 or not (dev|reserved)<=training or reserved & (dev|set(samples['previously_inspected_demos']))
        or any(sum(d.startswith(t+'/') for d in reserved)!=2 for t in tasks)
        or any(sum(s['task']==t for s in samples['development'])!=2 for t in tasks)):
        raise ValueError('Invalid training-only development/independent validation split')
    if report['manifest']['sample_ids']!=[s['id'] for s in samples['development']] or {s['id'] for s in report['samples']}!=set(report['manifest']['sample_ids']):
        raise ValueError('Prior report sample IDs differ from plan')
    if old['splits_sha256']!=sha256(a.splits) or old['sam_sha256']!=sha256(a.sam_checkpoint) or old['gates']!=GATES:
        raise ValueError('Split, SAM weights, or gate changed')
    if a.stage=='validation':
        for task,digest in old['dataset_sha256'].items():
            if sha256(Path(a.dataset_dir)/f'{task}_demo.hdf5')!=digest:raise ValueError('Validation source dataset changed')
    plan=copy.deepcopy(old)
    plan.update(protocol='sam_masked_ranking_v3',source_sha256=source_hashes(),
        reuse_plan_sha256=sha256(prior/'plan.json'),reuse_report_sha256=sha256(prior/'development/report.json'),
        candidate_methods=[MASK_SELECTION],device=a.device,
        versions={n:importlib.metadata.version(n) for n in ('torch','transformers','numpy')},
        note='Reuse the exact 16 development observations and controls. Reference labels never enter ranking. No cache/training.')
    cfg=old['configs']['square_expanded_pool']
    plan['configs'][MASK_SELECTION]=masked_configuration(cfg['labels'],cfg['clip_revision'])
    # No silent proposal/preprocessing change in a reused control comparison.
    if cfg!=configuration(cfg['labels'],cfg['clip_revision'],expanded=True):raise ValueError('Unsupported historical expanded-pool settings')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
        raise ValueError('Ranking experiment inputs/code changed; do not mix runs')
    write_json(out/'plan.json',plan)
    return plan


def restore_development_frame(a,plan,sample,folder,out):
    """Read verified old RGB/proposals and copy measured control rows, not rerun them."""
    prior=Path(a.ranking_from)/'development';source=prior/sample['id']
    meta=json.loads((source/'reference.json').read_text())
    if meta['plan_sha256']!=plan['reuse_plan_sha256'] or meta['sha256']!=sha256(source/'reference.npz'):
        raise ValueError('Prior observation provenance mismatch')
    with np.load(source/'reference.npz') as d:rgb,reference=d['rgb'],d['masks']
    prompt=plan['prompts'][sample['task']]
    cache=json.loads((source/'proposals.json').read_text())
    expected=signature(dict(plan=plan['reuse_plan_sha256'],rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),prompts=prompt))
    if cache['contract']!=expected:raise ValueError('Prior proposal provenance mismatch')
    cfg=plan['configs']['square_expanded_pool']
    pool=[merge_proposals([(prompt[0],cache['base']['pool'][0]),(cfg['descriptions'][prompt[0]],cache['extra']['pool'][0]),
        ('packaged food',cache['extra']['pool'][1])],cfg['dedup_iou'],cfg['pool_limit']),cache['base']['pool'][1]]
    historical=json.loads((prior/'report.json').read_text())
    controls=[copy.deepcopy(r) for r in historical['rows'] if r['id']==sample['id'] and r['method'] in ('square_expanded_pool','clip_candidate','oracle_box_sam')]
    if len(controls)!=3 or next(r for r in controls if r['method']=='square_expanded_pool')['candidates']!=pool:
        raise ValueError('Expanded proposals differ from measured development controls')
    for row in controls:
        shutil.copy2(prior/row['overlay'],folder/(row['method']+'.png'))
        row['overlay']=str((folder/(row['method']+'.png')).relative_to(out))
        row['reused_from_report_sha256']=plan['reuse_report_sha256']
    baseline=(np.array(cache['base']['boxes'],np.float32),np.array(cache['base']['scores'],np.float32))
    return rgb,reference,meta['image_mae_0_255'],baseline,pool,controls


def masked_predictions(sam,scorer,rgb,baseline,pool,config,folder,contract,controls=()):
    """One SAM image encoding for all candidates/controls, resumable before CLIP.

    Controls may include oracle prompts but are never inputs to candidate ranking.
    Cache publication is atomic and verified; decoding is sequential to bound VRAM.
    """
    h,w=rgb.shape[:2];alternatives=[]
    for row in pool[0]:
        box=np.asarray(row['box'],np.float32)
        valid=box.shape==(4,) and np.isfinite(box).all() and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
        alternatives.append(np.array([box if valid else np.zeros(4),baseline[0][1]],np.float32))
    # Always request basket, including empty target pools.
    alternatives.append(np.array([np.zeros(4),baseline[0][1]],np.float32))
    alternatives.extend(boxes for _,boxes,_,_ in controls)
    key=signature(dict(contract=contract,boxes=[x.tolist() for x in alternatives]))
    path=folder/'sam_candidates.npz';meta_path=folder/'sam_candidates.json'
    if path.exists() and meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if meta['contract']!=key or meta['sha256']!=sha256(path):raise ValueError('SAM intermediate provenance mismatch')
        with np.load(path) as d:all_masks=d['masks']
    else:
        outputs=sam.predict_many(rgb,alternatives)
        all_masks=np.stack([m[0] for m in outputs])
        with (folder/'sam_candidates.partial').open('wb') as f:np.savez_compressed(f,masks=all_masks)
        (folder/'sam_candidates.partial').replace(path)
        write_json(meta_path,dict(contract=key,sha256=sha256(path)))
    if all_masks.shape!=(len(alternatives),2,h,w):raise ValueError('Invalid saved SAM shape')
    count=len(pool[0]);basket=all_masks[count,1]
    cached=SavedScorer(scorer,folder/'masked_clip.json',key)
    prediction,details,selected=select_masked(rgb,config['prompts'],baseline,pool,all_masks[:count,0],basket,config,cached)
    if selected.any():masked_crop(rgb,selected,config).save(folder/'selected_masked_crop.png')
    return prediction,details,np.stack([selected,basket]),all_masks[count+1:]


def model_from_metadata(metadata,device):
    detector=GroundingDINO(metadata['model_id'],device,metadata['box_threshold'],metadata['text_threshold'],revision=metadata['revision'])
    if detector.metadata!=metadata:raise ValueError('DINO revision/configuration mismatch')
    return detector


def load_or_create_plan(a):
    if a.ranking_from:return ranking_plan(a)
    history=Path(a.history_dir);olddev=json.loads((history/'development/report.json').read_text())
    oldval=json.loads((history/'validation/report.json').read_text())
    if not olddev['completed'] or not oldval['completed'] or olddev['stage']!='development' or oldval['stage']!='validation':
        raise ValueError('Use the completed first-round development and validation reports')
    audit=json.loads((Path(a.audit_dir)/'audit.json').read_text())
    if not audit['completed']:raise ValueError('Original audit incomplete')
    for previous in (olddev,oldval):
        if previous['manifest']['splits_sha256']!=sha256(a.splits) or previous['manifest']['audit_sha256']!=sha256(Path(a.audit_dir)/'audit.json'):
            raise ValueError('Historical source/splits do not match')
        if previous['manifest']['sam_sha256']!=sha256(a.sam_checkpoint):raise ValueError('SAM weights changed')
    original=json.loads((history/'development/detector.json').read_text())
    if sha256(history/'development/detector.json')!=olddev['detector_sha256'] or oldval['detector_sha256']!=olddev['detector_sha256']:
        raise ValueError('Historical detector config changed')
    additional=[json.loads(Path(path).read_text()) for path in a.inspected_reports]
    split=json.loads(Path(a.splits).read_text());samples=sample_plan(split,olddev,oldval,additional_history=additional)
    tasks=sorted({d.split('/')[0] for d in split['train']});prompts={t:oldval['manifest']['prompts'][t] for t in tasks}
    labels=sorted({p for pair in prompts.values() for p in pair});revision=original['selector']['clip_revision']
    configs={m:configuration(labels,revision,expanded=m!='square_same_pool') for m in VARIANTS}
    configs['square_expanded_confidence']['score_confidence_weight']=.05
    datasets={t:sha256(Path(a.dataset_dir)/f'{t}_demo.hdf5') for t in tasks}
    if datasets!=oldval['manifest']['dataset_sha256']:raise ValueError('Source datasets differ from historical validation')
    plan=dict(protocol='grounding_refinement_v2',samples=samples,configs=configs,old_selector=original['selector'],
        models={m:audit['models'][m]['metadata'] for m in (BASE,TINY)},prompts=prompts,
        prior_hashes={s:sha256(history/s/'report.json') for s in ('development','validation')},
        additional_history_sha256=[sha256(path) for path in a.inspected_reports],
        audit_sha256=sha256(Path(a.audit_dir)/'audit.json'),splits_sha256=sha256(a.splits),
        dataset_sha256=datasets,sam_sha256=sha256(a.sam_checkpoint),source_sha256=source_hashes(),
        gates=GATES,render_size=128,device=a.device,seed=42,
        versions={n:importlib.metadata.version(n) for n in ('torch','transformers','numpy','robosuite','mujoco')},
        libero_revision=os.environ.get('LIBERO_REVISION','unrecorded'),
        note='Inspected v1 validation is now development. No policy caching/training is implemented here.')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
        raise ValueError('Experiment inputs/code changed; use a new directory and reserve new demos if validation was inspected')
    write_json(out/'plan.json',plan)
    return plan


def run_reused_development(a,plan,report,samples,out,plan_hash):
    """The focused attempt needs no DINO, simulator, or source dataset download."""
    config=dict(plan['configs'][MASK_SELECTION])
    scorer=CropScorer(config,a.device)
    sam=BoxPromptedSAM(a.sam_checkpoint,'vit_b',a.device)
    deadline=time.monotonic()+a.max_hours*3600
    done={s['id'] for s in report['samples']}
    for sample in [s for s in samples if s['id'] not in done][:a.max_samples]:
        if time.monotonic()>=deadline:break
        folder=out/sample['id'];folder.mkdir(parents=True,exist_ok=True)
        rgb,reference,mae,baseline,pool,rows=restore_development_frame(a,plan,sample,folder,out)
        contract=signature(dict(plan=plan_hash,rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),pool=pool))
        cfg=dict(config,prompts=plan['prompts'][sample['task']])
        prediction,details,segmentation,_=masked_predictions(sam,scorer,rgb,baseline,pool,cfg,folder,contract)
        # Privileged reference labels enter scoring/display only, after selection.
        oracle=np.array([mask_box(m) if m.sum()>=8 else [0]*4 for m in reference],np.float32)
        save_overlay(rgb,reference,oracle,folder/'reference.png')
        path=folder/(MASK_SELECTION+'.png');save_overlay(rgb,segmentation,prediction[0],path)
        rows.append(dict(sample,method=MASK_SELECTION,metrics=score_prediction(prediction[0],segmentation,reference,pool),
            boxes=prediction[0].tolist(),selection_details=details,candidates=pool,overlay=str(path.relative_to(out))))
        report['samples'].append(dict(sample,image_mae_0_255=mae));report['rows'].extend(rows)
        publish_report(out,report);print(f"Saved {len(report['samples'])}/{len(samples)}: {sample['id']}",flush=True)
    report['completed']=len(report['samples'])==len(samples)
    report['gates']={MASK_SELECTION:gate_for(report,MASK_SELECTION,sorted(plan['prompts']))}
    publish_report(out,report)
    print(json.dumps(dict(completed=report['completed'],gates=report['gates'],changes=report.get('selection_changes')),indent=2))
    print('Review:',out/'review.html')
    if not report['completed']:print('Rerun development to resume.')
    elif not report['gates'][MASK_SELECTION]['eligible_for_pilot']:
        print('STOP: focused attempt failed. Share report.json/review.html; do not freeze, cache, train, or start another tuning cycle.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['plan','development','freeze','validation'],required=True)
    p.add_argument('--history-dir');p.add_argument('--audit-dir');p.add_argument('--output-dir',required=True)
    p.add_argument('--splits',default='configs/ood_experiments/experiment_5.json')
    p.add_argument('--dataset-dir',default='data/libero/libero_object');p.add_argument('--sam-checkpoint',default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--device',default='cuda');p.add_argument('--max-samples',type=int,default=16);p.add_argument('--max-hours',type=float,default=1.)
    p.add_argument('--reviewed',action='store_true')
    p.add_argument('--ranking-from',help='Completed round-2 folder: reuse its 16 frames and untouched validation plan')
    p.add_argument('--inspected-reports',nargs='*',default=[],help='All additional inspected diagnostic reports when starting later rounds')
    a=p.parse_args()
    if a.max_samples<1 or a.max_hours<=0:p.error('Positive work limits required')
    if not a.ranking_from and (not a.history_dir or not a.audit_dir):p.error('Supply --ranking-from, or both --history-dir and --audit-dir for the original experiment')
    plan=load_or_create_plan(a);root=Path(a.output_dir);tasks=sorted(plan['prompts']);plan_hash=sha256(root/'plan.json')
    if a.stage=='plan':
        print(json.dumps(plan['samples'],indent=2));print('Reserved validation demos before development.');return
    if a.stage=='freeze':
        if not a.reviewed:p.error('Review development overlays before freezing')
        report=json.loads((root/'development/report.json').read_text())
        if report['manifest']['plan_sha256']!=plan_hash:raise ValueError('Development plan changed')
        method=freeze_choice(report,tasks)
        frozen=dict(method=method,config=plan['configs'][method],plan_sha256=plan_hash,
                    development_sha256=sha256(root/'development/report.json'),reviewed=True)
        if (root/'frozen.json').exists() and json.loads((root/'frozen.json').read_text())!=frozen:
            raise ValueError('Already frozen. Do not change method after validation.')
        write_json(root/'frozen.json',frozen);print('Frozen:',method);return
    frozen=None
    if a.stage=='validation':
        frozen=json.loads((root/'frozen.json').read_text())
        dev=json.loads((root/'development/report.json').read_text())
        if (not frozen['reviewed'] or frozen['plan_sha256']!=plan_hash or
            frozen['development_sha256']!=sha256(root/'development/report.json') or
            frozen['method']!=freeze_choice(dev,tasks) or frozen['config']!=plan['configs'][frozen['method']]):
            raise ValueError('Frozen method/development record changed')
    samples=copy.deepcopy(plan['samples']['development'])
    if a.stage=='validation':
        samples=[]
        for item in plan['samples']['validation_demos']:
            task,demo=item.split('/')
            with h5py.File(Path(a.dataset_dir)/f'{task}_demo.hdf5') as f:
                frames=stage_frames(len(f['data/'+demo+'/actions']))
            samples.extend(dict(id=f'{task}/{demo}/{frame}',task=task,demo=demo,frame=frame) for frame in frames)
    out=root/a.stage;out.mkdir(exist_ok=True)
    manifest=dict(plan_sha256=plan_hash,frozen_sha256=sha256(root/'frozen.json') if frozen else None,
                  sample_ids=[s['id'] for s in samples])
    report=json.loads((out/'report.json').read_text()) if (out/'report.json').exists() else dict(
        stage=a.stage,completed=False,manifest=manifest,samples=[],rows=[],summary={})
    if plan.get('candidate_methods'):report['candidate_methods']=plan['candidate_methods']
    if report['manifest']!=manifest:raise ValueError('Report resume provenance mismatch')
    if report['completed']:print('Already complete:',out/'review.html');return
    publish_report(out,report)
    if a.ranking_from and a.stage=='development':
        run_reused_development(a,plan,report,samples,out,plan_hash);return
    started=time.monotonic();deadline=started+a.max_hours*3600;done={s['id'] for s in report['samples']}
    pending=[s for s in samples if s['id'] not in done][:a.max_samples]
    # All models are frozen. Reuse one base forward for legacy and same-pool comparisons.
    base=model_from_metadata(plan['models'][BASE],a.device)
    tiny=None if a.ranking_from else model_from_metadata(plan['models'][TINY],a.device)
    old_scorer=CropScorer(plan['old_selector'],a.device)
    new_scorer=copy.copy(old_scorer);new_scorer.config=dict(old_scorer.config,text_template='{}');new_scorer.text_cache={}
    sam=BoxPromptedSAM(a.sam_checkpoint,'vit_b',a.device)
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import SegmentationRenderEnv
    suite=benchmark.get_benchmark_dict()['libero_object']();specs={suite.get_task(i).name:suite.get_task(i) for i in range(suite.n_tasks)}
    env=None;env_task=None
    try:
        for sample in pending:
            if time.monotonic()>=deadline:break
            folder=out/sample['id'];folder.mkdir(parents=True,exist_ok=True)
            observation=folder/'reference.npz';observation_meta=folder/'reference.json'
            if observation.exists() and observation_meta.exists():
                meta=json.loads(observation_meta.read_text())
                if meta['plan_sha256']!=plan_hash or meta['sha256']!=sha256(observation):raise ValueError('Observation intermediate changed')
                with np.load(observation) as d:rgb,reference=d['rgb'],d['masks']
                mae=meta['image_mae_0_255']
            else:
                if env_task!=sample['task']:
                    if env:env.close()
                    spec=specs[sample['task']]
                    env=SegmentationRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/spec.problem_folder/spec.bddl_file),camera_heights=128,camera_widths=128)
                    env.seed(plan['seed']);env_task=sample['task']
                rgb,reference,mae=sample_reference(sample,a.dataset_dir,env)
                with (folder/'reference.partial').open('wb') as f:np.savez_compressed(f,rgb=rgb,masks=reference)
                (folder/'reference.partial').replace(observation)
                write_json(observation_meta,dict(plan_sha256=plan_hash,sha256=sha256(observation),image_mae_0_255=mae))
            prompt=plan['prompts'][sample['task']];intermediate=folder/'proposals.json'
            def infer(detector,queries,threshold,count):
                predictions,pools=detector.predict_batch([rgb],queries,return_candidates=True,candidate_threshold=threshold,max_candidates=count)
                return dict(boxes=predictions[0][0].tolist(),scores=predictions[0][1].tolist(),pool=pools[0])
            contract=signature(dict(plan=plan_hash,rgb=hashlib.sha256(rgb.tobytes()).hexdigest(),prompts=prompt))
            cache=json.loads(intermediate.read_text()) if intermediate.exists() else dict(contract=contract)
            if cache['contract']!=contract:raise ValueError('Proposal intermediate mismatch')
            inference_jobs=[('base',base,prompt,.02,40)]
            if tiny is not None:inference_jobs.append(('tiny',tiny,prompt,.05,10))
            needs_expanded=a.stage=='development' or frozen['config']['expanded']
            if needs_expanded:
                inference_jobs.append(('extra',base,[plan['configs']['square_expanded_pool']['descriptions'][prompt[0]],'packaged food'],.02,40))
            for key,model,queries,threshold,count in inference_jobs:
                if key not in cache:cache[key]=infer(model,queries,threshold,count);write_json(intermediate,cache)
            baseline=(np.array(cache['base']['boxes'],np.float32),np.array(cache['base']['scores'],np.float32))
            original=[[r for r in channel if r['score']>.05][:10] for channel in cache['base']['pool']]
            config=plan['configs']['square_expanded_pool']
            expanded=[merge_proposals([(prompt[0],cache['base']['pool'][0]),
                (config['descriptions'][prompt[0]],cache['extra']['pool'][0]),('packaged food',cache['extra']['pool'][1])],
                config['dedup_iou'],config['pool_limit']),cache['base']['pool'][1]] if needs_expanded else original
            old=SavedScorer(old_scorer,folder/'old_clip.json',contract)
            new=SavedScorer(new_scorer,folder/'square_clip.json',contract)
            legacy,details=select_candidates(rgb,prompt,baseline,original,plan['old_selector'],old)
            predictions=[('clip_candidate',legacy[0],original,details)]
            if not a.ranking_from:
                predictions[:0]=[('tiny_highest_score',np.array(cache['tiny']['boxes']),cache['tiny']['pool'],None),
                                  ('base_highest_score',baseline[0],original,None)]
            methods=(['square_expanded_pool'] if a.ranking_from else list(VARIANTS) if a.stage=='development' else [frozen['method']])
            for method in methods:
                cfg=plan['configs'][method];pool=expanded if cfg['expanded'] else original
                prediction,details=select_refined(rgb,prompt,baseline,pool,cfg,new)
                predictions.append((method,prediction[0],pool,details))
            # Reference labels enter only this explicitly named diagnostic and scoring below.
            oracle=np.array([mask_box(m) if m.sum()>=8 else [0]*4 for m in reference],np.float32)
            predictions.append(('oracle_box_sam',oracle,expanded,None))
            if a.ranking_from:
                cfg=dict(plan['configs'][MASK_SELECTION],prompts=prompt)
                prediction,details,selected,control_masks=masked_predictions(sam,new_scorer,rgb,baseline,expanded,cfg,folder,contract,predictions)
                predictions.append((MASK_SELECTION,prediction[0],expanded,details))
                masks=[(m,None,None) for m in control_masks]+[(selected,None,None)]
            else:masks=sam.predict_many(rgb,[x[1] for x in predictions])
            rows=[]
            save_overlay(rgb,reference,oracle,folder/'reference.png')
            for (method,boxes,pool,details),(segmentation,_,_) in zip(predictions,masks):
                path=folder/(method+'.png');save_overlay(rgb,segmentation,boxes,path)
                rows.append(dict(sample,method=method,metrics=score_prediction(boxes,segmentation,reference,pool),
                    boxes=boxes.tolist(),selection_details=details,candidates=pool,overlay=str(path.relative_to(out))))
            report['samples'].append(dict(sample,image_mae_0_255=mae));report['rows'].extend(rows)
            publish_report(out,report);print(f"Saved {len(report['samples'])}/{len(samples)} frames: {sample['id']}",flush=True)
    finally:
        if env:env.close()
    report['completed']=len(report['samples'])==len(samples)
    report['comparison']=metrics(report['rows'])
    report['gates']={m:gate_for(report,m,tasks) for m in (VARIANTS if a.stage=='development' else [frozen['method']])}
    if a.stage=='validation':report['gate']=report['gates'][frozen['method']]
    publish_report(out,report)
    print(json.dumps(dict(completed=report['completed'],gates=report['gates']),indent=2))
    if not report['completed']:print('Session limit: rerun this same stage to resume.')
    elif a.stage=='validation':print('STOP: inspect report and videos/overlays. This notebook never starts caching or policy training.')
    print('Review:',out/'review.html')


if __name__=='__main__':main()
