"""Second-round diagnostics: reference isolation, coordinates, lineage, and resumption."""
import json
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import numpy as np
import pytest
from PIL import Image
from scripts.libero.analyze_grounding_failures import diagnose,analyze
from scripts.libero import refine_sam_grounding as experiment
from src.perception.grounding_refinement import configuration,square_crop,select_refined,merge_proposals,text_groups
from src.perception.sam import BoxPromptedSAM

ROOT=Path(__file__).resolve().parents[1]


def test_square_crop_retains_ends_that_clip_center_crop_would_discard():
    image=np.zeros((60,30,3),np.uint8)
    image[5:10,10:20]=[255,0,0];image[40:45,10:20]=[0,0,255]
    crop=square_crop(image,[10,5,20,45],0,[123,117,104])
    assert crop.size==(40,40)
    pixels=np.array(crop)
    assert (pixels[0,15]==[255,0,0]).all() and (pixels[-1,15]==[0,0,255]).all()
    # Actual library processor, without downloading model weights.
    from transformers import CLIPImageProcessor
    result=CLIPImageProcessor(do_normalize=False,do_rescale=False)(images=crop,return_tensors='np').pixel_values[0]
    assert result.shape==(3,224,224)
    assert result[0,:20].max()>200 and result[2,-20:].max()>200
    assert square_crop(image,[0,0,5,10],.4,[0,0,0]).size[0]==14
    with pytest.raises(ValueError):square_crop(image,[31,0,40,10],0,[0,0,0])


def test_refined_selector_preserves_destination_and_rejects_invalid_boxes():
    image=np.zeros((32,32,3),np.uint8)
    baseline=(np.array([[1,1,8,8],[1,1,8,8]],np.float32),np.array([.9,.8],np.float32))
    candidates=[[dict(box=[1,1,8,8],score=.9),dict(box=[14,10,20,25],score=.15),
                 dict(box=[22,0,32,25],score=.8),dict(box=[-2,0,2,4],score=.9)],[]]
    cfg=configuration(['milk','basket','butter'],'revision')
    def scorer(crops,texts):
        assert len(crops)==4 and all(c.width==c.height for c in crops)
        result=np.zeros((len(crops),len(texts)))
        for i,text in enumerate(texts):
            if 'milk' in text:result[:,i]=[.9,.9,.3,.3]
            if 'robot gripper' in text:result[:,i]=[.1,.1,.95,.95]
        return result
    prediction,details=select_refined(image,['milk','basket'],baseline,candidates,cfg,scorer)
    assert prediction[0][0].tolist()==[14,10,20,25]
    np.testing.assert_array_equal(prediction[0][1],baseline[0][1])
    assert details[0]['exclusion_reason']=='basket_overlap'
    assert details[3]['exclusion_reason']=='invalid_box'
    assert details[2]['competing_label']=='a robot gripper'
    assert baseline[0][0].tolist()==[1,1,8,8]
    empty,_=select_refined(image,['milk','basket'],baseline,[[candidates[0][0]],[]],cfg,scorer)
    assert not empty[0][0].any()


def test_proposal_merge_deduplicates_without_reference_or_coordinate_changes():
    groups=[('milk',[dict(box=[1,2,8,20],score=.6)]),('carton',[dict(box=[1,2,8,20],score=.8),dict(box=[20,2,25,8],score=.2)])]
    merged=merge_proposals(groups)
    assert len(merged)==2 and merged[0]['source']=='carton'
    assert merged[1]['box']==[20,2,25,8]
    assert len(groups[1][1])==2


def test_new_sampling_excludes_all_inspected_trajectories_and_heldout_tasks():
    split=json.loads((ROOT/'configs/ood_experiments/experiment_5.json').read_text())
    tasks=sorted({d.split('/')[0] for d in split['train']})
    dev={'samples':[dict(task=t,demo=d,id=f'{t}/{d}/0',frame=0) for t in tasks for d in ('demo_1','demo_25')]}
    val={'samples':[]}
    for t in tasks:
        available=sorted(d for d in split['train'] if d.startswith(t+'/') and not d.endswith(('/demo_1','/demo_25')))
        for demo in available[:2]:
            val['samples'].extend(dict(task=t,demo=demo.split('/')[1],frame=f,id=f'{demo}/{f}') for f in (0,25,50,75))
    plan=experiment.sample_plan(split,dev,val)
    assert len(plan['development'])==16 and len(plan['validation_demos'])==16
    assert set(plan['validation_demos'])<=set(split['train'])
    assert not set(plan['validation_demos'])&set(plan['previously_inspected_demos'])
    assert plan==experiment.sample_plan(split,dev,val)
    extra={'samples':[dict(task=d.split('/')[0],demo=d.split('/')[1]) for d in plan['validation_demos']]}
    next_plan=experiment.sample_plan(split,dev,val,additional_history=[extra])
    assert not set(next_plan['validation_demos'])&set(plan['validation_demos'])


def metric(iou=0.):
    return dict(selected_box_iou=iou,selected_mask_iou=iou,best_proposal_box_iou=.9,
                proposal_box_ious=[0.,.9],reference_box=[10,10,20,30],reference_pixels=100)


def test_failure_categories_and_unchanged_freeze_gate():
    row=dict(id='task/demo_0/0',task='task',demo='demo_0',frame=0,method='clip_candidate',metrics=[metric(),metric(1)],
             selection_details=[dict(rank=1,excluded=False,selected=True,clip_margin=.2,clip_target_similarity=.3,dino_score=.9),
                                dict(rank=2,excluded=False,selected=False,clip_margin=.1,clip_target_similarity=.2,dino_score=.1)])
    assert diagnose(row)['reason']=='incorrect_crop_ranking'
    row['selection_details'][1]['excluded']=True
    assert diagnose(row)['reason']=='all_correct_proposals_excluded'
    row['metrics'][0]['proposal_box_ious']=[0.,.2]
    assert diagnose(row)['reason']=='no_correct_inspected_proposal'
    report=dict(completed=True,rows=[dict(row,method=m) for m in experiment.VARIANTS])
    with pytest.raises(ValueError,match='No candidate passes'):experiment.freeze_choice(report,['task'])
    report['rows'][1]['metrics']=[metric(.9),metric(1)]
    assert experiment.freeze_choice(report,['task'])=='square_expanded_pool'
    report['completed']=False
    with pytest.raises(ValueError,match='Complete'):experiment.freeze_choice(report,['task'])


def test_intermediate_reuse_and_contract_mismatch(tmp_path):
    calls=[]
    def scorer(crops,labels):calls.append(len(crops));return np.ones((len(crops),len(labels)))
    path=tmp_path/'scores.json';crops=[Image.new('RGB',(8,8),(i,0,0)) for i in range(20)]
    cached=experiment.SavedScorer(scorer,path,'contract')
    assert cached(crops,['milk']).shape==(20,1) and calls==[16,4]
    resumed=experiment.SavedScorer(scorer,path,'contract');resumed(crops,['milk'])
    assert calls==[16,4]
    resumed([crops[0],crops[0],crops[-1]],['milk'])
    assert calls==[16,4]  # Reordered lists and duplicate SAM crops reuse features.
    with pytest.raises(ValueError,match='provenance'):experiment.SavedScorer(scorer,path,'different')


def test_many_sam_prompts_encode_image_once_and_do_not_mix_masks():
    class Predictor:
        def __init__(self):self.calls=0
        def set_image(self,image):self.calls+=1
        def predict(self,box,multimask_output):
            mask=np.zeros((1,16,16),np.uint8);x0,y0,x1,y1=np.asarray(box,int);mask[:,y0:y1,x0:x1]=1
            return mask,np.array([1.]),None
    sam=object.__new__(BoxPromptedSAM);sam.predictor=Predictor()
    boxes=[np.array([[1,1,4,4],[6,6,9,9]]),np.array([[10,10,12,12],[0,0,0,0]])]
    results=sam.predict_many(np.zeros((16,16,3),np.uint8),boxes)
    assert sam.predictor.calls==1
    assert results[0][0][0].sum()==9 and results[1][0][0].sum()==4 and not results[1][0][1].any()


def test_diagnostic_cli_resume_freeze_and_independent_validation(tmp_path,monkeypatch):
    import h5py
    tasks=[f'pick_up_the_object{i}_and_place_it_in_the_basket' for i in range(8)]
    dataset=tmp_path/'dataset';dataset.mkdir();out=tmp_path/'round2';out.mkdir()
    prompts={t:[f'object{i}','basket'] for i,t in enumerate(tasks)}
    cfgs={m:configuration([p for pair in prompts.values() for p in pair],'clip-revision',m!='square_same_pool') for m in experiment.VARIANTS}
    cfgs['square_expanded_confidence']['score_confidence_weight']=.05
    old=dict(cfgs['square_same_pool'],text_template='a photo of {}.',crop_padding=.1,
             labels=[p for pair in prompts.values() for p in pair])
    samples=[dict(id=f'{t}/demo_0/{f}',task=t,demo='demo_0',frame=f) for t in tasks for f in (0,3)]
    sam_checkpoint=tmp_path/'sam.pth';sam_checkpoint.write_bytes(b'fake SAM')
    splits=tmp_path/'splits.json';splits.write_text(json.dumps({'train':[f'{t}/demo_{i}' for t in tasks for i in range(3)]}))
    plan=dict(protocol='grounding_refinement_v2',samples=dict(development=samples,
        validation_demos=[f'{t}/demo_{i}' for t in tasks for i in (1,2)],previously_inspected_demos=[f'{t}/demo_0' for t in tasks]),
        configs=cfgs,old_selector=old,prompts=prompts,models={experiment.BASE:{},experiment.TINY:{}},seed=42)
    for t in tasks:
        with h5py.File(dataset/f'{t}_demo.hdf5','w') as f:
            for i in (1,2):f[f'data/demo_{i}/actions']=np.zeros((4,7))
    plan.update(gates=experiment.GATES,splits_sha256=experiment.sha256(splits),sam_sha256=experiment.sha256(sam_checkpoint),
                dataset_sha256={t:experiment.sha256(dataset/f'{t}_demo.hdf5') for t in tasks})
    (out/'plan.json').write_text(json.dumps(plan))
    monkeypatch.setattr(experiment,'load_or_create_plan',lambda a:plan)
    class Detector:
        def predict_batch(self,images,prompts,**kwargs):
            boxes=np.array([[3,4,9,12],[20,20,28,28]],np.float32)
            pool=[[dict(box=box.tolist(),score=.9,label='object')] for box in boxes]
            return [(boxes,np.array([.9,.9]))],[pool]
    class Scorer:
        def __init__(self,config,device):self.config=config;self.text_cache={}
        def __call__(self,crops,texts):return np.ones((len(crops),len(texts)))
    class SAM:
        def __init__(self,*args):pass
        def predict_many(self,image,alternatives):
            rows=[]
            for boxes in alternatives:
                masks=np.zeros((2,32,32),np.uint8)
                for i,(x0,y0,x1,y1) in enumerate(np.asarray(boxes,int)):masks[i,y0:y1,x0:x1]=1
                rows.append((masks,np.ones(2),np.ones(2,bool)))
            return rows
    calls=[]
    def reference(sample,path,env):
        calls.append(sample['id']);masks=np.zeros((2,32,32),np.uint8);masks[0,4:12,3:9]=1;masks[1,20:28,20:28]=1
        return np.zeros((32,32,3),np.uint8),masks,0.
    detector_loads=[]
    def load_detector(*args):detector_loads.append(1);return Detector()
    monkeypatch.setattr(experiment,'model_from_metadata',load_detector)
    monkeypatch.setattr(experiment,'CropScorer',Scorer);monkeypatch.setattr(experiment,'BoxPromptedSAM',SAM)
    monkeypatch.setattr(experiment,'sample_reference',reference)
    class Env:
        def __init__(self,**kwargs):pass
        def seed(self,*args):pass
        def close(self):pass
    lib=ModuleType('libero.libero');envs=ModuleType('libero.libero.envs')
    lib.benchmark=SimpleNamespace(get_benchmark_dict=lambda:{'libero_object':lambda:SimpleNamespace(n_tasks=8,get_task=lambda i:SimpleNamespace(name=tasks[i],problem_folder='object',bddl_file=tasks[i]+'.bddl'))})
    lib.get_libero_path=lambda kind:str(tmp_path);envs.SegmentationRenderEnv=Env
    for name,module in [('libero',ModuleType('libero')),('libero.libero',lib),('libero.libero.envs',envs)]:monkeypatch.setitem(sys.modules,name,module)
    def run(stage,extra=()):
        monkeypatch.setattr(sys,'argv',['refine','--stage',stage,'--history-dir',str(tmp_path),'--audit-dir',str(tmp_path),
            '--output-dir',str(out),'--dataset-dir',str(dataset),'--device','cpu','--splits',str(splits),
            '--sam-checkpoint',str(sam_checkpoint),*extra]);experiment.main()
    run('development',['--max-samples','1'])
    first=json.loads((out/'development/report.json').read_text())
    assert len(first['samples'])==1 and not first['completed']
    with pytest.raises(ValueError,match='Complete'):run('freeze',['--reviewed'])
    run('development')
    dev=json.loads((out/'development/report.json').read_text())
    assert dev['completed'] and len(dev['samples'])==16 and len(calls)==16
    before=(out/'development/report.json').read_bytes();run('development');assert before==(out/'development/report.json').read_bytes()
    # Focused attempt copies the exact v2 observations, proposals and measured controls.
    refined=tmp_path/'round3';prior_loads=len(detector_loads);prior_references=len(calls)
    monkeypatch.setattr(experiment,'load_or_create_plan',experiment.ranking_plan)
    flags=['--ranking-from',str(out),'--output-dir',str(refined)]
    run('development',flags+['--max-samples','1'])
    with pytest.raises(ValueError,match='Complete'):run('freeze',flags+['--reviewed'])
    run('development',flags)
    dev3=json.loads((refined/'development/report.json').read_text())
    assert dev3['completed'] and dev3['gates']['sam_masked_clip_v3']['eligible_for_pilot']
    assert len(detector_loads)==prior_loads and len(calls)==prior_references
    assert len(dev3['selection_changes']['still_correct'])==16
    old_controls={(r['id'],r['method']):r['metrics'] for r in dev['rows']}
    assert all(r['metrics']==old_controls[r['id'],r['method']] for r in dev3['rows'] if r['method']!='sam_masked_clip_v3')
    saved_dev=(refined/'development/report.json').read_bytes()
    failed=json.loads(saved_dev)
    next(r for r in failed['rows'] if r['method']=='sam_masked_clip_v3')['metrics'][0]['selected_box_iou']=0.
    (refined/'development/report.json').write_text(json.dumps(failed))
    with pytest.raises(ValueError,match='No candidate passes'):run('freeze',flags+['--reviewed'])
    assert not (refined/'frozen.json').exists()
    (refined/'development/report.json').write_bytes(saved_dev)
    run('freeze',flags+['--reviewed']);run('validation',flags+['--max-samples','64'])
    val3=json.loads((refined/'validation/report.json').read_text())
    assert val3['completed'] and val3['gate']['eligible_for_pilot'] and len(val3['samples'])==64
    assert {r['method'] for r in val3['rows']}=={'clip_candidate','square_expanded_pool','sam_masked_clip_v3','oracle_box_sam'}
    assert not ({s['demo'] for s in dev3['samples']} & {s['demo'] for s in val3['samples']})
    assert not list(refined.rglob('*.pt')) and not list(refined.rglob('*.hdf5'))
    monkeypatch.setattr(experiment,'load_or_create_plan',lambda a:plan)
    run('freeze',['--reviewed']);run('validation',['--max-samples','64'])
    val=json.loads((out/'validation/report.json').read_text())
    assert val['completed'] and val['gate']['eligible_for_pilot'] and len(val['samples'])==64
    assert {s['demo'] for s in val['samples']}=={'demo_1','demo_2'}
    assert len(set(r['method'] for r in val['rows'])&set(experiment.VARIANTS))==1
    assert val['comparison']['oracle_box_sam']['all']['target']['mean_mask_iou']==1
    # No cache/checkpoint or automatic pilot launch is part of this workflow.
    assert not list(out.rglob('*.pt')) and not list(out.rglob('*.hdf5'))
    monkeypatch.setattr(experiment,'load_or_create_plan',experiment.ranking_plan)
    with pytest.raises(ValueError,match='already run'):run('plan',flags)


def test_masked_ranking_uses_predicted_foreground_and_preserves_dino_boxes():
    from src.perception.grounding_refinement import masked_configuration,select_masked
    image=np.full((32,32,3),255,np.uint8);image[4:12,14:20]=[255,0,0]
    basket=np.zeros((32,32),np.uint8);basket[20:30,1:10]=1
    masks=np.zeros((4,32,32),np.uint8)
    masks[0,20:24,1:8]=1  # Basket fragment evades box-IoU exclusion but duplicates mask.
    masks[1,4:12,14:20]=1
    masks[2,1:5,25:29]=1
    masks[3,1:2,1:2]=1
    pool=[[dict(box=b,score=.9-i*.1) for i,b in enumerate([[1,20,8,24],[13,3,21,13],[25,1,29,5],[1,1,2,2]])],[]]
    baseline=(np.array([[1,20,8,24],[1,20,10,30]],np.float32),np.array([.9,.8]))
    cfg=masked_configuration(['milk','basket','butter'],'rev')
    def scorer(crops,texts):
        assert len(crops)==2
        pixels=np.array(crops[0]);assert not (pixels==255).all(axis=2).any()
        assert ((pixels==[255,0,0]).all(axis=2)).sum()==48
        result=np.zeros((2,len(texts)))
        for i,text in enumerate(texts):
            if 'milk' in text:result[:,i]=[.8,.2]
            if 'robot gripper' in text:result[:,i]=[.1,.9]
        return result
    result,details,mask=select_masked(image,['milk','basket'],baseline,pool,masks,basket,cfg,scorer)
    assert result[0][0].tolist()==pool[0][1]['box']
    np.testing.assert_array_equal(result[0][1],baseline[0][1])
    np.testing.assert_array_equal(mask,masks[1])
    assert details[0]['exclusion_reason']=='predicted_basket_mask'
    assert details[3]['exclusion_reason']=='empty_or_tiny_mask'
    assert details[2]['competing_label']=='a robot gripper'
    # No eligible predicted masks -> explicit missing target, no reference fallback.
    empty,_,mask=select_masked(image,['milk','basket'],baseline,pool,np.zeros_like(masks),basket,cfg,scorer)
    assert not empty[0][0].any() and not mask.any()


def test_sam_intermediate_resumes_without_inference_and_rejects_corruption(tmp_path):
    from src.perception.grounding_refinement import masked_configuration
    class SAM:
        calls=0
        def predict_many(self,image,alternatives):
            self.calls+=1
            results=[]
            for boxes in alternatives:
                masks=np.zeros((2,16,16),np.uint8)
                for i,(x0,y0,x1,y1) in enumerate(np.asarray(boxes,int)):masks[i,y0:y1,x0:x1]=1
                results.append((masks,None,None))
            return results
    sam=SAM();score_calls=[]
    def scorer(crops,texts):score_calls.append(1);return np.ones((len(crops),len(texts)))
    image=np.zeros((16,16,3),np.uint8)
    baseline=(np.array([[1,1,5,5],[10,10,15,15]]),np.ones(2))
    pool=[[dict(box=[1,1,5,5],score=.3)],[]]
    cfg=dict(masked_configuration(['milk','basket'],'rev'),prompts=['milk','basket'])
    first=experiment.masked_predictions(sam,scorer,image,baseline,pool,cfg,tmp_path,'contract')
    second=experiment.masked_predictions(sam,scorer,image,baseline,pool,cfg,tmp_path,'contract')
    assert sam.calls==1 and len(score_calls)==1
    np.testing.assert_array_equal(first[2],second[2])
    with pytest.raises(ValueError,match='provenance'):
        experiment.masked_predictions(sam,scorer,image,baseline,pool,cfg,tmp_path,'different')
    (tmp_path/'sam_candidates.npz').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='provenance'):
        experiment.masked_predictions(sam,scorer,image,baseline,pool,cfg,tmp_path,'contract')
