"""Reference isolation, disjoint selection, frozen provenance, and resumable diagnostics."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import h5py
import numpy as np
import pytest
import torch
from src.perception.candidate_selection import (default_selector, select_candidates,
                                               CandidateGroundingDINO, detector_from_metadata)
from scripts.libero import repair_sam_perception as repair
from scripts.libero.compare_grounded_policies import pilot_split, checked_validation
from src.perception.mask_cache import sha256

ROOT=Path(__file__).resolve().parents[1]


def test_selector_uses_crop_text_scores_not_top_detection_and_preserves_basket():
    rgb=np.zeros((32,32,3),np.uint8)
    baseline=(np.array([[0,0,10,10],[0,0,10,10]],np.float32),np.array([.9,.8],np.float32))
    candidates=[[dict(box=[0,0,10,10],score=.9),dict(box=[15,10,22,20],score=.1),
                 dict(box=[23,10,30,20],score=.8)],[]]
    config=default_selector(['soup','basket','milk'])
    def scorer(crops,labels):
        assert len(crops)==2 and labels[0]=='soup'
        return np.array([[.9,.1,.2],[.6,.1,.8]])
    prediction,details=select_candidates(rgb,['soup','basket'],baseline,candidates,config,scorer)
    np.testing.assert_array_equal(prediction[0][0],[15,10,22,20])
    np.testing.assert_array_equal(prediction[0][1],baseline[0][1])
    assert details[0]['excluded'] and details[1]['selected']
    assert baseline[0][0].tolist()==[0,0,10,10]  # no mutation
    empty,_=select_candidates(rgb,['soup','basket'],baseline,[[candidates[0][0]],[]],config,scorer)
    assert not empty[0][0].any() and empty[1][0]==0


def test_new_validation_and_pilot_samples_respect_shared_partitions():
    split=json.loads((ROOT/'configs/ood_experiments/experiment_5.json').read_text())
    tasks=sorted({x.split('/')[0] for x in split['train']})
    previous=[dict(task=t,demo=d,id=f'{t}/{d}/0') for t in tasks for d in ['demo_1','demo_25']]
    selected=repair.validation_demos(split,previous)
    assert len(selected)==16 and set(selected)<=set(split['train'])
    assert not set(selected)&{f"{s['task']}/{s['demo']}" for s in previous}
    eligible=repair.training_samples(previous,split)
    assert len(eligible)==11  # 22 of the original 32 first/middle frames are eligible.
    pilot=pilot_split(split,previous)
    assert [len(pilot[k]) for k in ('train','val','test')]==[40,8,8]
    for k in pilot:assert set(pilot[k])<=set(split[k])
    assert not set(pilot['test'])&set(pilot['train'])
    assert pilot==pilot_split(split,previous)
    assert repair.stage_frames(100)==[0,25,50,74]


def test_validation_gate_cannot_hide_a_bad_task_or_missing_labels():
    good=dict(frames=8,scorable=8,box_hits=7,mean_mask_iou=.8)
    summary={'clip_candidate':{'a':good,'b':good}}
    assert repair.validation_gate(summary,['a','b'])['eligible_for_pilot']
    summary['clip_candidate']['b']=dict(good,box_hits=0)
    assert not repair.validation_gate(summary,['a','b'])['eligible_for_pilot']
    assert not repair.validation_gate({},['a'])['eligible_for_pilot']


def test_cache_and_live_factory_pin_same_selector(monkeypatch):
    from src.perception import candidate_selection as module
    class Detector:
        def __init__(self,model,device,box,text,revision=None):
            self.box_threshold=box
            self.metadata=dict(model_id=model,revision=revision,box_threshold=box,text_threshold=text,
                               selection='highest_score_per_separate_query',channels=['target','destination'])
        def predict_batch(self,images,prompts,**kwargs):
            assert kwargs['candidate_threshold']==.05
            return [(np.zeros((2,4),np.float32),np.zeros(2,np.float32)) for _ in images],[[[],[]] for _ in images]
    class Scorer:
        def __init__(self,config,device):self.config=copy.deepcopy(config)
    monkeypatch.setattr(module,'GroundingDINO',Detector);monkeypatch.setattr(module,'CropScorer',Scorer)
    meta=dict(Detector('model','cpu',.3,.25,'revision').metadata,selection=module.SELECTION,
              selector=dict(default_selector(['soup','basket']),clip_revision='clip-revision'))
    for _ in range(2):
        runner=detector_from_metadata(meta,'cpu')
        assert runner.metadata==meta
        boxes,_=runner(np.zeros((8,8,3),np.uint8),['soup','basket'])
        assert boxes.shape==(2,4) and not boxes.any()
    with pytest.raises(ValueError,match='Unsupported'):
        detector_from_metadata(dict(meta,selection='oracle'),'cpu')


def test_development_and_validation_cli_resume_without_producing_cache(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    tasks=[f'pick_up_the_object{i}_and_place_it_in_the_basket' for i in range(8)]
    sam_path=tmp_path/'sam.pth';sam_path.write_bytes(b'weights')
    audit_dir=tmp_path/'audit';audit_dir.mkdir()
    dataset=tmp_path/'dataset';dataset.mkdir()
    splits={'train':[f'{t}/demo_{i}' for t in tasks for i in range(4)],'val':[],'test':[]}
    split_path=tmp_path/'split.json';split_path.write_text(json.dumps(splits))
    masks=np.zeros((2,128,128),np.uint8);masks[0,20:30,20:30]=1;masks[1,50:70,50:70]=1
    boxes=np.array([[20,20,30,30],[50,50,70,70]],np.float32)
    wrong=np.stack([boxes[1],boxes[1]])
    proposals=[[dict(box=boxes[1].tolist(),score=.9),dict(box=boxes[0].tolist(),score=.1)],
               [dict(box=boxes[1].tolist(),score=.9)]]
    config=dict(model_id=repair.BASE,revision='base-revision',box_threshold=.3,text_threshold=.25,
                selection='highest_score_per_separate_query',channels=['target','destination'])
    checkpoint=tmp_path/'policy.pt'
    torch.save(dict(perception_metadata={t:dict(prompts=[f'object{i}','basket'],sam=dict(model='vit_b',checkpoint_sha256=sha256(sam_path))) for i,t in enumerate(tasks)}),checkpoint)
    prior=dict(completed=True,checkpoint_sha256=sha256(checkpoint),models={repair.BASE:dict(status='complete',metadata=config)},samples=[],predictions=[])
    for t in tasks:
        sample=dict(task=t,demo='demo_0',frame=0,id=f'{t}/demo_0/0',image_mae_0_255=0)
        prior['samples'].append(sample)
        folder=audit_dir/sample['id'];folder.mkdir(parents=True)
        np.savez_compressed(folder/'reference.npz',rgb=np.zeros((128,128,3),np.uint8),masks=masks)
        for model in (repair.BASE,repair.TINY):
            prior['predictions'].append(dict(sample,model=model,boxes=wrong.tolist(),scores=[.9,.9],candidates=proposals,
                metrics=repair.score_prediction(wrong,np.stack([masks[1],masks[1]]),masks,proposals)))
        with h5py.File(dataset/f'{t}_demo.hdf5','w') as f:
            for i in range(4):
                g=f.create_group(f'data/demo_{i}');g['states']=np.zeros((4,5));g['actions']=np.zeros((4,7));g['obs/agentview_rgb']=np.zeros((4,128,128,3),np.uint8)
    (audit_dir/'audit.json').write_text(json.dumps(prior))
    class Scorer:
        def __init__(self,cfg,device):self.config=dict(cfg,clip_revision='clip-revision')
        def __call__(self,crops,labels):
            scores=np.zeros((len(crops),len(labels)));scores[:,0]=1;return scores
    class SAM:
        def __init__(self,*args):pass
        def __call__(self,rgb,selected):
            result=np.zeros_like(masks)
            for i,box in enumerate(selected):
                x0,y0,x1,y1=np.asarray(box,int);result[i,y0:y1,x0:x1]=1
            return result,np.ones(2),np.ones(2,bool)
    class Detector:
        def predict_batch(self,*args,**kwargs):return [(wrong.copy(),np.array([.9,.9]))],[[list(proposals[0]),list(proposals[1])]]
    monkeypatch.setattr(repair,'CropScorer',Scorer);monkeypatch.setattr(repair,'BoxPromptedSAM',SAM)
    monkeypatch.setattr(repair,'detector_from_metadata',lambda cfg,device:SimpleNamespace(detector=Detector(),scorer=Scorer(cfg['selector'],device)))
    dev=tmp_path/'development'
    def run(stage,out,extra=()):
        monkeypatch.setattr(sys,'argv',['repair','--stage',stage,'--audit-dir',str(audit_dir),'--checkpoint',str(checkpoint),
            '--output-dir',str(out),'--splits',str(split_path),'--dataset-dir',str(dataset),'--sam-checkpoint',str(sam_path),'--device','cpu',*extra])
        repair.main()
    run('development',dev)
    report=json.loads((dev/'report.json').read_text())
    assert report['completed'] and len(report['rows'])==32
    assert report['summary']['oracle_box_sam'][tasks[0]]['mean_mask_iou']==1
    assert report['summary']['clip_candidate'][tasks[0]]['box_hits']==1
    original=(dev/'report.json').read_bytes();run('development',dev)
    assert original==(dev/'report.json').read_bytes()
    # Mock the simulator, retaining real state/label routing and scoring code.
    class Env:
        def __init__(self,bddl_file_name,**kwargs):
            t=Path(bddl_file_name).stem;target=t[len('pick_up_the_'):-len('_and_place_it_in_the_basket')]+'_1'
            self.instance_to_id={target:3,'basket_1':7};self.env=SimpleNamespace(parsed_problem={'goal_state':[('in',target,'basket_1_contain_region')]})
        def seed(self,*args):pass
        def reset(self):pass
        def get_sim_state(self):return np.zeros(5)
        def set_init_state(self,state):return dict(agentview_image=np.zeros((128,128,3),np.uint8),agentview_segmentation_instance=np.rot90(masks[0]*3+masks[1]*7,2)[...,None])
        def close(self):pass
    lib=ModuleType('libero.libero');envs=ModuleType('libero.libero.envs')
    lib.benchmark=SimpleNamespace(get_benchmark_dict=lambda:{'libero_object':lambda:SimpleNamespace(n_tasks=8,get_task=lambda i:SimpleNamespace(name=tasks[i],problem_folder='object',bddl_file=tasks[i]+'.bddl'))})
    lib.get_libero_path=lambda kind:str(tmp_path);envs.SegmentationRenderEnv=Env
    for name,module in [('libero',ModuleType('libero')),('libero.libero',lib),('libero.libero.envs',envs)]:monkeypatch.setitem(sys.modules,name,module)
    val=tmp_path/'validation';run('validation',val,['--development-dir',str(dev)])
    report=checked_validation(val)
    assert len(report['samples'])==64 and report['gate']['eligible_for_pilot']
    assert not {s['demo'] for s in report['samples']}&{'demo_0'}
    assert (val/'review.html').is_file()
    assert not list(tmp_path.rglob('final.pt'))
    # Tampering with selected metadata cannot be silently validated or cached.
    (val/'detector.json').write_text('{}')
    with pytest.raises(ValueError,match='detector changed'):checked_validation(val)
