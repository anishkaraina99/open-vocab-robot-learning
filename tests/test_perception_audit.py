import json
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
import h5py
import numpy as np
import pytest
import torch
from src.perception.quality import (initial_cache_quality, require_distinct_initial_masks,
                                    reference_masks, mask_iou, box_iou)
from src.perception.grounding_dino import GroundingDINO
from scripts.libero import audit_sam_perception as audit


def test_reference_labels_use_actual_ids_and_rotate():
    ids=np.zeros((4,4,1),np.int32);ids[0,0]=17;ids[1,0]=4
    m=reference_masks({'agentview_segmentation_instance':ids},{'soup_1':17,'basket_1':4},'soup_1')
    assert m[0,3,3] and m[1,2,3] and m.sum()==2
    assert mask_iou(m[0],m[0])==1
    assert mask_iou(m[0],m[1])==0
    assert mask_iou(m[0],np.zeros_like(m[0])) is None
    with pytest.raises(ValueError,match='distinct'):
        reference_masks({'agentview_segmentation_instance':ids},{'soup_1':4,'basket_1':4},'soup_1')


def test_reference_scores_never_select_oracle_candidate():
    ref=np.zeros((2,8,8),bool);ref[0,:3,:3]=1;ref[1,5:,5:]=1
    masks=np.stack([ref[1],ref[1]])
    rows=audit.score_prediction([[5,5,8,8],[5,5,8,8]],masks,ref,
        [[{'box':[5,5,8,8]},{'box':[0,0,3,3]}],[{'box':[5,5,8,8]}]])
    assert rows[0]['selected_mask_iou']==0 and rows[0]['selected_box_iou']==0
    assert rows[0]['best_proposal_rank']==2 and rows[0]['best_proposal_box_iou']==1
    assert rows[1]['selected_mask_iou']==1


def test_initial_quality_uses_training_initials_only(tmp_path):
    with h5py.File(tmp_path/'task.hdf5','w') as f:
        for name in ['train','heldout']:
            g=f.create_group('data/'+name);g['masks_complete']=[True,True]
            masks=np.ones((2,2,4,4),np.uint8)
            if name=='train':masks[0,1]=0
            g['masks']=masks
    report=initial_cache_quality(tmp_path,['task/train'])
    require_distinct_initial_masks(report)
    assert report['demos']==1 and report['duplicate_nonempty']==0
    with pytest.raises(ValueError,match='quality check failed'):
        require_distinct_initial_masks(initial_cache_quality(tmp_path,['task/heldout']))


def test_candidate_inspection_preserves_original_selection():
    class Inputs(dict):
        def to(self,device):return self
        @property
        def input_ids(self):return self['input_ids']
    class Processor:
        def __call__(self,**kwargs):return Inputs(input_ids=torch.ones((2,2),dtype=torch.long))
        def post_process_grounded_object_detection(self,outputs,input_ids,box_threshold,**kwargs):
            rows=[]
            for c in range(2):
                scores=torch.tensor([.7,.2]); boxes=torch.tensor([[1.,1.,4.,4.],[5.,5.,7.,7.]])
                keep=scores>box_threshold
                rows.append(dict(scores=scores[keep],boxes=boxes[keep],labels=['soup']*int(keep.sum())))
            return rows
    m=GroundingDINO.__new__(GroundingDINO)
    m.device='cpu';m.box_threshold=.3;m.text_threshold=.25;m.processor=Processor();m.model=lambda **kw:None
    images=[np.zeros((8,8,3),np.uint8)]
    original=m.predict_batch(images,['soup','basket'])
    selected,candidates=m.predict_batch(images,['soup','basket'],return_candidates=True)
    for x,y in zip(original[0],selected[0]):np.testing.assert_array_equal(x,y)
    assert candidates[0][0][1]['above_production_threshold'] is False
    assert m.predict_batch([],['soup','basket'],return_candidates=True)==([],[])


@pytest.mark.parametrize('candidate_fails',[False,True])
def test_audit_cli_saves_scored_reference_report_without_training(tmp_path,monkeypatch,candidate_fails):
    task='pick_up_the_soup_and_place_it_in_the_basket'
    source=tmp_path/'dataset';source.mkdir();cache=tmp_path/'cache';cache.mkdir()
    with h5py.File(source/f'{task}_demo.hdf5','w') as f:
        d=f.create_group('data/demo_0');d['actions']=np.zeros((2,7));d['states']=np.zeros((2,5))
        d['obs/agentview_rgb']=np.zeros((2,128,128,3),np.uint8)
    masks=np.zeros((2,128,128),np.uint8);masks[0,10:20,10:20]=1;masks[1,30:40,30:40]=1
    boxes=np.array([[10,10,20,20],[30,30,40,40]],np.float32)
    with h5py.File(cache/f'{task}.hdf5','w') as f:
        g=f.create_group('data/demo_0');g['masks_complete']=[True,True];g['masks']=np.stack([masks,masks]);g['boxes']=np.stack([boxes,boxes])
    split={'train':[task+'/demo_0']};splits=tmp_path/'split.json';splits.write_text(json.dumps(split))
    sam=tmp_path/'sam.pth';sam.write_bytes(b'test')
    config=dict(model_id='current',box_threshold=.3,text_threshold=.25)
    checkpoint=tmp_path/'policy.pt'
    torch.save(dict(splits=split,perception_metadata={task:dict(detector=config,sam=dict(model='vit_b',checkpoint_sha256=audit.sha256(sam)),prompts=['soup','basket'])}),checkpoint)
    class Detector:
        def __init__(self,model_id,*args):
            if candidate_fails and model_id=='candidate':raise RuntimeError('simulated model failure')
            self.metadata=dict(config,model_id=model_id)
        def predict_batch(self,*args,**kwargs):
            return [(boxes,np.ones(2))],[[[dict(box=b.tolist(),score=1.,label='object',above_production_threshold=True)] for b in boxes]]
    class SAM:
        def __init__(self,*args):pass
        def __call__(self,*args):return masks,np.ones(2),np.ones(2,bool)
    class Env:
        def __init__(self,**kwargs):
            self.instance_to_id={'soup_1':3,'basket_1':7}
            self.env=SimpleNamespace(parsed_problem={'goal_state':[('in','soup_1','basket_1_contain_region')]})
        def seed(self,*args):pass
        def reset(self):pass
        def get_sim_state(self):return np.zeros(5)
        def set_init_state(self,state):
            ids=masks[0]*3+masks[1]*7
            return dict(agentview_image=np.zeros((128,128,3),np.uint8),agentview_segmentation_instance=np.rot90(ids,2)[...,None])
        def close(self):pass
    root=ModuleType('libero');lib=ModuleType('libero.libero');envs=ModuleType('libero.libero.envs')
    spec=SimpleNamespace(name=task,problem_folder='libero_object',bddl_file='task.bddl')
    lib.benchmark=SimpleNamespace(get_benchmark_dict=lambda:{'libero_object':lambda:SimpleNamespace(n_tasks=1,get_task=lambda i:spec)})
    lib.get_libero_path=lambda name:str(tmp_path)
    envs.SegmentationRenderEnv=Env
    for name,module in [('libero',root),('libero.libero',lib),('libero.libero.envs',envs)]:monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr(audit,'GroundingDINO',Detector);monkeypatch.setattr(audit,'BoxPromptedSAM',SAM)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['audit','--checkpoint',str(checkpoint),'--cache-dir',str(cache),'--dataset-dir',str(source),
        '--splits',str(splits),'--sam-checkpoint',str(sam),'--output-dir',str(out),'--device','cpu','--demos','demo_0','--candidate-model','candidate'])
    if candidate_fails:
        with pytest.raises(RuntimeError,match='Audit incomplete'):audit.main()
    else:audit.main()
    report=json.loads((out/'audit.json').read_text())
    assert report['completed'] is (not candidate_fails)
    assert report['summary']['current'][task]['target_mask_mean_iou']==1
    assert len(report['predictions'])==(2 if candidate_fails else 4)
    assert (out/'review.html').is_file()
    assert len(list(cache.iterdir()))==1  # No regenerated training caches.
    assert not (out/'final.pt').exists()


def test_missing_simulator_fails_before_creating_output(tmp_path, monkeypatch):
    def missing(name):
        raise audit.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(audit.importlib.metadata, 'version', missing)
    out = tmp_path / 'audit'
    monkeypatch.setattr(sys, 'argv', ['audit', '--checkpoint', 'not-loaded.pt',
                                    '--cache-dir', 'not-read', '--output-dir', str(out)])
    with pytest.raises(RuntimeError, match='Install the simulator'):
        audit.main()
    assert not out.exists()
