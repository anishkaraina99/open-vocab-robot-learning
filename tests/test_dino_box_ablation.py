"""Mechanics of a matched negative/control experiment, not claims of GPU quality."""
import json
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import h5py
import numpy as np
import pytest
import torch
from scripts.libero import dino_box_ablation as ablation
from scripts.libero import train_sam_test1 as training
from scripts.libero.cache_grounding import cache_task
from scripts.libero.cache_batches import publish
from scripts.libero.ood_rollout_protocol import write_json
from src.perception.mask_cache import sha256
from src.policies.grounded_lc_model import make_policy
from src.policies.libero_images import IMAGE_TRANSFORM


class Detector:
    metadata=dict(model_id='test-dino',revision='fixed',box_threshold=.3,text_threshold=.25,
                  selection='highest_score_per_separate_query',channels=['target','destination'])
    def __call__(self,image,prompts):
        return np.array([[2,3,10,12],[30,30,45,45]],np.float32),np.array([.9,.8],np.float32)


@pytest.fixture
def setup(tmp_path,monkeypatch):
    torch.set_num_threads(2)
    # Tiny synthetic fixture for mechanics. The actual 400-demo protocol has its own test.
    monkeypatch.setattr(ablation,'validate_split',lambda x:None)
    monkeypatch.setattr(training,'validate_split',lambda x:None)
    task='pick_up_the_alphabet_soup_and_place_it_in_the_basket'
    source=tmp_path/f'{task}_demo.hdf5'
    with h5py.File(source,'w') as f:
        g=f.create_group('data/demo_1')
        g['obs/agentview_rgb']=np.full((2,128,128,3),90,np.uint8)
        g['robot_states']=np.zeros((2,9),np.float32);g['actions']=np.zeros((2,7),np.float32)
        g['states']=np.zeros((2,10),np.float32)
    split=dict(train=[task+'/demo_1'],val=[],test=[task+'/demo_1'])
    splits=tmp_path/'splits.json';write_json(splits,split)
    legacy=tmp_path/'legacy';cache=tmp_path/'original.hdf5'
    cache_task(source,cache,['demo_1'],['alphabet soup','basket'],Detector())
    # Simulate an old combined cache with deliberately broken mask completion flags:
    # boxes must remain reusable without ever depending on these masks.
    with h5py.File(cache,'a') as f:
        f.attrs['sam']=json.dumps(dict(model='vit_b',checkpoint_sha256='old-sam'))
        f['data/demo_1/masks_complete']=np.zeros(2,bool)
        f['data/demo_1/masks']=np.ones((2,2,128,128),np.uint8)
        metadata=json.loads(f.attrs['metadata'])
    publish(cache,legacy/task,sha256(source))
    meta={}
    for obj in ('alphabet soup','milk','salad dressing'):
        t=f'pick_up_the_{obj.replace(" ","_")}_and_place_it_in_the_basket'
        meta[t]=dict(metadata,prompts=[obj,'basket'],sam=dict(model='vit_b',checkpoint_sha256='old-sam'))
    model=make_policy('masks',pretrained=False);model.set_state_normalization(np.zeros(9),np.full(9,1e-3))
    protocol=dict(splits=split,epochs=2,batch_size=2,lr=1e-4,seed=42,policy='masks',image_transform=IMAGE_TRANSFORM,
                  checkpoint_selection='fixed_final_epoch_no_validation')
    cp=dict(config=dict(protocol,tasks=sorted(meta)),training_protocol=protocol,splits=split,
        epoch=2,dimensions=dict(robot_state_dim=9,action_dim=7,language_dim=512),
        model_state_dict=model.state_dict(),perception_metadata=meta,selected_training_demos=split['train'],
        language_embeddings={t:torch.ones(512)/np.sqrt(512) for t in meta})
    ref=tmp_path/'reference.pt';training.save_checkpoint(ref,cp)
    out=tmp_path/'experiment';plan=ablation.prepare(ref,splits,tmp_path,out)
    return SimpleNamespace(root=tmp_path,task=task,source=source,splits=splits,legacy=legacy,ref=ref,out=out,
                           plan=plan,cache=tmp_path/'boxes')


def test_verified_box_reuse_and_missing_frames_never_require_sam(setup,monkeypatch):
    s=setup
    monkeypatch.setattr(ablation,'detector_from_metadata',lambda *x:pytest.fail('Completed boxes must not rerun DINO'))
    report=ablation.cache_boxes(s.plan,s.root,s.cache,s.out/'box-backups',s.legacy,1,1,'cpu')
    assert report['complete'] and report['sam_used'] is False
    with h5py.File(s.cache/f'{s.task}.hdf5') as f:
        assert 'sam' not in f.attrs and 'masks' not in f['data/demo_1']
        np.testing.assert_array_equal(f['data/demo_1/boxes'][0],Detector()(None,None)[0])
    # Delete ephemeral local cache; verified own snapshots restore without legacy source.
    (s.cache/f'{s.task}.hdf5').unlink()
    assert ablation.cache_boxes(s.plan,s.root,s.cache,s.out/'box-backups',None,1,1,'cpu')['complete']
    # Missing boxes are filled by DINO only and committed separately.
    local=s.cache/f'{s.task}.hdf5'
    with h5py.File(local,'a') as f:f['data/demo_1/boxes_complete'][1]=False
    publish(local,s.out/'box-backups'/s.task,s.plan['dataset_sha256'][s.task])
    loads=[]
    def load(*args):loads.append(1);return Detector()
    monkeypatch.setattr(ablation,'detector_from_metadata',load)
    assert ablation.cache_boxes(s.plan,s.root,s.cache,s.out/'box-backups',None,1,1,'cpu')['complete']
    assert len(loads)==1


@pytest.mark.parametrize('policy',['boxes','rgb'])
def test_box_and_rgb_training_resume_match_reference_budget(setup,monkeypatch,policy):
    s=setup
    ablation.cache_boxes(s.plan,s.root,s.cache,s.out/'box-backups',s.legacy,1,1,'cpu')
    monkeypatch.setattr(training,'make_policy',lambda representation,pretrained,**dims:make_policy(representation,pretrained=False,**dims))
    monkeypatch.setattr(training,'encode_instructions',lambda *x:pytest.fail('Use identical reference language embeddings'))
    monkeypatch.setattr(training,'require_distinct_initial_masks',lambda *x:pytest.fail('Box/RGB ablation must never inspect masks'))
    def run(out,resume=False):
        monkeypatch.setattr(sys,'argv',['train','--policy',policy,'--ablation-plan',str(s.out/'plan.json'),
            '--reference-checkpoint',str(s.ref),'--splits',str(s.splits),'--cache-dir',str(s.cache),
            '--dataset-dir',str(s.root),'--output-dir',str(out),'--epochs','2','--batch-size','2',
            '--device','cpu']+(['--resume'] if resume else []));training.main()
    whole=s.out/('whole-'+policy);run(whole)
    partial=s.out/('partial-'+policy);original=training.run_epoch;calls=[]
    def interrupted(*args,**kwargs):
        calls.append(1)
        if len(calls)==2:raise RuntimeError('disconnect')
        return original(*args,**kwargs)
    monkeypatch.setattr(training,'run_epoch',interrupted)
    with pytest.raises(RuntimeError,match='disconnect'):run(partial)
    assert (partial/'last.pt').exists() and not (partial/'final.pt').exists()
    monkeypatch.setattr(training,'run_epoch',original);run(partial,True)
    cp=torch.load(partial/'final.pt',weights_only=True);full=torch.load(whole/'final.pt',weights_only=True)
    for key,value in full['model_state_dict'].items():torch.testing.assert_close(value,cp['model_state_dict'][key],rtol=0,atol=0)
    assert cp['config']['policy']==policy and cp['training_protocol']['scope']==ablation.SCOPE
    assert not any('mask_encoder' in k for k in cp['model_state_dict'])
    reference=ablation.load_reference(s.ref)
    ablation.matched_checkpoint(partial/'final.pt',s.plan,s.out/'plan.json',reference)
    assert cp['selected_training_demos']==reference['selected_training_demos']


def test_box_runner_has_no_sam_and_uses_live_boxes(setup,monkeypatch):
    from src.policies import grounded_inference as inference
    s=setup;ref=ablation.load_reference(s.ref);model=make_policy('boxes',pretrained=False)
    cp=dict(ref,config=dict(ref['config'],policy='boxes'),model_state_dict=model.state_dict())
    path=s.out/'box.pt';training.save_checkpoint(path,cp)
    calls=[]
    class LiveDetector(Detector):
        def __call__(self,image,prompts):calls.append((image.copy(),prompts));return super().__call__(image,prompts)
    monkeypatch.setattr(inference,'detector_from_metadata',lambda *x:LiveDetector())
    monkeypatch.setattr(inference,'BoxPromptedSAM',lambda *x:pytest.fail('Box rollout must not construct SAM'))
    runner=inference.GroundedPolicyRunner(path,'cpu')
    action,diagnostics=runner.act(np.zeros((128,128,3),np.uint8),np.zeros(9),s.task)
    assert runner.sam is None and action.shape==(7,) and np.isfinite(action).all()
    assert len(calls)==1 and 'boxes' in diagnostics and 'masks' not in diagnostics


def test_evaluation_resume_uses_same_fresh_state_and_seed(setup,monkeypatch):
    from scripts.libero import evaluate_sam_ood as evaluator
    from src.policies import grounded_inference as inference
    s=setup;ref=ablation.load_reference(s.ref)
    cp=dict(ref,config=dict(ref['config'],policy='boxes'),training_protocol=dict(ref['training_protocol'],
        policy='boxes',ablation_plan_sha256=sha256(s.out/'plan.json')))
    checkpoint=s.out/'box.pt';training.save_checkpoint(checkpoint,cp)
    bddl=s.root/'test.bddl';bddl.write_text('test')
    environments=[];calls=[]
    class Env:
        def __init__(self,**kwargs):self.kwargs=kwargs;self.closed=False;environments.append(self)
        def seed(self,value):self.seed_value=value
        def close(self):self.closed=True
    lib=ModuleType('libero.libero');envs=ModuleType('libero.libero.envs')
    task=SimpleNamespace(name=s.task,problem_folder='',bddl_file='test.bddl')
    lib.benchmark=SimpleNamespace(get_benchmark_dict=lambda:{'libero_object':lambda:SimpleNamespace(n_tasks=1,get_task=lambda i:task)})
    lib.get_libero_path=lambda kind:str(s.root);envs.OffScreenRenderEnv=Env
    for name,module in [('libero',ModuleType('libero')),('libero.libero',lib),('libero.libero.envs',envs)]:monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr(ablation.importlib.metadata,'version',lambda name:'test')
    monkeypatch.setattr(inference,'GroundedPolicyRunner',lambda checkpoint,device,sam:SimpleNamespace(sam=sam))
    def rollout(env,runner,case,dataset,horizon,deadline,video):
        assert runner.sam is None and horizon==400 and env.seed_value==0
        assert env.kwargs['camera_heights']==128 and case['initial_demo']=='demo_1'
        calls.append(case['id'])
        if len(calls)==1:return None
        return dict(case,success=False,steps=400,video=str(video))
    monkeypatch.setattr(evaluator,'rollout',rollout)
    output=s.out/'rollouts'
    args=(s.plan,s.out/'plan.json',s.ref,checkpoint,s.root,output,'cpu',1,3)
    ablation.evaluate(*args)
    assert json.loads((output/'summary.json').read_text())['completed']==0
    ablation.evaluate(*args)
    summary=json.loads((output/'summary.json').read_text());assert summary['completed']==3 and summary['complete']
    assert calls[0]==calls[1] and all(e.closed for e in environments)
    ablation.evaluate(*args);assert len(calls)==4


def test_repair_gate_is_unchanged_and_no_false_approval(setup):
    from scripts.libero.compare_grounded_policies import checked_validation
    s=setup
    write_json(s.out/'report.json',dict(stage='validation',completed=True,summary={'clip_candidate':{}}))
    with pytest.raises(ValueError,match='Grounding validation failed'):checked_validation(s.out)
    assert not (s.out/'frozen.json').exists() and s.plan['grounding_validated'] is False
    bad=ablation.load_reference(s.ref)
    for meta in bad['perception_metadata'].values():meta['detector']['selection']='sam_masked_clip_v3'
    path=s.root/'bad.pt';training.save_checkpoint(path,bad)
    with pytest.raises(ValueError,match='highest-confidence'):ablation.load_reference(path)
