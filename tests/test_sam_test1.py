import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from scripts.libero import train_sam_test1 as training
from scripts.libero.evaluate_sam_test1 import diagnostic_cases
from test_grounded_libero import fixture

ROOT=Path(__file__).resolve().parents[1]


def test_real_test1_split_is_all_demo_diagnostic_not_held_out_state():
    split=json.loads((ROOT/'configs/ood_experiments/test_1.json').read_text())
    training.validate_split(split)
    assert len(split['train'])==400 and not split.get('val')
    assert split['test'][0] in split['train']
    cases=diagnostic_cases()
    assert [c['target_object'] for c in cases]==['alphabet soup','milk','salad dressing']
    assert len({c['initial_demo'] for c in cases})==1
    bad=dict(split,train=split['train'][:-1])
    with pytest.raises(ValueError):training.validate_split(bad)


def test_epoch_resume_preserves_fixed_budget_and_final_checkpoint(fixture,monkeypatch):
    root,task,source,splits,cache=fixture
    torch.set_num_threads(2)
    # Tiny synthetic dataset tests mechanics; actual protocol tested separately above.
    monkeypatch.setattr(training,'validate_split',lambda split:None)
    monkeypatch.setattr(training,'encode_instructions',lambda texts,device:torch.ones(len(texts),512)/np.sqrt(512))
    make=training.make_policy
    monkeypatch.setattr(training,'make_policy',lambda policy,pretrained,**dims:make(policy,pretrained=False,**dims))
    def argv(out,resume=False):
        monkeypatch.setattr(sys,'argv',['train','--splits',str(splits),'--metadata-splits',str(splits),
            '--dataset-dir',str(root),'--cache-dir',str(cache),'--output-dir',str(out),
            '--epochs','2','--batch-size','2','--device','cpu']+(['--resume'] if resume else []))
    uninterrupted=root/'uninterrupted';argv(uninterrupted);training.main()
    interrupted=root/'interrupted'
    epoch=training.run_epoch;calls=0
    def fail_after_one(*args,**kwargs):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('simulated disconnect')
        return epoch(*args,**kwargs)
    monkeypatch.setattr(training,'run_epoch',fail_after_one)
    argv(interrupted)
    with pytest.raises(RuntimeError,match='disconnect'):training.main()
    assert (interrupted/'last.pt').exists() and not (interrupted/'final.pt').exists()
    monkeypatch.setattr(training,'run_epoch',epoch)
    argv(interrupted,True);training.main()
    a=torch.load(uninterrupted/'final.pt',weights_only=True)
    b=torch.load(interrupted/'final.pt',weights_only=True)
    assert b['epoch']==2 and len(b['history'])==2 and 'val_mse' not in b
    assert b['config']['checkpoint_selection']=='fixed_final_epoch_no_validation'
    for key,value in a['model_state_dict'].items():
        torch.testing.assert_close(value,b['model_state_dict'][key],rtol=0,atol=0)
