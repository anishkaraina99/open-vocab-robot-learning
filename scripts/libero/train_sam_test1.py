"""Fixed-budget, all-demo SAM diagnostic. No validation or best-checkpoint selection."""
import argparse
import json
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from scripts.libero.run_grounded import run_epoch, selected_state_statistics, validate_perception_metadata
from scripts.libero.encode_text_embeddings import encode_instructions
from scripts.libero.ood_rollout_protocol import write_json
from src.policies.grounded_libero_dataset import GroundedLIBERODataset
from src.policies.grounded_lc_model import make_policy
from src.policies.libero_images import IMAGE_TRANSFORM
from src.perception.quality import initial_cache_quality, require_distinct_initial_masks


def validate_split(split):
    from collections import Counter
    counts=Counter(x.split('/')[0] for x in split['train'])
    heldout={f'pick_up_the_{x}_and_place_it_in_the_basket' for x in ('salad_dressing','tomato_sauce')}
    scene='pick_up_the_alphabet_soup_and_place_it_in_the_basket'
    if len(counts)!=8 or set(counts)&heldout or set(counts.values())!={50} or len(set(split['train']))!=400:
        raise ValueError('test_1 requires all 50 distinct demos for each of eight non-held-out tasks')
    if split.get('val') or split['test'] != [scene+'/demo_1']:
        raise ValueError('Expected no validation and alphabet-soup demo_1 as diagnostic initial state')
    if scene+'/demo_1' not in split['train']:
        raise ValueError('Expected demo_1 among all training demonstrations')


def save_checkpoint(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial')
    torch.save(payload,temporary);temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits',default='configs/ood_experiments/test_1.json')
    p.add_argument('--metadata-splits',default='configs/libero_dataset_splits.json')
    p.add_argument('--dataset-dir',default='data/libero/libero_object')
    p.add_argument('--cache-dir',default='data/libero/grounding_test1')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if min(a.epochs,a.batch_size)<1 or a.lr<=0:p.error('Positive epochs, batch size and learning rate required')
    split=json.loads(Path(a.splits).read_text());validate_split(split)
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    protocol=dict(splits=split,epochs=a.epochs,batch_size=a.batch_size,lr=a.lr,seed=a.seed,
                  policy='masks',image_transform=IMAGE_TRANSFORM,checkpoint_selection='fixed_final_epoch_no_validation')
    latest=out/'last.pt'; old=None
    if latest.exists():
        if not a.resume:raise ValueError('Checkpoint exists. Use --resume or a separate output directory.')
        old=torch.load(latest,map_location='cpu',weights_only=True)
        if old['training_protocol']!=protocol:raise ValueError('Resume protocol differs; preserve this run.')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    device=torch.device(a.device)
    train=GroundedLIBERODataset(a.dataset_dir,a.splits,'train','masks',a.cache_dir)
    quality=initial_cache_quality(a.cache_dir,train.demos)
    write_json(out/'perception_quality.json',quality)
    # Completed checkpoints remain usable; prevent another training run with known
    # target/destination collisions in its selected initial observations.
    if old is None or old['epoch'] < a.epochs:
        require_distinct_initial_masks(quality)
    # Read metadata/completion flags, not test action errors. Needed for held-out target prompts.
    meta_data=GroundedLIBERODataset(a.dataset_dir,a.metadata_splits,'test','masks',a.cache_dir)
    metadata=dict(meta_data.cache_metadata);meta_data.close()
    validate_perception_metadata(train.cache_metadata,metadata,'masks')
    if old:validate_perception_metadata(metadata,old['perception_metadata'],'masks')
    tasks=sorted(metadata)
    if old:embeddings=old['language_embeddings']
    else:embeddings=dict(zip(tasks,encode_instructions([GroundedLIBERODataset._get_instruction(t) for t in tasks],device).cpu()))
    sample=train[0];train.close()
    dimensions=dict(robot_state_dim=sample['robot_state'].numel(),action_dim=sample['action'].numel(),language_dim=512)
    model=make_policy('masks',pretrained=old is None,**dimensions).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    generator=torch.Generator().manual_seed(a.seed)
    history=[];start=0
    if old:
        model.load_state_dict(old['model_state_dict']);optimizer.load_state_dict(old['optimizer_state_dict'])
        history=old['history'];start=old['epoch']
        generator.set_state(old['shuffle_rng']);torch.set_rng_state(old['torch_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(old['cuda_rng'])
    else:
        mean,std=selected_state_statistics(train);model.set_state_normalization(mean,std)
    config=dict(protocol,tasks=tasks,train_samples=len(train),normalization='all_selected_training_demos_only')
    write_json(out/'config.json',config)
    write_json(out/'selected_demos.json',dict(train=train.demos,validation=[],diagnostic_initial_states=split['test']))
    loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=0,generator=generator)
    for epoch in range(start,a.epochs):
        metrics=run_epoch(model,loader,embeddings,'masks',device,optimizer)
        history.append(dict(epoch=epoch+1,train=metrics))
        payload=dict(model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
            language_embeddings=embeddings,config=config,dimensions=dimensions,splits=split,
            perception_metadata=metadata,selected_training_demos=train.demos,epoch=epoch+1,
            training_protocol=protocol,history=history,shuffle_rng=generator.get_state(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        save_checkpoint(latest,payload)
        write_json(out/'history.json',history)
        print(f'Epoch {epoch+1}/{a.epochs}: train MSE={metrics["mse"]:.6f}; saved {latest}',flush=True)
    train.close()
    if latest.exists():
        # A final checkpoint is published only once the fixed budget is complete.
        payload=torch.load(latest,map_location='cpu',weights_only=True)
        if payload['epoch']==a.epochs:
            save_checkpoint(out/'final.pt',payload)
            print(f'FINAL checkpoint: {out / "final.pt"}. No validation was used.',flush=True)


if __name__=='__main__':main()
