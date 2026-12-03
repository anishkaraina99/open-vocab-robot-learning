"""Exercise truly test-only tasks through training, checkpointing and evaluation."""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts.libero.run_grounded import group_test_metrics
from scripts.libero.cache_grounding import cache_task


def test_group_metrics_weight_frames_and_keep_tasks_separate():
    metrics = {'per_task_mse': {'a': 1., 'b': 3., 'unseen': 9.},
               'per_task_samples': {'a': 1, 'b': 3, 'unseen': 2}}
    groups = group_test_metrics(metrics, ['a/demo_0', 'b/demo_0'])
    assert groups['id_demo_holdout']['mse'] == 2.5
    assert groups['id_demo_holdout']['macro_task_mse'] == 2.
    assert groups['task_ood']['mse'] == 9.
    assert groups['task_ood']['samples'] == 2
    assert group_test_metrics(metrics, ['a/d', 'b/d', 'unseen/d'])['task_ood']['mse'] is None


def test_shared_experiment_five_excludes_tasks_without_changing_demo_assignments():
    root = Path(__file__).resolve().parents[1]
    split = json.loads((root / 'configs/ood_experiments/experiment_5.json').read_text())
    original = json.loads((root / 'configs/libero_dataset_splits.json').read_text())
    heldout = {f'pick_up_the_{x}_and_place_it_in_the_basket' for x in ('salad_dressing', 'tomato_sauce')}
    for part, size in [('train', 320), ('val', 40), ('test', 50)]:
        expected = [x for x in original[part] if part == 'test' or x.split('/')[0] not in heldout]
        assert split[part] == expected
        assert len(set(split[part])) == size
    assert not set(split['train']) & set(split['val'])
    assert not (set(split['train']) | set(split['val'])) & set(split['test'])


def test_test_only_task_evaluates_and_changed_cache_is_rejected(tmp_path):
    class Detector:
        metadata = {'model_id': 'fixture', 'box_threshold': .3}
        def __call__(self, image, prompts):
            return np.array([[2, 2, 12, 12], [15, 15, 25, 25]], np.float32), np.ones(2)
    class Segmenter:
        def __call__(self, image, boxes):
            return np.ones((2, 32, 32), np.uint8), np.ones(2), np.ones(2, bool)
    seen = 'pick_up_the_soup_and_place_it_in_the_basket'
    unseen = 'pick_up_the_milk_and_place_it_in_the_basket'
    cache = tmp_path / 'cache'
    for task in (seen, unseen):
        source = tmp_path / f'{task}_demo.hdf5'
        with h5py.File(source, 'w') as f:
            for i in range(3):
                demo = f.create_group(f'data/demo_{i}')
                demo['obs/agentview_rgb'] = np.full((2, 32, 32, 3), 90, np.uint8)
                # Held-out statistics must never influence normalization.
                demo['robot_states'] = np.full((2, 9), 100 if task == unseen else 0, np.float32)
                demo['actions'] = np.zeros((2, 7), np.float32)
        cache_task(source, cache / f'{task}.hdf5', [f'demo_{i}' for i in range(3)],
                   [task, 'basket'], Detector(), Segmenter(), {'checkpoint_sha256': 'fixture'})
    split = {'train': [f'{seen}/demo_0'], 'val': [f'{seen}/demo_1'],
             'test': [f'{seen}/demo_2', f'{unseen}/demo_2']}
    splits = tmp_path / 'splits.json'; splits.write_text(json.dumps(split))
    embeddings = tmp_path / 'embeddings.pt'
    torch.save({t: torch.ones(512) / np.sqrt(512) for t in (seen, unseen)}, embeddings)
    script = Path(__file__).resolve().parents[1] / 'scripts/libero/run_grounded.py'
    base = [sys.executable, str(script), '--dataset-dir', str(tmp_path), '--splits', str(splits),
            '--cache-dir', str(cache), '--batch-size', '2', '--device', 'cpu', '--run-name', 'ood']
    def run(args):
        return subprocess.run(base + args, cwd=tmp_path, capture_output=True, text=True, timeout=120)
    result = run(['--policy', 'masks', '--epochs', '1', '--no-pretrained', '--embeddings', str(embeddings)])
    assert result.returncode == 0, result.stdout + result.stderr
    checkpoint = tmp_path / 'checkpoints/ood/best.pt'
    ckpt = torch.load(checkpoint, weights_only=True)
    assert set(ckpt['perception_metadata']) == {seen, unseen}
    assert ckpt['selected_training_demos'] == split['train']
    stats = [v for k, v in ckpt['model_state_dict'].items() if 'state_mean' in k]
    assert stats and all(torch.count_nonzero(v) == 0 for v in stats)
    result = run(['--mode', 'evaluate', '--checkpoint', str(checkpoint)])
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((tmp_path / 'results/ood/test_results.json').read_text())
    assert metrics['samples'] == 4
    assert metrics['groups']['task_ood']['tasks'] == [unseen]
    assert metrics['groups']['id_demo_holdout']['tasks'] == [seen]
    assert metrics['groups']['task_ood']['samples'] == 2
    with h5py.File(cache / f'{unseen}.hdf5', 'a') as f:
        meta = json.loads(f.attrs['metadata']); meta['prompts'] = ['wrong', 'basket']
        f.attrs['metadata'] = json.dumps(meta)
    result = run(['--mode', 'evaluate', '--checkpoint', str(checkpoint)])
    assert result.returncode != 0 and 'Perception mismatch' in result.stderr
