"""Generate reusable DINO boxes and optional SAM masks on stored LIBERO RGB frames."""
import argparse
import json
import sys
import time
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
from src.perception.grounding_dino import GroundingDINO
from src.perception.sam import BoxPromptedSAM, save_overlay
from src.perception.mask_cache import file_identity, sha256
from src.policies.grounded_libero_dataset import select_demos
from src.policies.libero_images import IMAGE_TRANSFORM, policy_image


def cache_task(source_path, output, names, prompts, detector, sam=None,
               sam_info=None, frame_limit=None, preview_dir=None, max_new_frames=None,
               inference_batch_size=1, deadline=None):
    if max_new_frames is not None and max_new_frames < 1:
        raise ValueError('max_new_frames must be positive')
    if inference_batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    processed = 0
    with h5py.File(source_path, 'r') as source:
        shape = list(source[f'data/{names[0]}/obs/agentview_rgb'].shape[1:])
    metadata = {'schema': 1, 'source': file_identity(source_path), 'image_shape': shape,
                'image_transform': IMAGE_TRANSFORM,
                'detector': detector.metadata, 'prompts': prompts,
                'channels': ['target', 'destination']}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir:
        Path(preview_dir).mkdir(parents=True, exist_ok=True)
    counts = {'boxes': 0, 'masks': 0, 'missing_target': 0, 'missing_destination': 0,
              'dino_seconds': 0., 'sam_seconds': 0., 'io_seconds': 0.,
              'inference_batch_size': inference_batch_size}
    with h5py.File(source_path, 'r') as source, h5py.File(output, 'a') as cache:
        encoded = json.dumps(metadata, sort_keys=True)
        if 'metadata' in cache.attrs and cache.attrs['metadata'] != encoded:
            raise ValueError('Perception settings/source changed: use a new cache directory')
        cache.attrs['metadata'] = encoded
        if sam is not None:
            encoded_sam = json.dumps(sam_info, sort_keys=True)
            if 'sam' in cache.attrs and cache.attrs['sam'] != encoded_sam:
                raise ValueError('SAM checkpoint changed: use a new cache directory')
            cache.attrs['sam'] = encoded_sam
        for name in names:
            images = source[f'data/{name}/obs/agentview_rgb']
            n, h, w, _ = images.shape
            group = cache.require_group(f'data/{name}')
            boxes = group.require_dataset('boxes', (n, 2, 4), dtype='f4')
            scores = group.require_dataset('dino_scores', (n, 2), dtype='f4')
            box_done = group.require_dataset('boxes_complete', (n,), dtype='bool')
            if sam is not None:
                masks = group.require_dataset('masks', (n, 2, h, w), dtype='u1', compression='gzip', chunks=(1, 2, h, w))
                mask_scores = group.require_dataset('sam_scores', (n, 2), dtype='f4')
                mask_done = group.require_dataset('masks_complete', (n,), dtype='bool')
            limit = min(n, frame_limit) if frame_limit else n
            complete = box_done[:limit]
            if sam is not None:
                complete = complete & mask_done[:limit]
            pending = np.flatnonzero(~complete).tolist()
            cursor = 0
            while cursor < len(pending):
                if deadline is not None and time.monotonic() >= deadline:
                    return counts
                remaining = max_new_frames - processed if max_new_frames else len(pending)
                if remaining <= 0:
                    return counts
                indices = pending[cursor:cursor + min(inference_batch_size, remaining)]
                tic = time.monotonic()
                batch_images = [policy_image(images[t]) for t in indices]
                batch_boxes = [boxes[t] for t in indices]
                dino_indices = [i for i, t in enumerate(indices) if not box_done[t]]
                sam_indices = [i for i, t in enumerate(indices) if sam is not None and not mask_done[t]]
                counts['io_seconds'] += time.monotonic() - tic
                # No completion flags are changed until all outputs are available.
                # Retrying a smaller microbatch cannot mark failed frames complete.
                oom = False
                try:
                    tic = time.monotonic()
                    dino_images = [batch_images[i] for i in dino_indices]
                    dino_results = (detector.predict_batch(dino_images, prompts)
                                    if dino_images and hasattr(detector, 'predict_batch') else
                                    [detector(image, prompts) for image in dino_images])
                    counts['dino_seconds'] += time.monotonic() - tic
                    for i, (box, confidence) in zip(dino_indices, dino_results):
                        batch_boxes[i] = box
                    tic = time.monotonic()
                    sam_images = [batch_images[i] for i in sam_indices]
                    sam_boxes = [batch_boxes[i] for i in sam_indices]
                    sam_results = (sam.predict_batch(sam_images, sam_boxes)
                                   if sam_images and hasattr(sam, 'predict_batch') else
                                   [sam(image, box) for image, box in zip(sam_images, sam_boxes)])
                    counts['sam_seconds'] += time.monotonic() - tic
                except torch.cuda.OutOfMemoryError:
                    if inference_batch_size == 1:
                        raise
                    oom = True
                if oom:
                    # Leave the exception handler before releasing cached CUDA memory.
                    inference_batch_size = max(1, inference_batch_size // 2)
                    counts['inference_batch_size'] = inference_batch_size
                    torch.cuda.empty_cache()
                    print(f'GPU memory limit: retrying with {inference_batch_size} frame(s) per inference.', flush=True)
                    continue
                tic = time.monotonic()
                for i, (box, confidence) in zip(dino_indices, dino_results):
                    t = indices[i]
                    boxes[t], scores[t] = box, confidence
                for i, (mask, confidence, _) in zip(sam_indices, sam_results):
                    t = indices[i]
                    masks[t], mask_scores[t] = mask, confidence
                cache.flush()
                for i in dino_indices:
                    box_done[indices[i]] = True
                for i in sam_indices:
                    mask_done[indices[i]] = True
                cache.flush()
                counts['boxes'] += len(dino_indices)
                counts['masks'] += len(sam_indices)
                for i, t in enumerate(indices):
                    missing = ~np.any(batch_boxes[i] != 0, axis=1)
                    counts['missing_target'] += int(missing[0])
                    counts['missing_destination'] += int(missing[1])
                    if preview_dir and t < 3:
                        mask = masks[t] if sam is not None else np.zeros((2, h, w), np.uint8)
                        save_overlay(batch_images[i], mask, batch_boxes[i],
                                     Path(preview_dir) / f'{source_path.stem}_{name}_{t}.png')
                counts['io_seconds'] += time.monotonic() - tic
                processed += len(indices)
                cursor += len(indices)
                if processed % 20 < len(indices):
                    print(f'{source_path.stem}/{name}: {processed} new frames in this backup chunk; '
                          f'DINO {counts["dino_seconds"]:.1f}s, SAM {counts["sam_seconds"]:.1f}s', flush=True)
                if max_new_frames is not None and processed >= max_new_frames:
                    return counts
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', default='data/libero/libero_object')
    p.add_argument('--splits', default='configs/libero_dataset_splits.json')
    p.add_argument('--prompts', default='configs/libero_grounding_prompts.json')
    p.add_argument('--cache-dir', default='data/libero/grounding')
    p.add_argument('--representation', choices=['boxes', 'masks'], default='masks')
    p.add_argument('--split', nargs='+', choices=['train', 'val', 'test'], default=['train', 'val', 'test'])
    p.add_argument('--tasks', nargs='+')
    p.add_argument('--train-fraction', type=float, default=1.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--frame-limit', type=int, help='Explicit smoke-test limit per demonstration')
    p.add_argument('--device', default='cpu')
    p.add_argument('--inference-batch-size', type=int, default=1)
    p.add_argument('--dino-model', default='IDEA-Research/grounding-dino-tiny')
    p.add_argument('--box-threshold', type=float, default=.3)
    p.add_argument('--text-threshold', type=float, default=.25)
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--sam-model', default='vit_b')
    p.add_argument('--preview-dir')
    a = p.parse_args()
    if a.frame_limit is not None and a.frame_limit < 1:
        p.error('frame-limit must be positive')
    splits = json.loads(Path(a.splits).read_text())
    prompts = json.loads(Path(a.prompts).read_text())
    by_task = {}
    for split in a.split:
        for item in select_demos(splits, split, a.train_fraction, a.seed, a.tasks):
            task, name = item.split('/'); by_task.setdefault(task, set()).add(name)
    detector = GroundingDINO(a.dino_model, a.device, a.box_threshold, a.text_threshold)
    sam = BoxPromptedSAM(a.sam_checkpoint, a.sam_model, a.device) if a.representation == 'masks' else None
    sam_info = {'model': a.sam_model, 'checkpoint_sha256': sha256(a.sam_checkpoint)} if sam else None
    for task, names in sorted(by_task.items()):
        result = cache_task(Path(a.dataset_dir) / f'{task}_demo.hdf5',
                            Path(a.cache_dir) / f'{task}.hdf5', sorted(names),
                            prompts[task], detector, sam, sam_info, a.frame_limit, a.preview_dir,
                            inference_batch_size=a.inference_batch_size)
        print(task, result, flush=True)


if __name__ == '__main__':
    main()
