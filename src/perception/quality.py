"""Perception diagnostics. Simulator masks are reference labels, never policy inputs."""
from pathlib import Path
import h5py
import numpy as np


def mask_iou(prediction, reference):
    a, b = np.asarray(prediction, bool), np.asarray(reference, bool)
    if a.shape != b.shape:
        raise ValueError('Mask shapes differ')
    # An invisible reference is not a correctly grounded object.
    if not b.any():
        return None
    return float((a & b).sum() / (a | b).sum())


def mask_box(mask):
    y, x = np.where(np.asarray(mask, bool))
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if len(x) else None


def box_iou(a, b):
    if a is None or b is None:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:] - a[:2]).prod() + np.maximum(0, b[2:] - b[:2]).prod() - intersection
    return float(intersection / union) if union else 0.


def initial_cache_quality(cache_dir, demos):
    """Check only selected training demos, before objects have been placed in baskets."""
    tasks = {}
    for item in demos:
        task, demo = item.split('/')
        tasks.setdefault(task, []).append(demo)
    rows = []
    for task, names in sorted(tasks.items()):
        with h5py.File(Path(cache_dir) / f'{task}.hdf5', 'r') as f:
            for name in names:
                g = f[f'data/{name}']
                if not g['masks_complete'][0]:
                    raise ValueError(f'Incomplete initial frame: {task}/{name}')
                masks = np.asarray(g['masks'][0], bool)
                rows.append(dict(demo=f'{task}/{name}',
                    duplicate_nonempty=bool(masks[0].any() and np.array_equal(masks[0], masks[1])),
                    missing_target=not bool(masks[0].any()), missing_destination=not bool(masks[1].any())))
    return dict(demos=len(rows), duplicate_nonempty=sum(r['duplicate_nonempty'] for r in rows),
                missing_target=sum(r['missing_target'] for r in rows),
                missing_destination=sum(r['missing_destination'] for r in rows),
                duplicate_examples=[r['demo'] for r in rows if r['duplicate_nonempty']][:20],
                scope='Selected training demonstrations, first frame only; not a detector accuracy metric')


def require_distinct_initial_masks(report):
    if report['duplicate_nonempty']:
        raise ValueError(
            f"Perception quality check failed: {report['duplicate_nonempty']}/{report['demos']} "
            'training initial frames have identical nonempty target and basket masks. '
            'Run audit_sam_perception.py and validate corrected perception before retraining. '
            'Existing checkpoints and caches are preserved.')


def reference_masks(observation, instance_to_id, target):
    """Use LIBERO's public instance-ID mapping; do not infer IDs from colors or ordering."""
    ids = np.asarray(observation['agentview_segmentation_instance'])
    if ids.ndim == 3 and ids.shape[-1] == 1:
        ids = ids[..., 0]
    if ids.ndim != 2:
        raise ValueError('Expected HxW or HxWx1 instance segmentation')
    names = (target, 'basket_1')
    if any(n not in instance_to_id or instance_to_id[n] <= 0 for n in names):
        raise ValueError(f'Missing target/basket instance mapping: {names}')
    if instance_to_id[names[0]] == instance_to_id[names[1]]:
        raise ValueError('Target and basket must have distinct instance IDs')
    return np.stack([np.rot90(ids == instance_to_id[n], 2) for n in names])
