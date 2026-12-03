"""Compare serial and batched perception on real frames before a long GPU run."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import torch
from src.perception.grounding_dino import GroundingDINO
from src.perception.sam import BoxPromptedSAM
from src.policies.libero_images import policy_image


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.monotonic()
    output = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return output, time.monotonic() - started


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dataset', default='data/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5')
    p.add_argument('--sam-checkpoint', default='checkpoints/sam/sam_vit_b_01ec64.pth')
    p.add_argument('--output', default='results/perception_benchmark.json')
    a = p.parse_args()
    destination = Path(a.output)
    destination.unlink(missing_ok=True)
    with h5py.File(a.dataset, 'r') as f:
        data = f['data/demo_41/obs/agentview_rgb']
        images = [policy_image(data[i]) for i in (0, min(10, len(data)-1))]
    prompts = ['alphabet soup', 'basket']
    dino = GroundingDINO(device=a.device)
    sam = BoxPromptedSAM(a.sam_checkpoint, device=a.device)
    # Warm up the single-image paths before measuring; downloads are excluded.
    warm_boxes = dino(images[0], prompts)[0]
    sam(images[0], warm_boxes)
    print('Comparing original serial inference with batched inference on two frames...', flush=True)
    serial_boxes, dino_serial = timed(lambda: [dino(image, prompts) for image in images])
    boxes = [result[0] for result in serial_boxes]
    serial_masks, sam_serial = timed(lambda: [sam(image, box) for image, box in zip(images, boxes)])
    batch_size = 2
    try:
        # Warm the multi-frame shapes too so first-use kernel overhead does not
        # bias the choice toward serial inference.
        dino.predict_batch(images, prompts)
        sam.predict_batch(images, boxes)
        batch_boxes, dino_batch = timed(lambda: dino.predict_batch(images, prompts))
        batch_masks, sam_batch = timed(lambda: sam.predict_batch(images, [r[0] for r in batch_boxes]))
    except torch.cuda.OutOfMemoryError:
        batch_size = 1
    if batch_size == 1:
        torch.cuda.empty_cache()
        print('Two-frame inference exceeded GPU memory; using one frame with batched SAM prompts.', flush=True)
        batch_boxes, dino_batch = timed(lambda: [dino(image, prompts) for image in images])
        batch_masks, sam_batch = timed(lambda: [sam.predict_batch([image], [box])[0]
                                               for image, box in zip(images, boxes)])
    max_box_error = max(float(np.max(np.abs(x[0]-y[0]))) for x,y in zip(serial_boxes,batch_boxes))
    max_score_error = max(float(np.max(np.abs(x[1]-y[1]))) for x,y in zip(serial_boxes,batch_boxes))
    ious = []
    for ref, candidate in zip(serial_masks, batch_masks):
        for a_mask, b_mask in zip(ref[0].astype(bool), candidate[0].astype(bool)):
            union = np.count_nonzero(a_mask | b_mask)
            ious.append(float(np.count_nonzero(a_mask & b_mask)/union) if union else 1.)
    # Batched FP32 kernels need not be bitwise identical. Reject material changes.
    if max_box_error > .25 or max_score_error > .002 or min(ious) < .99:
        raise RuntimeError(f'Batched-output check failed: box error={max_box_error}, '
                           f'score error={max_score_error}, min mask IoU={min(ious)}. '
                           'Do not launch the full cache; inspect the outputs first.')
    recommended = batch_size if dino_batch + sam_batch < dino_serial + sam_serial else 1
    report = {'device': a.device, 'torch': torch.__version__, 'frames': len(images),
              'serial_seconds': {'dino': dino_serial, 'sam': sam_serial},
              'batched_seconds': {'dino': dino_batch, 'sam': sam_batch},
              'tested_batch_size': batch_size, 'recommended_inference_batch_size': recommended,
              'max_box_error_pixels': max_box_error, 'max_detection_score_error': max_score_error,
              'min_mask_iou': min(ious), 'output_check_passed': True,
              'note': 'Two-frame smoke benchmark, not a full-run speed guarantee.'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
