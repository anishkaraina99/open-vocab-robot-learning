"""Frozen Grounding DINO with separate target/destination text queries."""
import numpy as np
import torch
from PIL import Image


class GroundingDINO:
    def __init__(self, model_id='IDEA-Research/grounding-dino-tiny', device='cpu',
                 box_threshold=.3, text_threshold=.25, *, revision=None):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        kwargs = {"revision": revision} if revision else {}
        self.processor = AutoProcessor.from_pretrained(model_id, **kwargs)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, disable_custom_kernels=True, **kwargs).to(device).eval().requires_grad_(False)
        self.device = device
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.metadata = {'model_id': model_id, 'revision': self.model.config._commit_hash,
                         'box_threshold': box_threshold, 'text_threshold': text_threshold,
                         'selection': 'highest_score_per_separate_query', 'channels': ['target', 'destination']}

    @torch.inference_mode()
    def __call__(self, image, prompts):
        return self.predict_batch([image], prompts)[0]

    @torch.inference_mode()
    def predict_batch(self, images, prompts, *, return_candidates=False,
                      candidate_threshold=.05, max_candidates=10):
        """Batch frames while retaining the original two separate text queries."""
        if len(prompts) != 2:
            raise ValueError('Expected target and destination prompts')
        if not images:
            return ([], []) if return_candidates else []
        if return_candidates and (not 0 <= candidate_threshold <= self.box_threshold or max_candidates < 1):
            raise ValueError('Candidate threshold must be between zero and box threshold; count must be positive')
        texts = [prompt.strip().lower().rstrip('.') + '.' for prompt in prompts]
        pil_images, sizes = [], []
        for image in images:
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError('Expected uint8 HWC RGB image')
            pil_images.extend([Image.fromarray(image)] * 2)
            sizes.extend([image.shape[:2]] * 2)
        inputs = self.processor(images=pil_images, text=texts * len(images),
                                padding=True, return_tensors='pt').to(self.device)
        outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=self.box_threshold,
            text_threshold=self.text_threshold, target_sizes=sizes)
        candidate_results = None
        if return_candidates:
            # Inspect weaker proposals without changing the production threshold or selection.
            candidate_results = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=candidate_threshold,
                text_threshold=self.text_threshold, target_sizes=sizes)
        predictions, candidates = [], []
        for i, image in enumerate(images):
            h, w = image.shape[:2]
            boxes, scores = np.zeros((2, 4), np.float32), np.zeros(2, np.float32)
            for channel, result in enumerate(results[2*i:2*i+2]):
                if len(result['scores']):
                    index = int(result['scores'].argmax())
                    box = result['boxes'][index].cpu().numpy()
                    box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
                    box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
                    if box[2] > box[0] and box[3] > box[1]:
                        boxes[channel], scores[channel] = box, float(result['scores'][index])
            predictions.append((boxes, scores))
            if return_candidates:
                channels = []
                for result in candidate_results[2*i:2*i+2]:
                    rows = []
                    for index in result['scores'].argsort(descending=True)[:max_candidates].tolist():
                        box = result['boxes'][index].detach().cpu().numpy().copy()
                        box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
                        box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
                        if box[2] <= box[0] or box[3] <= box[1]:
                            continue
                        score = float(result['scores'][index])
                        rows.append(dict(box=box.tolist(), score=score,
                            label=str(result['labels'][index]),
                            above_production_threshold=score > self.box_threshold))
                    channels.append(rows)
                candidates.append(channels)
        return (predictions, candidates) if return_candidates else predictions


def box_features(boxes, height, width):
    from .sam import validate_boxes
    boxes, present = validate_boxes(boxes, height, width)
    normalized = boxes / np.array([width, height, width, height], np.float32)
    return np.concatenate([normalized, present[:, None]], axis=1).astype(np.float32).reshape(10)
