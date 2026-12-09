"""Experimental, label-free DINO proposal selection for deployment and caching.

Inputs are RGB, text, and detector proposals only. Simulator masks are never
accepted here. Keep this method experimental until a separate validation passes.
"""
import copy
import numpy as np
import torch
from PIL import Image
from .grounding_dino import GroundingDINO
from .quality import box_iou

SELECTION = 'clip_contrast_crop_v1'


def default_selector(labels):
    return dict(method=SELECTION, clip_model='openai/clip-vit-base-patch32',
                candidate_threshold=.05, max_candidates=10, crop_padding=.1,
                basket_iou_exclusion=.7, labels=sorted(set(labels)),
                text_template='a photo of {}.')


class CropScorer:
    def __init__(self, config, device):
        from transformers import CLIPModel, CLIPProcessor
        self.config = copy.deepcopy(config)
        self.device = device
        kwargs = {'revision': config['clip_revision']} if config.get('clip_revision') else {}
        self.model = CLIPModel.from_pretrained(config['clip_model'], **kwargs).to(device).eval().requires_grad_(False)
        self.config['clip_revision'] = self.model.config._commit_hash
        self.processor = CLIPProcessor.from_pretrained(config['clip_model'], revision=self.config['clip_revision'])
        self.text_cache = {}

    @torch.inference_mode()
    def __call__(self, crops, labels):
        key = tuple(labels)
        if key not in self.text_cache:
            tokens = self.processor(text=[self.config['text_template'].format(x) for x in labels],
                                    padding=True, return_tensors='pt').to(self.device)
            features = self.model.get_text_features(**tokens)
            self.text_cache[key] = torch.nn.functional.normalize(features, dim=-1)
        pixels = self.processor(images=crops, return_tensors='pt').to(self.device)
        features = torch.nn.functional.normalize(self.model.get_image_features(**pixels), dim=-1)
        return (features @ self.text_cache[key].T).cpu().numpy()


def select_candidates(image, prompts, baseline, candidates, config, scorer):
    """Preserve destination; rank eligible target crops by text contrast.

    No minimum CLIP margin is tuned. Return explicit missing target when no
    eligible proposal exists. A positive margin is not a confidence guarantee.
    """
    boxes, scores = (np.array(x, copy=True) for x in baseline)
    boxes[0], scores[0] = 0, 0
    labels = [prompts[0]] + sorted(set(config['labels'] + [prompts[1]]) - {prompts[0]})
    if len(labels) < 2:
        raise ValueError('Contrastive selection requires at least two labels')
    h, w = image.shape[:2]
    crops, eligible, details = [], [], []
    for index, proposal in enumerate(candidates[0]):
        box = np.asarray(proposal['box'], float)
        overlap = box_iou(box, boxes[1]) if boxes[1].any() else 0.
        record = dict(rank=index+1, dino_score=proposal['score'], box=box.tolist(), excluded=False)
        details.append(record)
        if overlap >= config['basket_iou_exclusion']:
            record['excluded'] = True
            continue
        pad = config['crop_padding'] * (box[2:] - box[:2])
        low = np.maximum(np.floor(box[:2]-pad), 0).astype(int)
        high = np.minimum(np.ceil(box[2:]+pad), [w, h]).astype(int)
        if np.any(high <= low):
            record['excluded'] = True
            continue
        crops.append(Image.fromarray(image[low[1]:high[1], low[0]:high[0]]))
        eligible.append(index)
    if crops:
        similarities = np.asarray(scorer(crops, labels))
        if similarities.shape != (len(crops), len(labels)) or not np.isfinite(similarities).all():
            raise ValueError('Invalid crop/text similarities')
        margins = similarities[:, 0] - similarities[:, 1:].max(axis=1)
        winner = eligible[int(np.argmax(margins))]
        boxes[0], scores[0] = candidates[0][winner]['box'], candidates[0][winner]['score']
        for i, index in enumerate(eligible):
            details[index].update(clip_margin=float(margins[i]),
                                  clip_target_similarity=float(similarities[i, 0]), selected=index == winner)
    return (boxes, scores), details


class CandidateGroundingDINO:
    def __init__(self, detector, selector, device='cpu', scorer=None):
        if selector['method'] != SELECTION:
            raise ValueError('Unknown candidate selector')
        if not 0 <= selector['candidate_threshold'] <= detector.box_threshold:
            raise ValueError('Invalid candidate threshold')
        if selector['max_candidates'] < 1 or not 0 <= selector['crop_padding'] <= 1:
            raise ValueError('Invalid candidate/crop settings')
        if not 0 < selector['basket_iou_exclusion'] <= 1:
            raise ValueError('Invalid basket exclusion threshold')
        self.detector = detector
        self.scorer = scorer or CropScorer(selector, device)
        self.selector = copy.deepcopy(self.scorer.config if scorer is None else selector)
        self.metadata = dict(detector.metadata, selection=SELECTION, selector=self.selector)

    def predict_batch(self, images, prompts):
        predictions, candidates = self.detector.predict_batch(
            images, prompts, return_candidates=True,
            candidate_threshold=self.selector['candidate_threshold'], max_candidates=self.selector['max_candidates'])
        return [select_candidates(image, prompts, prediction, proposals, self.selector, self.scorer)[0]
                for image, prediction, proposals in zip(images, predictions, candidates)]

    def __call__(self, image, prompts):
        return self.predict_batch([image], prompts)[0]


def detector_from_metadata(metadata, device):
    """Use the same immutable model/selector in cache creation and live inference."""
    detector = GroundingDINO(metadata['model_id'], device, metadata['box_threshold'],
                             metadata['text_threshold'], revision=metadata.get('revision'))
    if metadata['selection'] == SELECTION:
        detector = CandidateGroundingDINO(detector, metadata['selector'], device)
    elif metadata['selection'] != 'highest_score_per_separate_query':
        raise ValueError('Unsupported detector selection')
    if detector.metadata != metadata:
        raise ValueError('Loaded detector/selector differs from recorded perception metadata')
    return detector
