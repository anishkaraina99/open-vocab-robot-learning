"""Frozen, reference-free grounding hypotheses for the second diagnostic round.

Only RGB, requested text and detector proposals enter prediction. Thresholds and
score weights are hypotheses, not calibrated probabilities or validated fixes.
"""
import copy
import numpy as np
from PIL import Image
from .candidate_selection import CropScorer
from .quality import box_iou

SELECTION = 'square_contrast_v2'
DESCRIPTIONS = {
    'alphabet soup':'a can of alphabet soup', 'bbq sauce':'a bottle of barbecue sauce',
    'butter':'a packaged stick of butter', 'chocolate pudding':'a box of chocolate pudding',
    'cream cheese':'a package of cream cheese', 'ketchup':'a bottle of ketchup',
    'milk':'a carton of milk', 'orange juice':'a carton of orange juice',
    'basket':'a woven basket',
}
DISTRACTORS = ['a robot gripper', 'a robot arm', 'a wooden tabletop', 'several grocery packages together']
MASK_SELECTION = 'sam_masked_clip_v3'


def masked_configuration(labels, clip_revision):
    """One predeclared hypothesis; no reference-derived thresholds or positions."""
    config = configuration(labels, clip_revision, expanded=True)
    config.update(method=MASK_SELECTION, mask_min_pixels=8, mask_basket_coverage=.7,
                  mask_crop_padding=.1, score_area_weight=0.)
    return config


def masked_crop(image, mask, config):
    """Tight predicted-foreground crop on neutral background, preserving aspect."""
    mask = np.asarray(mask, bool)
    if mask.shape != image.shape[:2] or not mask.any():
        raise ValueError('Expected a nonempty predicted mask matching RGB')
    ys, xs = np.nonzero(mask)
    foreground = np.full_like(image, config['square_fill'])
    foreground[mask] = image[mask]
    return square_crop(foreground, [xs.min(), ys.min(), xs.max()+1, ys.max()+1],
                       config['mask_crop_padding'], config['square_fill'])


def select_masked(image, prompts, baseline, candidates, predicted_masks, basket_mask, config, scorer):
    """Rank SAM predictions without simulator masks, poses, or scene membership.

    The caller segments every valid expanded proposal, rather than shortlisting
    with the failed rectangular-crop ranker. Returned boxes remain DINO boxes.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or len(prompts) != 2:
        raise ValueError('Expected uint8 RGB and target/destination text')
    masks = np.asarray(predicted_masks, bool)
    basket = np.asarray(basket_mask, bool)
    h, w = image.shape[:2]
    if masks.shape != (len(candidates[0]), h, w) or basket.shape != (h, w):
        raise ValueError('Predicted SAM masks do not match proposals/RGB')
    boxes, scores = (np.array(x, copy=True) for x in baseline)
    boxes[0] = 0; scores[0] = 0
    crops, eligible, details = [], [], []
    for i, (proposal, mask) in enumerate(zip(candidates[0], masks)):
        box = np.asarray(proposal['box'], float)
        valid = box.shape == (4,) and np.isfinite(box).all() and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
        pixels = int(mask.sum())
        coverage = float((mask & basket).sum() / pixels) if pixels else 0.
        reason = ('invalid_box' if not valid else 'empty_or_tiny_mask' if pixels < config['mask_min_pixels']
                  else 'predicted_basket_mask' if coverage >= config['mask_basket_coverage'] else None)
        details.append(dict(rank=i+1, box=box.tolist(), dino_score=float(proposal['score']),
            source=proposal.get('source','target'), mask_pixels=pixels, basket_mask_coverage=coverage,
            excluded=reason is not None, exclusion_reason=reason, selected=False))
        if reason: continue
        eligible.append(i); crops.append(masked_crop(image, mask, config))
    if not crops: return (boxes, scores), details, np.zeros((h, w), np.uint8)
    names, texts, groups = text_groups(prompts[0], prompts[1], config)
    raw = np.asarray(scorer(crops, texts))
    if raw.shape != (len(crops), len(texts)) or not np.isfinite(raw).all():
        raise ValueError('Invalid masked CLIP scores')
    similarities = np.stack([raw[:, indices].mean(1) for indices in groups], axis=1)
    margins = similarities[:,0] - similarities[:,1:].max(1)
    for local, index in enumerate(eligible):
        details[index].update(clip_margin=float(margins[local]), combined_score=float(margins[local]),
            clip_target_similarity=float(similarities[local,0]),
            competing_label=names[1+int(similarities[local,1:].argmax())])
    winner = eligible[int(np.argmax(margins))]
    details[winner]['selected'] = True
    boxes[0] = candidates[0][winner]['box']; scores[0] = candidates[0][winner]['score']
    return (boxes, scores), details, masks[winner].astype(np.uint8)


def configuration(labels, clip_revision, expanded=False):
    labels=sorted(set(labels))
    return dict(method=SELECTION, clip_model='openai/clip-vit-base-patch32', clip_revision=clip_revision,
        text_template='{}', labels=labels, descriptions={x:DESCRIPTIONS.get(x,'a package of '+x) for x in labels},
        distractors=DISTRACTORS, templates=['a photo of {}.', 'a close-up photo of {}.'],
        paddings=[.1,.4], square_fill=[123,117,104], clip_batch_size=16, score_confidence_weight=0.,
        score_area_weight=.03, basket_iou_exclusion=.7, expanded=expanded,
        candidate_threshold=.02 if expanded else .05, max_candidates=40 if expanded else 10,
        generic_query='packaged food', dedup_iou=.9, pool_limit=60)


def square_crop(image, box, padding, fill):
    """Retain the entire clipped crop and aspect ratio; no center-crop truncation."""
    h,w=image.shape[:2];box=np.asarray(box,float)
    if box.shape!=(4,) or not np.isfinite(box).all() or np.any(box[2:]<=box[:2]):
        raise ValueError('Invalid crop box')
    pad=(box[2:]-box[:2])*padding
    low=np.maximum(np.floor(box[:2]-pad),0).astype(int)
    high=np.minimum(np.ceil(box[2:]+pad),[w,h]).astype(int)
    if np.any(high<=low):raise ValueError('Crop outside image')
    crop=Image.fromarray(np.ascontiguousarray(image[low[1]:high[1],low[0]:high[0]]))
    side=max(crop.size);canvas=Image.new('RGB',(side,side),tuple(fill))
    canvas.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
    # CLIP's normal processor sees a square, so its center crop removes no content.
    return canvas


def merge_proposals(groups, iou_threshold=.9, limit=60):
    """NMS near-identical boxes without using object masks or reference identities."""
    candidates=[dict(row,source=query) for query,rows in groups for row in rows]
    candidates.sort(key=lambda r:-r['score'])
    kept=[]
    for row in candidates:
        if not any(box_iou(row['box'],k['box'])>=iou_threshold for k in kept):kept.append(row)
        if len(kept)>=limit:break
    return kept


def text_groups(target, destination, config):
    names=[target]+sorted(set(config['labels']+[destination])-{target})
    aliases=[[name,config['descriptions'].get(name,'a package of '+name)] for name in names]
    names+=config['distractors'];aliases += [[x] for x in config['distractors']]
    texts=[];groups=[]
    for values in aliases:
        start=len(texts)
        texts.extend(template.format(value) for value in dict.fromkeys(values) for template in config['templates'])
        groups.append(list(range(start,len(texts))))
    return names,texts,groups


def select_refined(image, prompts, baseline, candidates, config, scorer):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or len(prompts)!=2:
        raise ValueError('Expected uint8 RGB image and target/destination prompts')
    boxes,scores=(np.array(x,copy=True) for x in baseline);boxes[0]=0;scores[0]=0
    h,w=image.shape[:2];crops=[];eligible=[];details=[]
    for i,proposal in enumerate(candidates[0]):
        box=np.asarray(proposal['box'],float)
        valid=box.shape==(4,) and np.isfinite(box).all() and 0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h
        overlap=box_iou(box,boxes[1]) if valid and boxes[1].any() else 0.
        reason='invalid_box' if not valid else 'basket_overlap' if overlap>=config['basket_iou_exclusion'] else None
        detail=dict(rank=i+1,box=box.tolist(),dino_score=float(proposal['score']),
                    source=proposal.get('source','target'),excluded=reason is not None,exclusion_reason=reason)
        details.append(detail)
        if reason:continue
        eligible.append(i)
        crops.extend(square_crop(image,box,pad,config['square_fill']) for pad in config['paddings'])
    if not crops:return (boxes,scores),details
    names,texts,groups=text_groups(prompts[0],prompts[1],config)
    raw=np.asarray(scorer(crops,texts))
    if raw.shape!=(len(crops),len(texts)) or not np.isfinite(raw).all():raise ValueError('Invalid CLIP scores')
    similarities=np.stack([raw[:,indices].mean(1) for indices in groups],axis=1)
    similarities=similarities.reshape(len(eligible),len(config['paddings']),len(names)).mean(1)
    margins=similarities[:,0]-similarities[:,1:].max(1)
    totals=[]
    for local,index in enumerate(eligible):
        detail=details[index];box=np.asarray(detail['box']);area=float(np.prod(box[2:]-box[:2])/(h*w))
        combined=float(margins[local]+config['score_confidence_weight']*detail['dino_score']-config['score_area_weight']*area)
        totals.append(combined)
        detail.update(clip_margin=float(margins[local]),clip_target_similarity=float(similarities[local,0]),
                      competing_label=names[1+int(similarities[local,1:].argmax())],area_fraction=area,
                      combined_score=combined,selected=False)
    winner=eligible[int(np.argmax(totals))];details[winner]['selected']=True
    boxes[0]=candidates[0][winner]['box'];scores[0]=candidates[0][winner]['score']
    return (boxes,scores),details


def proposals(detector, image, prompts, config):
    predicted, pools=detector.predict_batch([image],prompts,return_candidates=True,
        candidate_threshold=config['candidate_threshold'],max_candidates=config['max_candidates'])
    baseline=predicted[0];original=pools[0]
    if not config['expanded']:return baseline,original
    description=config['descriptions'].get(prompts[0],'a package of '+prompts[0])
    _,extra=detector.predict_batch([image],[description,config['generic_query']],return_candidates=True,
        candidate_threshold=config['candidate_threshold'],max_candidates=config['max_candidates'])
    target=merge_proposals([(prompts[0],original[0]),(description,extra[0][0]),
                           (config['generic_query'],extra[0][1])],config['dedup_iou'],config['pool_limit'])
    return baseline,[target,original[1]]


class RefinedGroundingDINO:
    """One deployable implementation shared with the diagnostic; no oracle inputs."""
    def __init__(self, detector, selector, device='cpu', scorer=None):
        self.detector=detector;self.selector=copy.deepcopy(selector)
        if selector['method']!=SELECTION or not selector['paddings'] or any(p<0 or p>1 for p in selector['paddings']):
            raise ValueError('Invalid refined selector configuration')
        self.scorer=scorer or CropScorer(selector,device)
        self.selector['clip_revision']=self.scorer.config['clip_revision']
        self.metadata=dict(detector.metadata,selection=SELECTION,selector=self.selector)
    def predict_detailed(self,image,prompts):
        baseline,pool=proposals(self.detector,image,prompts,self.selector)
        prediction,details=select_refined(image,prompts,baseline,pool,self.selector,self.scorer)
        return prediction,pool,details
    def predict_batch(self,images,prompts):
        return [self.predict_detailed(image,prompts)[0] for image in images]
    def __call__(self,image,prompts):return self.predict_batch([image],prompts)[0]
