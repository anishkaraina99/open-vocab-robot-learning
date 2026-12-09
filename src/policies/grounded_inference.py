"""Fresh image -> DINO/SAM -> action, for a LIBERO rollout integration."""
import numpy as np
import torch
from .grounded_lc_model import make_policy
from .libero_images import IMAGE_TRANSFORM, policy_image
from ..perception.grounding_dino import box_features
from ..perception.candidate_selection import detector_from_metadata
from ..perception.sam import BoxPromptedSAM
from ..perception.mask_cache import sha256


class GroundedPolicyRunner:
    def __init__(self, checkpoint_path, device='cpu', sam_checkpoint=None):
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if checkpoint['config'].get('image_transform') != IMAGE_TRANSFORM:
            raise ValueError('Checkpoint image transform mismatch; retrain with current preprocessing')
        self.representation = checkpoint['config']['policy']
        self.metadata = checkpoint['perception_metadata']
        self.embeddings = checkpoint['language_embeddings']
        self.model = make_policy(self.representation, pretrained=False, **checkpoint['dimensions']).to(self.device).eval()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.detector, self.sam = None, None
        if self.representation != 'rgb':
            configurations = list(self.metadata.values())
            first = configurations[0]
            if any(m['detector'] != first['detector'] for m in configurations):
                raise ValueError('All tasks must use the same detector configuration')
            d = first['detector']
            self.detector = detector_from_metadata(d, device)
            if self.detector.metadata != d:
                raise ValueError('Loaded detector revision differs from training')
            if self.representation == 'masks':
                if sam_checkpoint is None or sha256(sam_checkpoint) != first['sam']['checkpoint_sha256']:
                    raise ValueError('Supply the same SAM checkpoint used for training')
                self.sam = BoxPromptedSAM(sam_checkpoint, first['sam']['model'], device)

    @torch.inference_mode()
    def act(self, image, robot_state, task):
        """Pass raw simulator RGB and dataset-compatible robot state; RGB is rotated here."""
        image = policy_image(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('Expected uint8 HWC RGB image')
        rgb = torch.from_numpy(np.array(image, copy=True)).permute(2,0,1).float()[None].to(self.device)/255
        state = torch.as_tensor(robot_state,dtype=torch.float32,device=self.device)[None]
        language = self.embeddings[task][None].to(self.device)
        diagnostics = {}
        if self.representation == 'rgb':
            action = self.model(rgb,state,language)
        else:
            meta = self.metadata[task]
            if list(image.shape) != meta['image_shape']:
                raise ValueError('Rollout image resolution differs from training')
            boxes, scores = self.detector(image, meta['prompts'])
            diagnostics.update(boxes=boxes, dino_scores=scores)
            if self.representation == 'masks':
                grounding, scores, present = self.sam(image,boxes)
                diagnostics.update(masks=grounding, sam_scores=scores, present=present)
            else:
                grounding = box_features(boxes,*image.shape[:2])
            action = self.model(rgb,state,language,torch.from_numpy(grounding).float()[None].to(self.device))
        return action[0].cpu().numpy(), diagnostics
