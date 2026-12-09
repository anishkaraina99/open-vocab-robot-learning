# Diagnose perception before retraining

The test_1 policy completed 20 epochs but failed its three diagnostic rollouts.
Native 128-pixel rendering also failed the soup trial. Expert-action replay succeeded.
The saved soup cache contains 3,421 identical nonempty target/destination mask pairs
among 7,808 frames. This is a quality warning, not a measured detector error rate;
post-placement visibility and occlusion require inspection. In the initial demo_1
frame, both masks select the basket. The demonstrated soup target is the blue/yellow
can behind the milk carton, not the red/green can in front.

## Run the bounded audit

Open `notebooks/audit_sam_perception_colab.ipynb` and build/upload
`sam_project_source.tar.gz` using `python scripts/sam/package_source.py`.
Run setup, simulator installation, Drive mounting, downloads, cache restoration,
and the audit in order. The notebook defines the saved checkpoint explicitly;
no training cell or patch ZIP is needed. Download `review.html` for inspection.

The default sample contains 32 training frames: eight training tasks, demo_1 and
demo_25, first and middle frames. It excludes the two held-out tasks. The audit:

1. Checks initial-frame mask collisions in the selected training tasks.
2. Restores the sampled simulator states and renders RGB plus named object-instance
   masks at 128 pixels using LIBERO's `SegmentationRenderEnv`.
3. Scores the current tiny detector and the candidate base detector, using the same
   prompts, thresholds, and SAM weights. The base detector downloads on first use.
4. Saves selected boxes, all inspected proposals, predicted masks, visible-reference
   IoUs, image differences, and `review.html` to a separate Drive directory.

Reference labels are used only for scoring. They never enter policy inputs or
select the production detection. The oracle best-proposal score diagnoses ranking
versus proposal failures; it is not deployable performance. Low-score proposals
remain below the original production threshold. References smaller than eight
pixels are unscorable, not counted as successful. Rendering can differ from stored
training images; the report records that difference and shows both images.

No training cache, checkpoint, or previous rollout result is replaced. Audit models
load one at a time; per-frame results are saved. A failed model leaves a partial
report and the command reports failure rather than claiming completion. The local
unit and mocked integration tests do not substitute for the real Colab GPU run.

## Interpret and proceed

- Inspect that simulator reference masks name the correct objects. Check the first
  soup reference against the demonstrated blue/yellow can. Investigate empty or
  misaligned references before interpreting scores.
- Compare selected target mask IoU per task, not just confidence or overall mean.
  Confirm improved masks visually across tasks and demonstration phases.
- If the base detector also chooses wrong objects, stop. Do not regenerate caches
  or repeat 20 epochs with unchanged inputs. Investigate another grounding method
  or label an oracle-perception ablation explicitly as a separate experiment.
- If a candidate improves grounding consistently, verify it on additional training
  demonstrations before rebuilding caches. Keep holdout data out of tuning.
- Changing detector weights or prompts requires new cache provenance and a new
  policy training run. Use new cache/backup/run names. Do not change only the live
  detector while reusing a policy trained on the old masks.
- Start corrected-policy testing with a small training-only pilot and a soup rollout.
  Expand only after it demonstrates sensible control. A perception score alone
  does not establish policy success or justify a full benchmark run.

`train_sam_test1.py` now checks initial masks before new or resumed incomplete
training. Identical nonempty target/basket masks stop that training with a saved
`perception_quality.json`. A completed checkpoint remains usable. This is a
specific defect check, not a guarantee that all other masks are correct.

Implementation references: the pinned [LIBERO instance segmentation wrapper](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/env_wrapper.py)
and the [Grounding DINO base model card](https://huggingface.co/IDEA-Research/grounding-dino-base).

## Follow-up to the completed tiny/base audit

Use [SAM_REPAIR_WORKFLOW.md](SAM_REPAIR_WORKFLOW.md) and
`notebooks/repair_sam_perception_colab.ipynb` for the correct-box SAM control,
experimental candidate selection, independent training-demo validation, and the
small RGB/boxes/masks policy comparison. This workflow does not presume the
candidate method works; later cache/training steps reject failed validation.
