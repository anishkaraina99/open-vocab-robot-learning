# Grounding repair and matched policy pilot

Round 1 failed validation (10/64 selected target boxes, mean target-mask IoU 0.197).
Later [ranking refinements](SAM_GROUNDING_REFINEMENT.md) also failed their development
screen. Preserve these reports; the workflow below is historical and its pilot
remains blocked. The current separate control experiment is the
[DINO-box ablation](DINO_BOX_ABLATION.md).

Use `notebooks/repair_sam_perception_colab.ipynb`. Build the current source with
`python scripts/sam/package_source.py` and upload `data/transfer/sam_project_source.tar.gz`.
The notebook contains setup and each command below. Do not upload old patch ZIPs.

## 1. Oracle-box segmentation control and candidate diagnosis

Select the original completed Drive audit directory, including its per-frame
`reference.npz` arrays, and the original `training/final.pt`. Downloaded HTML/JSON
alone are insufficient. The development command reuses the 32 rendered images and
saved proposals; it does not rerun DINO, recreate demonstration caches, or train.

```sh
python scripts/libero/repair_sam_perception.py --stage development \
  --audit-dir /path/to/original-audit --checkpoint /path/to/training/final.pt \
  --output-dir /path/to/repair/development --device cuda
```

Inspect `development/review.html` and `development/report.json`:

- `oracle_box_sam`: SAM receives simulator-visible-mask bounding boxes. This tests
  segmentation conditional on correct localization. It is not open-vocabulary
  performance and never becomes a training cache or deployable selector.
- `tiny_highest_score`, `base_highest_score`: original selection baselines.
- `clip_candidate`: an experimental target selector. It considers the top ten
  DINO-base proposals above 0.05, excludes boxes with IoU ≥ 0.7 to the predicted
  basket, crops each remaining box with 10% padding, and ranks by CLIP target
  similarity minus the largest similarity to another training-object/basket label.
  Destination detection stays unchanged. No reference masks, object coordinates,
  scene object lists, or simulator instance IDs enter selection.
- No eligible proposal means a missing target. A selected crop, positive margin,
  or lack of duplicate masks is not proof of correct object identity. Similar
  packages, occlusion, and small crops may defeat this method. It is a hypothesis
  to test, not a confirmed fix or guaranteed speed improvement.

The scorer uses frozen `openai/clip-vit-base-patch32` projected image/text features
with cosine similarity, following the [Transformers 4.46.3 CLIP API](https://huggingface.co/docs/transformers/v4.46.3/en/model_doc/clip).
Model revisions, labels, crop rules, and thresholds are frozen in `detector.json`.
The existing policy's CLIP instruction embeddings are unchanged.

The old test_1 audit included all-demo training data. Only **22 of its 32 frames**
are experiment_5 training frames. Candidate comparisons use those 22; the labeled
oracle control runs on all 32. Do not use the other ten frames to tune selection.
Prior inspection of test_1 diagnostic outcomes should be disclosed in reporting.

If correct-box SAM fails, inspect the oracle overlay, reference identities,
occlusion, and coordinate alignment before blaming DINO alone. If correct-box SAM
works but the candidate selector still fails, retain the failed experiment and
investigate ranking/proposal alternatives before any bulk cache regeneration.

## 2. Independent validation on training demonstrations

Freeze the candidate before opening new reference labels. Validation selects two
additional experiment_5 training demos per task, excluding every demo inspected in
the original audit, and samples 0/25/50/75% of each trajectory: **64 frames total**.
These are held aside for perception-method validation, not the policy's validation
or test partition. Salad dressing and tomato sauce never enter this stage.

```sh
python scripts/libero/repair_sam_perception.py --stage validation \
  --audit-dir /path/to/original-audit --checkpoint /path/to/training/final.pt \
  --development-dir /path/to/repair/development \
  --output-dir /path/to/repair/validation --device cuda
```

Both stages save per-sample progress and resume with identical settings. A sample
is published after all its methods finish. An interrupted sample is repeated.
Changed source/configuration or checkpoints require new output directories.

Review `validation/review.html` plus the report's `gate`. Each task must have at
least half its frames scorable, target-box IoU ≥ 0.5 on at least 75% of scorable
frames, and mean target-mask IoU ≥ 0.5. These are predeclared engineering screening
criteria; they do not guarantee control success or replace visual review. If the
method changes after validation inspection, reserve new demos for the next round;
reusing the same validation set makes it development data.

## 3. Cache and train a small matched pilot only after validation

Set the notebook's review flag after inspecting the results. The command also
checks complete validation, per-task metrics, and the frozen selector hash.

```sh
python scripts/libero/compare_grounded_policies.py --stage prepare \
  --validation-dir /path/to/repair/validation --audit-dir /path/to/original-audit \
  --output-dir /path/to/repair/pilot --reviewed

python scripts/libero/cache_batches.py \
  --splits /path/to/repair/pilot/splits.json \
  --detector-config /path/to/repair/pilot/detector.json \
  --prompts /path/to/repair/pilot/prompts.json \
  --cache-dir data/libero/grounding_repair_pilot \
  --backup-dir /path/to/repair/pilot/perception-backups \
  --status-file data/libero/repair_pilot_status.json \
  --max-hours 0.5 --batch-frames 100 --inference-batch-size 1 --device cuda
```

Keep rerunning bounded caching until complete. It processes full trajectories from
five training demos per each of eight tasks plus one validation and one test demo
per task: **40 train / 8 validation / 8 test demos**. Evaluation demos exclude those
inspected in the original audit. The two held-out object tasks are not part of this
pilot. This saves work relative to regenerating every demonstration in every task.
Caches contain both boxes and masks from the same validated predictions.

```sh
python scripts/libero/compare_grounded_policies.py --stage train \
  --validation-dir /path/to/repair/validation --audit-dir /path/to/original-audit \
  --output-dir /path/to/repair/pilot --cache-dir data/libero/grounding_repair_pilot \
  --reviewed --device cuda
```

All three policies use identical demos, five epochs, batch size 32, learning rate
1e-4, seed 42, train-only normalization, and best validation checkpoint selection.
RGB retains RGB/language/state. Boxes adds coordinate/presence features. Masks adds
a separate mask encoder. Frozen perception is cached once and not rerun per epoch.
The pilot verifies identical selected training demos and normalization buffers.

Completed policy trainings are reused. The shared trainer does not restore an
interrupted optimizer; partial training is rejected. Preserve partial evidence and
use a fresh pilot output for a matched restart. Cache backups can be reused with
the same splits/selector; point the cache command to the existing backup folder.
Outputs include `offline_comparison.json`, per-policy history, and checkpoints.
Offline MSE is not task success.

## 4. Matched closed-loop diagnostics

```sh
python scripts/libero/compare_grounded_policies.py --stage rollout \
  --validation-dir /path/to/repair/validation --audit-dir /path/to/original-audit \
  --output-dir /path/to/repair/pilot --reviewed --device cuda --max-hours 3
```

Run alphabet soup, ketchup, and milk in their own scenes, each from the pilot's
unseen test-demo initial state, identically across all three policies: **nine video
trials**. Native 128 rendering, 400-step horizon, seed 0, stored initial robot state,
and the requested-target success predicate are shared. Each completed episode is
saved and skipped on resumption. An unfinished episode is retried, not counted as
failure. The runner reconstructs the validated detector/CLIP selector from each
checkpoint, so online perception matches cache settings. RGB needs no detector.

Read `rollout_comparison.json`; use the notebook's final video cell to produce
browser-compatible copies. These are single-trial diagnostics, not robust success
rates. If grounding improves but control remains poor, compare actions/videos and
policy fitting before spending time on all 300 OOD trials.

The full experiment_5 OOD and data-efficiency study remains a subsequent experiment:
use matching updated perception configuration in caching AND rollouts, a fresh
training run, and the unchanged shared evaluation definitions. Do not swap a new
live detector into the old failed policy checkpoint.
