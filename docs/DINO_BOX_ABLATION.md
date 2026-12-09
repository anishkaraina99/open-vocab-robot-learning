# Standalone DINO-box behavior cloning ablation

Run `notebooks/train_dino_boxes_colab.ipynb`. Use the newly packaged
`data/transfer/sam_project_source.tar.gz` in its upload cell.

## Scientific scope

The SAM-masked v3 report improved target selections from 3/16 to 6/16 and mean
mask IoU from 0.244 to 0.388. Four failed frames were repaired and one previously
correct frame regressed. Only milk passed the per-task development screen.
Both JSON and HTML evidence were inspected. The unchanged gate correctly blocks
that repair; there is no independent validation pass or claim of fixed grounding.

This separate, explicitly **unvalidated historical-DINO ablation** answers whether
the original DINO boxes, without SAM, help or hurt the BC policy. It uses the
highest-confidence detector configuration recorded in the existing SAM `test_1`
checkpoint. It does not promote v3, use its SAM-assisted selection, accept oracle
boxes, or alter `compare_grounded_policies.checked_validation()`.
The existing SAM training mask-quality check also remains intact.

## Inputs and architecture

- Unmodified RGB -> existing ImageNet-pretrained ResNet-18 -> 512 visual features.
- Existing normalized CLIP instruction embedding -> 512 language features.
- Nine robot-state values normalized using selected training demos only.
- Frozen DINO target and basket predictions -> ten features: normalized XYXY
  coordinates and a presence flag for each box. Missing detections remain zeros.
- Concatenate these features -> existing 256/256 hidden layers -> seven tanh actions.

Boxes are separate numerical features; they are not drawn on the RGB image.
There is no SAM inference, SAM model download, or mask encoder in this policy.
The environment installs the common requirements for compatibility, but SAM is
only loaded if the optional existing-SAM control is explicitly evaluated.
The RGB control has the same backbone/head widths; its first head layer has ten
fewer inputs. The existing SAM policy has its separate 128-feature mask encoder.
These representation-specific parameters are intentional architectural differences.

## Matched protocol

The completed SAM reference checkpoint is required to verify the comparison, not
as an initialization for the learned box policy. Its weights are not copied into
box/RGB trainable layers. The notebook checks:

- Shared `configs/ood_experiments/test_1.json`: 50 demos per task, eight tasks,
  400 demonstrations; salad dressing and tomato sauce excluded from training.
- The reference's fixed final training budget (normally 20 epochs), batch size 32,
  Adam learning rate 0.0001 and seed 42. No validation or outcome-based selection.
- Identical task language embeddings, exact training-demo list, and training-only
  state normalization. Shape/statistics mismatches stop training.
- Exact recorded DINO model/revision, thresholds, separate target/basket prompts,
  image transform and image shape for training-cache and live inference.

Only eight source datasets are downloaded. The held-out salad-dressing instruction
and prompt come from reference metadata; its demonstrations are not fitted.

The three rollout requests are alphabet soup, milk and salad dressing in the
alphabet-soup scene from stored `demo_1` state 0. Each starts in a fresh environment
with seed 0, native 128 rendering and horizon 400. The evaluator uses the shared
first-state handling and target-specific native basket-success predicate.

**That initial state appears in training.** These are matched single-trial
video diagnostics, not statistically reliable OOD success rates or a full final
benchmark. Milk is a novel scene-target pairing; salad dressing is a held-out
training target. This setup does not measure held-out scenes or data efficiency.
Do not combine old 512-render outcomes with the new native-128 comparison table.
A teammate's checkpoint with different splits/settings is not silently imported
as a matched RGB control; optionally train the shared RGB variant here instead.

## Execute in Colab

1. Open `notebooks/train_dino_boxes_colab.ipynb`; select a T4 or other available GPU.
   Run setup and upload the **new** `sam_project_source.tar.gz` when prompted.
   The source archive has already been built. For subsequent source edits, rebuild
   locally using `python scripts/sam/package_source.py` before uploading again.
2. Section 1 mounts Drive. Confirm `REFERENCE` points to
   `sam-experiments/test1/sam_test1_all8_20epochs_seed42/training/final.pt` and
   `LEGACY_BACKUPS` points to `sam-experiments/perception-cache-v1`.
   New outputs default to
   `sam-experiments/dino-box-ablation/test1_all8_20epochs_seed42`.
3. Section 2 downloads the eight training-task HDF5 files and creates the immutable
   matched plan. It checks that the reference is a completed SAM `test_1` run.
4. Section 3 restores verified historical DINO predictions. It reads only boxes,
   detector scores and box-completion flags when extracting the new cache; it does
   not use masks to derive boxes. Legacy backups remain unchanged. If all boxes
   exist, no perception inference occurs. Otherwise only missing DINO frames are
   computed in bounded sessions, with verified backups every 200 new frames.
   Rerun this cell until `complete` is true. No SAM weights are needed.
5. Section 4 trains/resumes the box policy. Each completed epoch atomically saves
   `training/boxes/last.pt` with model, optimizer, history and shuffle/Torch RNG.
   Training stops between epochs after roughly three hours; it may overrun by an
   epoch. Rerun until `training/boxes/final.pt` is published at the fixed final epoch.
6. Section 5 installs the pinned simulator and runs the three trials, saving each
   completed episode and MP4 separately. Rerun to finish pending episodes. An
   interrupted episode is retried from its original state and never marked failed.
7. Section 6 displays browser-compatible videos. Section 9 writes `comparison.json`.
   Send that file, `rollouts/boxes/summary.json`, and any concerning videos.
8. Optional: set `RUN_RGB_CONTROL=True` in Section 7 to train/evaluate a fresh matched
   RGB policy. Set `RUN_EXISTING_SAM_CONTROL=True` in Section 8 to evaluate the exact
   existing SAM reference under identical rendering/state settings. Only this
   optional step downloads SAM weights; it does not retrain or recache masks.

## Resume after a reset

Rerun setup, source upload, Drive mounting and dataset downloads with the same
archive and output folder. Section 3 restores verified box snapshots. Section 4
resumes the last completed epoch; work within an interrupted epoch is repeated.
Section 5 skips completed episodes and retries incomplete ones. Source, data,
reference checkpoint and library-version mismatches reject incompatible resumption.
Do not run two sessions against the same output folder.

If a legacy snapshot's model, prompts, dataset hash or transform differs, the
script stops instead of silently changing the experiment. Preserve that evidence
and check the selected backup folder. Do not overwrite the old caches or repair
reports. Plan, source snapshots, box backups, training checkpoints and rollout
records are separate from the failed repair's output directories.

## Files and verification

- `scripts/libero/dino_box_ablation.py`: matched plan, box-only snapshot extraction,
  resumable missing-box inference and matched three-case closed-loop evaluation.
- `scripts/libero/train_sam_test1.py`: reuse the fixed-budget trainer for boxes/RGB,
  exact reference matching and epoch-boundary time limits; existing masks default
  and mask-quality guard are preserved.
- `notebooks/train_dino_boxes_colab.ipynb`: complete Colab workflow and optional controls.
- `tests/test_dino_box_ablation.py`: cache reuse without SAM, missing-box completion,
  exact epoch resume, real CPU box/RGB training, live box runner, rollout resumption,
  matched state/seed/target cases, and unchanged failed repair gate.

Local CPU/synthetic tests establish code mechanics, not GPU speed, detector
accuracy or simulator task success. GPU training and real closed-loop results
must still be collected in Colab. No claim that removing SAM repairs DINO is made.
