# SAM eight-task holdout experiment

Use `notebooks/train_sam_ood_colab.ipynb` in regular Google Colab with a GPU.
Audit perception before enabling `RUN_TRAINING`. This workflow reuses verified
perception backups; the historical tiny-detector cache has known grounding defects. It does not generate
DINO boxes or SAM masks. Train a new policy rather than fine-tuning the policy
previously trained on all ten tasks.

## Shared split

`configs/ood_experiments/experiment_5.json` is copied unchanged from
`origin/language-guidance` commit `ea0d1b9` (Create data splits for OOD experiments).
`scenes.ipynb` is also copied from that branch for scene-membership reference.

- Train: 40 demonstrations per task for eight tasks (320 total).
- Validation: five demonstrations per training task (40 total).
- Test: five demonstrations per task for all ten tasks (50 total).
- Salad dressing and tomato sauce have no training or validation demonstrations.
- The remaining 90 demonstrations from those two tasks are unused, not reassigned.
- Demo assignments match the original `configs/libero_dataset_splits.json`.

## Run in Colab

1. Run `python scripts/sam/package_source.py` locally to build the current source archive.
2. Upload `notebooks/train_sam_ood_colab.ipynb` to Colab and choose a GPU.
3. Run each cell in order. Upload the newly built `data/transfer/sam_project_source.tar.gz`
   when prompted, even if an older archive is already in the runtime.
4. Mount Drive. Set `CACHE_BACKUP_DIR` to the existing verified cache backup folder
   (default `MyDrive/sam-experiments/perception-cache-v1`). Do not select the old
   smoke-results folder or change perception settings.
5. Download the original datasets and restore caches. Hash verification must pass.
   Restoration uses the shared split and only requires frames belonging to its demos.
6. After reviewing perception and selecting a new run name, enable `RUN_TRAINING`. Train five epochs with batch size 32, learning rate 1e-4 and seed 42. Training
   statistics use only training demos. Choose the checkpoint using validation MSE.
7. Evaluate the best checkpoint and export the deliverables to Drive.

The default persistent output is
`MyDrive/sam-experiments/ood/libero_sam_ood_experiment_5_seed42/`.
Checkpoint and history files are written to Drive during training. Keep the same
run name when reconnecting to evaluate a saved checkpoint; skip the training cell.
Training cannot automatically resume its optimizer after interruption. Use a new
run name for a fresh training attempt, or report evaluation of the saved best
checkpoint as a partial run with its completed epoch count.

## Local or other GPU runtime

After restoring caches and setting up the pinned environment, run from the repo:

```sh
python scripts/libero/run_grounded.py --policy masks \
  --splits configs/ood_experiments/experiment_5.json \
  --cache-dir data/libero/grounding_ood \
  --epochs 5 --batch-size 32 --lr 0.0001 --seed 42 --device cuda \
  --run-name libero_sam_ood_experiment_5_seed42

python scripts/libero/run_grounded.py --mode evaluate \
  --splits configs/ood_experiments/experiment_5.json \
  --cache-dir data/libero/grounding_ood --device cuda --batch-size 32 \
  --checkpoint checkpoints/libero_sam_ood_experiment_5_seed42/best.pt \
  --run-name libero_sam_ood_experiment_5_seed42
```

Do not pass `--tasks` with just the eight training tasks: the split already excludes
the held-out training demos while retaining the two test-only tasks for evaluation.
Do not use the old ten-task checkpoint for OOD claims.

## Interpret evaluation

`results/<run>/test_results.json` includes per-task errors and sample counts plus:

- `groups.id_demo_holdout`: test demonstrations from the eight trained tasks.
- `groups.task_ood`: test demonstrations from salad dressing and tomato sauce.
- Each group has frame-weighted `mse`, equal-task-weighted `macro_task_mse`, task
  names and frame count. Empty groups have null metrics rather than zero error.

These are offline action prediction errors, not robot rollout success rates.
The two held-out tasks change both the demonstrated target and scene; this test
cannot independently measure scene-only and object-only generalization. The 60
scene–target combinations require a separate online simulator evaluation, matched
initial states, requested-target success predicates, and multiple trials per case.
Frozen language embeddings and perception metadata may include test tasks; no test
actions are used for training, normalization, checkpoint selection or tuning.

## Online rollout evaluation

Use `notebooks/evaluate_sam_ood_colab.ipynb` with the saved eight-task checkpoint.
See [SAM_OOD_ROLLOUTS.md](SAM_OOD_ROLLOUTS.md) for the shared 300-case protocol,
resumable Drive outputs, simulator smoke check and success-rate definitions.
