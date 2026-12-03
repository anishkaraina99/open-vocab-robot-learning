# test_1: all-demo training and three video diagnostics

Open `notebooks/train_sam_test1_three_videos_colab.ipynb` in Colab with a GPU.
Upload `sam_project_source.tar.gz` when the source-upload cell prompts, not the ipynb.
Stop the previous rollout process before starting this experiment.

The config is copied unchanged from `origin/language-guidance` commit `f26fd26`:
`configs/ood_experiments/test_1.json`. It includes 400 training demos: all 50 demos
for each of eight tasks, excluding salad dressing and tomato sauce. It has no
validation list and uses alphabet-soup demo_1 as the diagnostic initial state.
That demo is also included in training by design.

The dedicated trainer is necessary because the standard runner correctly rejects
train/test overlaps and expects validation. This diagnostic does not weaken those
checks in the standard runner. Instead it uses a fixed 20-epoch budget, saves the
last epoch as `final.pt`, and never labels it a best-validation checkpoint. State
normalization uses only the 400 training demos. External reference stats are not
loaded. The model starts fresh; DINO/SAM/CLIP remain frozen.

Existing full perception backups are restored and reused for training. Frozen
metadata and language embeddings include held-out target prompts for inference;
no held-out expert actions are fitted. No offline test-MSE claim is produced here.

## Reconnection

Training saves `last.pt` after each completed epoch, including optimizer, shuffle
and Torch RNG states. Rerunning setup/cache restore and training with the same
settings resumes the last completed epoch. An interrupted epoch is repeated.
`final.pt` is published only after the fixed epoch count completes.

Three videos are recorded from the same alphabet-soup demo_1 simulator state:

1. Alphabet soup: demonstrated task and seen initial state.
2. Milk: familiar target in a new scene–target pairing.
3. Salad dressing: held-out manipulation target in a familiar scene.

Each trial uses up to 400 steps, seed 0, fresh DINO/SAM inference, and a success
predicate matching the requested target. Each completed trial is saved immediately
and skipped on resumption. Original MP4s and H.264 browser copies are saved to Drive.
Existing rollout results are preserved. New runs use a source-specific output folder.

Default Drive folder:
`MyDrive/sam-experiments/test1/sam_test1_all8_20epochs_seed42/`

- `training/final.pt`: final fixed-budget checkpoint.
- `training/history.json`: training losses; no validation metrics.
- `three_rollouts/summary.json`: individual success/failure, steps, conditions.
- `three_rollouts/videos/01/demo_1/`: three original and three browser MP4s.

Use the three outcomes and videos as a small diagnostic on slides, not a robust
success-rate estimate or held-out-scene benchmark. The initial state was seen in
training, and each target has only one trial. Keep previous MSE findings labeled
with their original eight-task demo split and validation-selection protocol.

Build the upload archive:

```sh
python scripts/sam/package_source.py
```

Training and rollouts are disabled by default (`RUN_TRAINING`, `RUN_ROLLOUTS`).
Audit perception first. Skip training to inspect the existing `final.pt`. New
rollouts use `three_rollouts_<source-hash>/`; the original `three_rollouts/` folder
remains historical evidence. Resume old results with their original source archive.
