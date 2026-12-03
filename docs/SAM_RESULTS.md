# Recorded SAM evidence and limitations

## test_1 diagnostic

- Training: 400 demonstrations from eight tasks, 20 epochs; salad dressing and
  tomato sauce excluded. No validation set. The diagnostic initial state,
  alphabet-soup demo_1, was included in training.
- Rollouts: alphabet soup, milk, and salad dressing each failed within 400 steps.
  These are three single trials in one scene, not benchmark success rates.
- A separate native-128-render soup trial also failed. Expert-action replay
  succeeded after 159 of 179 recorded steps. This supports the simulator's ability
  to execute that demonstration; it does not prove every policy input is correct.
- Soup cache: 3,421 / 7,808 frames had identical nonempty target and basket masks.
  This is a quality warning, not a measured detector error rate. Initial demo_1
  selected the basket for both channels. The demonstrated target is the blue/yellow
  can behind the milk carton, not the red/green front can.
- Four stored-frame checks reproduced cached masks with fresh inference (IoU 1.0
  in both channels). Recomputing unchanged perception is not a proposed fix.
- Incorrect grounding can propagate to SAM and the policy. It remains a suspected
  contributor to control failure, not an established sole cause. A base-detector
  fix, DINO-only rollout improvement, and complete OOD results are not established.

Inspect `results/sam_test1_diagnosis/` for local diagnostic artifacts. Complete
checkpoints, videos, and logs are stored in Drive under
`sam-experiments/test1/sam_test1_all8_20epochs_seed42/`; they are not in Git or the
source archive. Preserve them when creating corrected experiments.

## Other outputs

`results/libero_*_smoke/` and `results/libero_integration_check/` verify software
wiring on a small sample. Do not use them as trained-policy benchmark results.
Existing baseline outputs remain in their original directories. Offline action
MSE, perception IoU, and closed-loop task success answer different questions and
must be labeled separately.

## Cleanup record

Superseded Enterprise, 24-rollout pilot, mixed-precision rollout, duplicate generic
rollout, and manual PickPlaceCan exploration utilities were removed from the active
source tree. A local pre-cleanup source snapshot is preserved at
`data/transfer/cleanup_archive_20261203.tar.gz`, with retired paths in
`data/transfer/cleanup_retired_files.txt`. These ignored files are not published.
Old patch ZIPs and one-off source bundles remain recoverable in
`data/transfer/legacy/`. No dataset, trained checkpoint, cache, recorded result, or baseline implementation
was deleted. Shared split/statistics files and `scenes.ipynb` remain intact.
