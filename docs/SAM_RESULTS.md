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

## Grounding development experiments

The expanded DINO pool contained a sufficiently overlapping target proposal in
16/16 inspected training frames, but selected it in only 3/16 (mask IoU 0.244).
SAM-masked CLIP v3 improved this to 6/16 (mask IoU 0.388), repairing four selections
and regressing one. Only milk passed the per-task screen. Independent validation
and the repaired-policy pilot remain blocked. Oracle boxes gave mean SAM mask
IoU 0.938 on the same sample; oracle box accuracy is perfect by construction.

See [v3 development summary](../results/perception_repair_v3/development_summary.json),
the [earlier ranking diagnosis](../results/perception_repair_v3/ranking_diagnosis.json),
and [first-repair analysis](../results/perception_repair_v2/analysis/analysis.json).
These measure perception, not action-policy or robot success.

## DINO-box ablation: preliminary results, December 9

The user-provided notebook screenshot shows the following completed box-policy
trials. This is a transcription of displayed results, not an imported evaluation
manifest or a claim that the full comparison has finished.

| Requested target | Displayed success | Steps |
|---|---|---:|
| Alphabet soup | False | 400 |
| Milk | False | 400 |
| Salad dressing | False | 400 |

The intended protocol matches test_1: all 400 demonstrations from eight tasks,
20 epochs, no validation selection, alphabet-soup demo_1 initial state, native-128
rendering and horizon 400. The initial state was seen in training. Full manifest
verification remains pending until the Colab JSON results are imported.

The matched RGB and existing-SAM control cells are still running. Their new results
remain **pending**; do not fill their table entries with older, differently rendered
trials. Keep the earlier SAM failures above separate. The three DINO-box failures
do not establish a general success rate or identify a single cause of failure.
See [ablation status](../results/dino_box_ablation/status.json) and the
[run instructions](DINO_BOX_ABLATION.md).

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
