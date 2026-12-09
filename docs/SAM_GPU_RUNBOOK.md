# SAM workflow

## Choose the experiment before running

1. **Current comparison:** use `notebooks/train_dino_boxes_colab.ipynb` and the
   [DINO-box runbook](DINO_BOX_ABLATION.md). Train/resume the separate historical-DINO
   ablation and run the three matched trials. Optional controls use fresh RGB training
   and the existing SAM checkpoint. Grounding is explicitly unvalidated.
2. **Reproduce perception diagnostics:** the [initial audit](SAM_PERCEPTION_REPAIR.md),
   [first repair](SAM_REPAIR_WORKFLOW.md), and [ranking refinement](SAM_GROUNDING_REFINEMENT.md)
   retain the evidence and code. The latest refinement failed; do not progress to
   independent validation or a corrected-perception pilot.
3. **Subsequent experiments:** [experiment 5](SAM_OOD_RUNBOOK.md), validated cache
   preparation, and the [300-rollout suite](SAM_OOD_ROLLOUTS.md) remain separate
   workflows. Do not mix the all-demo/no-validation test_1 results with held-out-demo
   metrics or present the planned full suite as complete.

## Colab setup

Build `data/transfer/sam_project_source.tar.gz` with:

```sh
python scripts/sam/package_source.py
```

Open the selected current notebook in Colab, choose a GPU runtime, and run setup
cells in order. Upload the source archive when prompted, not the `.ipynb` again.
The upload cell uses returned file bytes, so numbered duplicate filenames work.

Shared setup lives in `scripts/libero/colab_runtime.py`: isolated Python 3.10,
PyTorch 2.2.2/CUDA 12.1 wheels, pinned requirements, streamed subprocess output,
LIBERO revision `8f1084e3132a39270c3a13ebe37270a43ece2a01`, explicit `PYTHONPATH`,
Matplotlib Agg, and EGL. Run simulator installation before audits or rollouts.
The notebook kernel and the isolated `PY` subprocess are different environments.

## Persistence and resumption

- Cache generation saves a closed HDF5 snapshot after at most 100 new frames,
  verifies SHA-256, publishes a manifest, and retains two committed generations.
  A session processes chunks automatically for about three hours. The final
  inference/backup can exceed the deadline; this is not a billing guarantee.
- After a reset, rerun setup, downloads, and Drive mounting with the same settings
  and backup directory. Verified frames are restored and skipped. An unfinished
  chunk can be lost. A snapshot without a committed manifest is ignored.
- Keep `perception-cache-v1` as historical evidence. The current bounded cache
  runner uses tiny DINO at box/text thresholds 0.3/0.25. A different validated
  detector uses `--detector-config` with its recorded metadata, and requires a
  separate cache and backup directory. Do not edit an old
  cache or swap only the live detector for a policy trained on different masks.
- Experiment 5 saves best checkpoints and history to Drive but does not resume
  optimizer state. Inspect a saved checkpoint or start a fresh run name.
- The separate test_1 trainer resumes completed epochs from `last.pt`; its final
  checkpoint is the fixed last epoch, not a validation-selected model.
- Rollout manifests bind results to checkpoint, source, environment, and settings.
  Resume with the same archive/settings/output directory. The cleaned notebooks
  choose source-specific rollout directories so they do not overwrite older
  evidence. Use the original archived source to resume an old manifest.
- Do not run concurrent sessions against the same backup or output directory.

## Next experiments

Finish the running matched controls and inspect their videos before choosing the
next experiment. The DINO-box trials currently show three failures. A failure alone
does not identify whether grounding, representation, optimization or closed-loop
error accumulation caused it. Keep the failed perception reports as evidence;
removing SAM does not repair incorrect DINO boxes.

Any renewed grounding method requires independent training-demo validation before
new corrected-perception caches or a policy pilot. Reference masks are diagnostic
labels, never deployable policy inputs. The repaired-pilot gate is unchanged.

The full 60 scene-target pairs x five initial states, rotated held-out task pairs,
and 10/25/50/100% demonstration budgets are planned experiments. Run them with
matched splits, states and settings only when the team chooses to expand the scope.

The source packager is deterministic: rebuilding unchanged files produces the
same archive hash. Actual source changes still require a separate rollout output
or the original archive when resuming an older run.
