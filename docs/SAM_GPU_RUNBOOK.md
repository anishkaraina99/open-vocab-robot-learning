# SAM workflow

## Choose the experiment before running

1. **Audit current perception:** use `notebooks/audit_sam_perception_colab.ipynb`.
   This is the next step. See [audit interpretation](SAM_PERCEPTION_REPAIR.md).
2. **Prepare a validated cache:** use `notebooks/train_sam_colab.ipynb`. Its retained
   filename is historical; the notebook now ends after cache preparation.
3. **Train with validation:** use `notebooks/train_sam_ood_colab.ipynb` and
   [experiment 5](SAM_OOD_RUNBOOK.md). Keep salad dressing and tomato sauce held out.
4. **Run controlled diagnostics:** reproduce [test_1](SAM_TEST1_THREE_VIDEOS.md) only
   when the all-demo/no-validation protocol is intended. Do not mix its checkpoint
   with experiment 5 metrics.
5. **Expand evaluation:** use the [300-rollout protocol](SAM_OOD_ROLLOUTS.md) only
   after a short rollout shows sensible perception and control.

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
  detector requires updating its configuration/provenance path, testing that
  change, and choosing a separate cache and backup directory. Do not edit an old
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

First review the training-only audit and verify reference object identities.
A candidate detector is useful only if it improves selected boxes and masks across
training tasks. Validate on additional training demonstrations before rebuilding
large caches. Simulator labels score perception; they must not silently become
policy inputs.

Then compare RGB, RGB + box features, and RGB + mask features under the same split,
training budget, state normalization, and evaluation protocol. `run_grounded.py`
supports all three offline policies; the dedicated SAM rollout notebooks currently
require mask checkpoints. A box-only closed-loop adapter still needs implementation
and verification before claiming that ablation's robot success.

After controlled trials work, run all 60 scene–target pairs × five initial states,
report ID/scene/object/combined OOD separately, rotate held-out task pairs, and run
10/25/50/100% demonstration budgets with matched selections and seeds. These are
planned experiments, not completed results.

The source packager is deterministic: rebuilding unchanged files produces the
same archive hash. Actual source changes still require a separate rollout output
or the original archive when resuming an older run.
