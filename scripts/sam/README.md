# Source packaging

Run `python scripts/sam/package_source.py` from the repository root. Upload the
resulting `data/transfer/sam_project_source.tar.gz` in the current Colab notebooks.
The archive includes source, configs, docs, tests, and notebooks; it excludes
results, datasets, model weights, caches, and environments.

The active perception and policy workflow is in `scripts/libero/`. Follow
[the SAM workflow](../../docs/SAM_GPU_RUNBOOK.md).

The original PickPlaceCan manual-box preview/export utilities have been retired.
The PickPlaceCan model and dataset remain because `scripts/robomimic/train_bc.py`
uses them. Keep that baseline's 16-dimensional state separate from LIBERO's
9-dimensional state and do not interchange checkpoints or normalization statistics.
