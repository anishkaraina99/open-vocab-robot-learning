These runs verify wiring on six frames from three separate LIBERO demonstrations.
They are not evidence of relative policy quality, task success, or open-vocabulary generalization.
See docs/SAM_GPU_RUNBOOK.md for scope, commands, GPU research, and remaining full experiments.

Historical checks used the pre-rotation image convention. They do not validate the
updated 180-degree preprocessing. Regenerate perception caches and repeat the real-model
smoke run before training. Old smoke checkpoints are rejected by the current runner.
