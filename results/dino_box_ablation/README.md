# DINO-box ablation evidence

`status.json` transcribes the three displayed failures from the December 9 notebook
screenshot. Each reached 400 steps. It is not a replacement for the Colab evaluator's
`summary.json`, `manifest.json`, or per-episode records.

The matched RGB and existing-SAM controls are pending. Once their cells finish,
export `comparison.json`, each policy's `summary.json` and `manifest.json`, and the
per-episode JSON files from the experiment's Drive folder. Keep videos and checkpoints
in Drive. Verify matching plan, render size, initial cases and seeds before publishing
a completed comparison. Do not mark missing trials as failures.

See [the runbook](../../docs/DINO_BOX_ABLATION.md) and
[interpretation](../../docs/SAM_RESULTS.md).
