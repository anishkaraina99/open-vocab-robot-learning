# Results index

- `dino_box_ablation/`: preliminary three-trial box-policy outcome transcription;
  matched controls and exported Colab manifests are pending.
- `perception_repair_v3/`: expanded-pool ranking diagnosis plus the completed
  SAM-masked v3 development summary; these are two different experiment stages.
- `perception_repair_v2/analysis/analysis.json`: first-repair development/validation
  analysis. Generated visual HTML remains local/Drive.
- `sam_test1_diagnosis/`: perception and expert-replay diagnostic evidence; see
  [interpretation and limitations](../docs/SAM_RESULTS.md).
- `libero_integration_check/`, `libero_*_smoke/`: small software checks, not
  benchmark robot success rates.
- Other experiment directories: retained RGB/language baseline outputs. Read each
  run's configuration and metrics before comparing protocols.

Large SAM checkpoints and rollout videos remain in Google Drive and are not
included in the source upload archive. Do not replace a run's files when changing
its split, source, perception settings, or evaluation protocol.
