# Open-vocabulary robot learning

Compare language-conditioned behavior cloning with RGB, Grounding DINO box
features, and Grounding DINO → SAM mask features on LIBERO-Object.

## Models

| Policy | Inputs to the action policy |
|---|---|
| RGB + language | ResNet RGB features, CLIP instruction embedding, robot state |
| DINO boxes | Baseline inputs plus normalized target/basket box coordinates and presence flags |
| DINO → SAM masks | Baseline inputs plus features from a separate two-channel mask encoder |

RGB images are not painted with boxes. Masks are encoded separately, not appended
to the ResNet input channels. Grounding DINO, SAM, and CLIP remain frozen. The
RGB encoder, mask encoder where present, and action head are trained.

## Current status

The DINO-box ablation's three displayed trials (alphabet soup, milk, salad
dressing) each failed at 400 steps. The matched RGB and existing-SAM controls are
still running; their new results are pending. These are single trials from a seen
initial state, not benchmark success rates.

The latest SAM-assisted grounding selector improved target-box hits from 3/16 to
6/16, but only milk passed the per-task development screen. Independent validation
and the repaired-perception training pilot remain blocked. Further grounding tuning
is deferred while the team completes the explicitly unvalidated historical-DINO
policy comparison. See [results and limitations](docs/SAM_RESULTS.md).

**Start here:** [DINO-box ablation runbook](docs/DINO_BOX_ABLATION.md). The completed
SAM `test_1` checkpoint supplies matching metadata/settings. An optional fresh RGB
control and evaluation of that existing SAM checkpoint use identical rollout cases.

## Notebooks

Open the notebook in regular Google Colab. Build the source upload locally:

```sh
python scripts/sam/package_source.py
```

Upload `data/transfer/sam_project_source.tar.gz` when the notebook asks for source.
Use the current notebook and archive together. Patch ZIPs and differently named
source bundles are no longer needed.

| Notebook | Purpose |
|---|---|
| [DINO-box BC ablation](notebooks/train_dino_boxes_colab.ipynb) | Train/resume standalone historical DINO-box BC and three matched trials; explicitly unvalidated grounding, no SAM required |
| [Historical target-ranking experiments](notebooks/refine_sam_grounding_colab.ipynb) | Reproduce the failed 16-frame development experiments; further validation/training remains blocked |
| [Repair and compare (round 1)](notebooks/repair_sam_perception_colab.ipynb) | Historical oracle/CLIP experiment; failed validation must not be bypassed |
| [Audit perception](notebooks/audit_sam_perception_colab.ipynb) | Inspect the saved checkpoint/cache and compare candidate grounding on training frames |
| [Prepare caches](notebooks/train_sam_colab.ipynb) | Six-frame software check and bounded sessions with verified Drive backups; no full policy training |
| [Train with validation](notebooks/train_sam_ood_colab.ipynb) | Shared experiment 5: eight-task training, validation selection, offline ID/OOD action errors |
| [Reproduce test_1](notebooks/train_sam_test1_three_videos_colab.ipynb) | Separate all-demo, 20-epoch diagnostic and three videos; optional training disabled by default |
| [Evaluate rollouts](notebooks/evaluate_sam_ood_colab.ipynb) | Shared 300-episode protocol; use after reliable perception and a controlled trial |

Read the [workflow](docs/SAM_GPU_RUNBOOK.md) for setup, resumption, and the next
experiments. Training-data caches are reused across epochs. Closed-loop rollouts
need fresh detections/masks because the robot produces new observations.

## Code map

- `src/perception/`: frozen detector, SAM, cache contracts, and quality diagnostics.
- `src/policies/`: datasets, RGB/box/mask policies, normalization, live inference.
- `scripts/libero/`: data download, cache preparation, training, audits, evaluation.
- `configs/ood_experiments/`: shared task splits, reference statistics, scene targets.
- `scenes.ipynb`: scene-membership reference; not a training entry point.
- `scripts/robomimic/`: retained PickPlaceCan baseline workflow, separate from LIBERO.
- `results/`: recorded baseline, integration, and diagnostic evidence; see its index.

The existing language baseline entry points remain `scripts/libero/train_lc.py`,
`evaluate_lc.py`, and `evaluate_rollouts_lc.py`. Keep experiments on matching splits,
initial states, simulator versions, and requested-target success predicates.

## Local setup and checks

Use Python 3.10 for the GPU experiment environment. Install `requirements-sam.txt`
for perception/training; simulator workflows also need `requirements.txt`,
`robomimic==0.2.0`, and the pinned LIBERO checkout configured by
`scripts/libero/colab_runtime.py`. The notebooks perform this setup in an isolated
Python environment and explicitly configure headless rendering.

```sh
python -m pip install -r requirements-sam.txt
python -m pytest tests -q
```

The simulator-dependent audit tests require the simulator packages too. CPU unit
and mocked integration tests do not establish GPU speed or robot success. Keep
large datasets, checkpoints, caches, and transfer archives outside Git.

## Reproducing prior diagnostics

The [initial repair](docs/SAM_REPAIR_WORKFLOW.md) and
[ranking refinement](docs/SAM_GROUNDING_REFINEMENT.md) document failed experiments
and their unchanged validation gates. Retain them as evidence and reproducible
entry points; they are not the current training path. The DINO-box ablation is a
separate control experiment and does not approve any failed repair.

Small JSON summaries live in [results](results/README.md). Generated HTML reports,
new rollout videos, datasets, model weights and transfer archives remain local or
in Drive. Notebook outputs are cleared before committing.
