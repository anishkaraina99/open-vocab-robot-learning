# Grounding DINO perception audit

This experiment scores the frozen detector on LIBERO RGB frames stored in HDF5. The
audit records every decoder query above the box threshold, ordered by the maximum
token score. The text threshold controls decoded phrase labels. It can yield an
empty phrase for a retained box. Joint-query phrase rankings use mean sigmoid
scores over the corresponding non-delimiter tokens within the retained pool.

## Pick a Python environment

From the repository root, activate an isolated Python environment with PyTorch
and torchvision installed as a compatible pair, then install the audit dependencies.

```sh
python -m pip install -r experiments/dino_perception_audit/requirements.txt
export HF_HUB_CACHE="$PWD/checkpoints/huggingface"
python scripts/libero/download_object.py --tasks pick_up_the_alphabet_soup_and_place_it_in_the_basket
```

This Mac uses `.venv-dino-audit/bin/python`, which reuses the Apple Silicon
`openvocab-arm` Conda environment's PyTorch 2.11.0 and torchvision 0.26.0.
Transformers 4.46.3 matches the perception branch. The audit defaults to CPU and
pins each model's Hugging Face revision. Once the weights are cached, set
`HF_HUB_OFFLINE=1` for offline use.

## Try prompts in the viewer

```sh
export HF_HUB_CACHE="$PWD/checkpoints/huggingface"
export HF_HUB_OFFLINE=1
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.audit --mode serve \
  --model tiny --device cpu \
  --image data/dino_perception_audit/frames/demo_3-0/corrected_rgb.png \
  --references experiments/dino_perception_audit/alphabet_soup_references.json
```

Open <http://127.0.0.1:8765/>. Enter a prompt and adjust the box threshold, text
threshold, or overlay count. The viewer keeps one model in memory for the
session. Use period-separated phrases for a joint query, for example
`alphabet soup. basket`. Stop the viewer with Ctrl+C. Start another session with
`--model base`, `--image /path/to/rgb.png`, or
`--dataset /path/to/task.hdf5 --demo demo_3 --frame 109`. For a one-off CLI run,
omit `--mode serve` and pass one or more `--query` values.
`--target "alphabet soup"` scores a custom synonym against the soup reference
when the input pixels match an annotated frame.

HDF5 frames default to the repository's 180° correction. PNG inputs default to
their existing orientation. Use `--orientation raw` on HDF5 to reproduce the
stored-orientation run. The per-query output saves the exact input pixels, original
pixels, overlays, a crop for each retained nonempty box, and `detections.json`.
Coordinates are pixel `[x1, y1, x2, y2]` in the detector input. CLI and viewer
sessions write to unique folders under `data/dino_perception_audit` by default.
Use `--output` for an explicit new path.

## Repeat the initial sweep

```sh
export HF_HUB_CACHE="$PWD/checkpoints/huggingface"
refs=experiments/dino_perception_audit/alphabet_soup_references.json
output=data/dino_perception_audit/repeat-01
for model in tiny base; do
  .venv-dino-audit/bin/python -m experiments.dino_perception_audit.audit \
    --mode sweep --model "$model" --visible milk --references "$refs" \
    --output "$output/$model"
done
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.report "$output"
```

Use `--frames-dir data/dino_perception_audit/frames` to repeat from the extracted,
hash-checked PNGs. Run `--mode extract --output PATH` to prepare that folder from
HDF5. The sweep uses demo_3 frame 0 for the threshold, prompt, model, separate
versus joint, and orientation comparisons. It also checks the plain and generic
prompts on demo_3 frame 109 and demo_1 frame 0.

Reference boxes are manual annotations matched by the exact RGB digest. The blue
soup can on the first and late demo_3 frames was cross-checked against Zuzi's
accepted proposal locations. The annotations do not assume the stored RGB and
earlier simulator-rendered RGB are pixel-identical. A retained box counts as a
match at IoU ≥ 0.50. References are consulted only after predictions are scored.
The milk query is a visual inspection case. The dataset's BDDL confirms milk is
in this scene, and the audit leaves its box identity for manual review.

## Native 128×128, 256×256, and 512×512 rendering

Use a separate Linux environment with a working EGL renderer and the branch's
pinned simulator versions. Install `libegl1 libgl1 libgles2` through the OS package
manager on a fresh Colab or Debian image. From the audit checkout, and after
setting up Grounding DINO as above, install the simulator dependencies separately.

```sh
python -m pip install 'numpy==1.26.4' 'robosuite==1.4.0' 'mujoco==3.3.0' \
  'bddl==1.0.1' 'gym==0.26.2' 'robomimic==0.2.0' 'matplotlib==3.10.9' \
  'opencv-python==4.11.0.86' 'easydict==1.14' 'PyYAML==6.0.3' 'hydra-core==1.3.2' \
  'cloudpickle==3.1.2' 'einops==0.8.2' 'termcolor==3.3.0' 'future==1.0.0'
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
git -C ../LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
export PYTHONPATH="$(cd ../LIBERO && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$PWD/.libero-config"
python - <<'PY'
import json
import os
from pathlib import Path
root = Path("../LIBERO/libero/libero").resolve()
config = Path(os.environ["LIBERO_CONFIG_PATH"])
config.mkdir(exist_ok=True)
path = config / "config.yaml"
if not path.exists():
    path.write_text(json.dumps(dict(
        benchmark_root=str(root), bddl_files=str(root / "bddl_files"),
        init_states=str(root / "init_files"), assets=str(root / "assets"),
        datasets=str(Path("data/libero").resolve()))))
PY
python -m experiments.dino_perception_audit.render_native \
  --demo demo_3 --frame 0 --infer --device cpu \
  --output data/dino_perception_audit/native-demo3-frame0
```

The script restores the saved state and recorded model XML where available, then
renders each resolution directly through the simulator. It records state and RGB
digests and compares the native 128 frame with the stored frame, including the
alternative orientation. Review that alignment before transferring any annotations
across resolutions. The `--infer` flag applies one detector to the stored 128
frame, the three native frames, and two explicitly labeled bicubic controls. The
higher-resolution test makes no changes to the existing ResNet input.

## Task-level RGB perception

The task viewer accepts an instruction such as
`Pick up the alphabet soup and place it in the basket` or `Put the milk in the basket`.
The separate RGB model supports alphabet soup, milk, butter, cream cheese and basket.
It returns at most one box for each requested role and exposes no boxes for unrelated
objects. The model was trained for this known LIBERO asset inventory. Free-form
new object names and arbitrary real-world scenes are outside its tested scope.

```sh
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.task_perception \
  --mode serve --weights checkpoints/libero-task-perception/synthetic-v1.pt \
  --image data/dino_perception_audit/native-development/demo_3-0/native_512.png \
  --output "data/dino_perception_audit/task-viewer-$(date +%s)"
```

Open <http://127.0.0.1:8767/>. Use `--image` to start the viewer from another RGB
image. Omit `--image` and use `--demo demo_3 --frame 0` for a stored HDF5 frame.
Use `--instruction "Put the milk in the basket"` in place of `--mode serve`
to save a single prediction and its PNG overlay.

The direct MuJoCo renderer uses saved model XML, saved time/position/velocity
states, the pinned LIBERO visual assets, and the installed robosuite robot meshes.
It generates native 128, 256, and 512 pixel observations. Before scoring stored
frames, it checks the rendered 128 pixel camera orientation and pixel alignment
against each stored image. The separate native RGB renders use their own instance
references. The stored-reference comparison uses aligned 128 pixel simulator
boxes as a proxy because the stored and restored RGB pixels can differ slightly.

```sh
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.native_mujoco \
  --download-assets --output data/dino_perception_audit/native-development
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.native_mujoco \
  --split evaluation --output data/dino_perception_audit/native-evaluation
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.synthetic_objects \
  --output data/dino_perception_audit/synthetic-objects
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.task_perception \
  --mode train --training-data data/dino_perception_audit/synthetic-objects/training.npz \
  --weights checkpoints/libero-task-perception/synthetic-v1.pt --epochs 16
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.task_perception \
  --mode evaluate --weights checkpoints/libero-task-perception/synthetic-v1.pt \
  --references data/dino_perception_audit/native-evaluation \
  --output data/dino_perception_audit/task-evaluation
```

The randomized training scenes are derived from episodes 0–4 and use synthetic
instance labels. Evaluation uses episodes 5, 9, 14, 23, 35, and 44. The trained
detector receives only RGB at inference. The task supplies the requested names.
The detector uses a 128-pixel working image and maps boxes back to the source RGB
size for display.
No saved states, simulator labels, pixel locations, or DINO proposals enter the
prediction. There are no policy rollouts or policy training in these commands.
`scipy` is required for connected components in the task detector, and `mujoco`
and `robosuite` are required for the rendering commands.

## Open-vocabulary DINO on recorded trajectories

This test uses the production Grounding DINO wrapper with frozen Tiny weights.
It runs the target and basket separately at the production thresholds while also
recording the lower-confidence proposal pool. It gives the detector only the
frame and text prompts. The simulator boxes are evaluated after the predictions.

```sh
.venv-dino-audit/bin/python -m experiments.dino_perception_audit.native_mujoco \
  --split ood --output data/dino_perception_audit/native-ood-trajectories
HF_HUB_CACHE="$PWD/checkpoints/huggingface" HF_HUB_OFFLINE=1 \
  .venv-dino-audit/bin/python -m experiments.dino_perception_audit.open_vocab_trajectory \
  --frames data/dino_perception_audit/native-ood-trajectories \
  --output data/dino_perception_audit/open-vocab-trajectory-test
```

The frames sample the beginning, middle, and end of three alphabet-soup
demonstrations. Salad dressing and tomato sauce are project-held-out target
instructions tested on these shared scenes. The recorded motion follows the
alphabet-soup instruction. These results measure perception along recorded
motion on held-out object identities in this scene, without taking robot actions.

To test crop reranking from the already-saved native DINO proposals, run:

```sh
HF_HUB_CACHE="$PWD/checkpoints/huggingface" HF_HUB_OFFLINE=1 \
  .venv-dino-audit/bin/python -m experiments.dino_perception_audit.crop_rerank \
  --baseline data/dino_perception_audit/open-vocab-trajectory-test \
  --output data/dino_perception_audit/open-vocab-crop-rerank
```

The crop experiment uses frozen DINO Base on six shortlisted crops and leaves the
basket unchanged. It scores the same native frames as the full-frame comparison.
Treat it as a paired diagnostic. The learned RGB-only detector is a closed-set
control and is independent of both Grounding DINO runs.

## Independent SigLIP crop ranking

The pinned `google/siglip-base-patch16-224` model independently scores the crops
of DINO target proposals. Both pretrained models stay frozen. The target prompt
is the requested object name, and the production basket selection is reused.
The development stage chooses among target similarity, contrast with generic
distractors, and rank fusion with DINO. This choice is written before any
held-out scene scoring. The stored model weights and output folders are Git-ignored.

```sh
export HF_HUB_CACHE="$PWD/checkpoints/huggingface"
audit=data/dino_perception_audit
python -m experiments.dino_perception_audit.siglip_rerank --mode development \
  --input "$audit/other-objects-native-dino" --output "$audit/siglip-development"
python scripts/libero/download_object.py --tasks \
  pick_up_the_salad_dressing_and_place_it_in_the_basket \
  pick_up_the_tomato_sauce_and_place_it_in_the_basket
for target in "salad dressing" "tomato sauce"; do
  slug=$(printf '%s' "$target" | tr ' ' _)
  python -m experiments.dino_perception_audit.native_mujoco --download-assets \
    --split heldout-task \
    --dataset "data/libero/libero_object/pick_up_the_${slug}_and_place_it_in_the_basket_demo.hdf5" \
    --output "$audit/native-heldout-$slug"
  python -m experiments.dino_perception_audit.open_vocab_trajectory \
    --frames "$audit/native-heldout-$slug" --target "$target" --input "native 512" \
    --output "$audit/dino-heldout-$slug"
done
python -m experiments.dino_perception_audit.siglip_rerank --mode heldout \
  --selection "$audit/siglip-development/selection.json" \
  --input "$audit/dino-heldout-salad_dressing" --input "$audit/dino-heldout-tomato_sauce" \
  --output "$audit/siglip-heldout"
```

Use the audit Python environment for these commands. The held-out examples are
the beginning and midpoint of Bella's five recorded evaluation episodes per task,
now rendered in their own task scenes at native 512. No held-out frame is used to
choose the scoring rule. A correct pair requires target and basket box IoU at
least 0.50 each.

## Tracking comparison videos

This experiment uses recorded tomato-sauce and milk trajectories, both training
tasks under the revised split. Alphabet soup and salad dressing are excluded from
this tracking comparison. The inputs, tracker settings, and inherited SigLIP rule
are frozen for the run. The existing SigLIP rule was selected before the split
changed, including earlier development views of alphabet soup, so those earlier
views cannot count as unseen evidence under the revised split.

Install `opencv-contrib-python-headless==4.11.0.86` and `imageio-ffmpeg` in the
audit environment for CSRT and H.264 video export. Download only the required task
files if they are missing. Then render the recorded states and compare the boxes.
The checked-in `tracking_diagnostic_selection.json` reproduces the historical
rule directly. Set `HF_HUB_OFFLINE=1` after the pinned model weights are cached.

```sh
python scripts/libero/download_object.py --tasks \
  pick_up_the_tomato_sauce_and_place_it_in_the_basket \
  pick_up_the_milk_and_place_it_in_the_basket
audit=data/dino_perception_audit
for demo in demo_0 demo_2; do
  python -m experiments.dino_perception_audit.tracking_benchmark render \
    --target "tomato sauce" --demo "$demo" --stride 5 \
    --download-assets --output "$audit/tracking-frames-tomato-$demo"
done
python -m experiments.dino_perception_audit.tracking_benchmark render \
  --target milk --demo demo_0 --stride 5 --download-assets \
  --output "$audit/tracking-frames-milk-demo_0"
HF_HUB_CACHE="$PWD/checkpoints/huggingface" \
  python -m experiments.dino_perception_audit.tracking_benchmark compare \
  --clip "$audit/tracking-frames-tomato-demo_0" \
  --clip "$audit/tracking-frames-milk-demo_0" \
  --clip "$audit/tracking-frames-tomato-demo_2" \
  --selection experiments/dino_perception_audit/tracking_diagnostic_selection.json \
  --output "$audit/tracking-comparison"
```

The three methods receive the same sampled native 512 frames. They share the same
first-frame basket detection because this tests target tracking with a fixed
camera. The tracker-only method uses the first predicted target box. The hybrid
also checks DINO + SigLIP about once a second and attempts reacquisition when
CSRT reports a failure. A visible pair passes when both boxes reach IoU ≥ 0.50.
The simulator boxes appear only in the evaluation panel. No weights or training
caches are created. The MP4s show recorded expert motion with perception
overlays, without taking new actions in simulation.

The ablation notebook and policy runner still use their existing detector. For
policy training, add a shared stateful selection path for cache generation and
live inference, reset it at episode boundaries, and record the same image size,
initialization, refresh rules, and missing-box behavior in both. Select those
settings using training-task examples before final testing on untouched held-out
episodes. Generate new feature caches and train matching policy weights only
after verifying agreement between the cache and live paths.

## Full-rate validation on the revised split

This check samples `demo_17` once per task, including eight training tasks and two
held-out tasks. The tracker receives every recorded frame. The first target and
basket boxes come from the frozen detector; the basket stays fixed and CSRT
updates only the target. The held-out step requires a completed training-task
report with identical settings. Neither pass adapts the detector or tracker.

To limit disk use, the sampling tool extracts the recorded states, model XML, and
three alignment RGB frames for one demonstration from a local HDF5 or the pinned
official HDF5 byte ranges. It stores the source URL and file revision for those
range reads. Use the audit environment and its tracking/video dependencies.

```sh
audit=data/dino_perception_audit
selection=experiments/dino_perception_audit/tracking_diagnostic_selection.json
for target in "bbq sauce" butter "chocolate pudding" "cream cheese" ketchup milk \
  "orange juice" "tomato sauce" "alphabet soup" "salad dressing"; do
  slug=$(printf '%s' "$target" | tr ' ' -)
  python -m experiments.dino_perception_audit.trajectory_sample \
    --target "$target" --demo demo_17 --output "$audit/fullrate-verified-samples/$slug"
done
HF_HUB_CACHE="$PWD/checkpoints/huggingface" \
  python -m experiments.dino_perception_audit.validate_tracking --split training \
  --samples "$audit/fullrate-verified-samples" --selection "$selection" --download-assets \
  --output "$audit/fullrate-training"
HF_HUB_CACHE="$PWD/checkpoints/huggingface" \
  python -m experiments.dino_perception_audit.validate_tracking --split heldout \
  --samples "$audit/fullrate-verified-samples" --selection "$selection" --download-assets \
  --training-result "$audit/fullrate-training" --output "$audit/fullrate-heldout"
```

The full-rate reports separate first-frame detection from subsequent tracking.
Tracking misses include visible frames where a prediction is absent or its IoU
is below 0.50. The identity-switch metric counts a change between matched named
object identities; a box on an unmatched region still counts as a localization
miss. Latency measures the local detector initialization and individual tracker
updates, excluding image rendering, reference extraction, and video writing.
The basket comparison tests the fixed box against each frame's simulator
reference. The closed-loop policy code remains on its existing perception path.
