# Shared 60-pair SAM rollout evaluation

Use `notebooks/evaluate_sam_ood_colab.ipynb` after training the experiment 5 policy.
Build the current archive with `python scripts/sam/package_source.py`, then upload
both the notebook and `data/transfer/sam_project_source.tar.gz` to regular Colab.
The checkpoint path defaults to the completed OOD run in Drive.

## Protocol source and alignment

`configs/ood_experiments/scene_targets.json` copies the three scene/object mapping
constants exactly from `origin/language-guidance` commit `7726f45`,
`scripts/libero/evaluate_rollouts_lc.py`. The new SAM evaluator uses:

- The same 10 scenes, six requested objects per scene, and five test-demo initial
  simulator states per scene from `experiment_5.json`: 300 episodes.
- Named scene lookup rather than relying on LIBERO's internal task ordering.
- Maximum 400 steps, seed 0, 512-pixel render, 128-pixel policy input using OpenCV
  INTER_AREA and the existing 180-degree policy orientation.
- Stored demo robot state for step zero, live robot state afterward. Initial
  reconstruction mismatch is logged, matching the shared baseline warning behavior.
- The same native LIBERO `In` success predicate, with the goal target replaced by
  the requested object and restored afterward. The original scene goal does not
  determine success for a different requested target.
- Checkpoint language embeddings and DINO prompts selected by requested object,
  independently of scene. Checkpoint robot-state statistics remain unchanged.

SAM processes new simulator frames online. Demonstration caches cannot replace
these observations. No training or mask-cache generation is performed.

The notebook pins official LIBERO revision
`8f1084e3132a39270c3a13ebe37270a43ece2a01` and uses this repo's simulator dependency
pins. Confirm simulator versions across models and LIBERO revision before a final
comparison; the baseline evaluator does not specify their installed revision.
Upstream references:
[environment wrapper](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/env_wrapper.py),
[LIBERO setup](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/setup.py).

## Smoke test and resumption

1. Install dependencies, mount Drive, locate the eight-task checkpoint, download
   original data and SAM weights. No perception-cache restoration is needed.
2. Run the separate five-step smoke case and inspect the video and warnings.
   This is an integration check, not a performance result. Simulator errors must
   be resolved before starting the 300-case evaluation.
3. Set `REVIEWED_SMOKE = True`. Start with `MAX_NEW_EPISODES = 1` for one actual
   400-step episode and measure its duration. Its result counts toward the 300.
4. Set `MAX_NEW_EPISODES = None` and rerun for approximately three hours per session.
5. After reconnection, rerun setup with the same archive/settings and output path.
   Completed episodes are skipped. An unfinished episode is retried, never counted
   as failure. Training and offline MSE evaluation do not need to be rerun.

Default results live under the original training directory:
`rollouts_60_pairs_<source-hash>/`. The historical `rollouts_60_pairs_v1/` is
preserved; use its original source archive to resume it. Each completed episode is written and read back for
verification on Drive. The protocol manifest binds checkpoint, data/BDDL hashes,
software versions, split and source to the run. Changed settings are rejected.
Do not run two notebook sessions against the same output folder.

Optional SAM videos include both
initial demo and target, so different initial states cannot overwrite each other.
Full runs disable videos by default to reduce storage; the smoke test records one.

## Metrics

For experiment 5, expected episode counts are:

| Group | Episodes |
|---|---:|
| Familiar scene and familiar target (`id`) | 195 |
| New scene and familiar target (`scene_ood`) | 45 |
| Familiar scene and unseen-as-target object (`object_ood`) | 45 |
| New scene and unseen-as-target object (`combined_ood`) | 15 |

`id_subsets` separates the 40 demonstrated scene–target trials from the 155 trials
with new pairings of familiar scenes and targets. The combined `id` group follows
the team's proposed definition; do not imply all its pairs were demonstrated.

The summary also reports each of the 60 pairs separately (five trials each),
completed/expected counts, successes and success rate. Partial rates cover only
completed trials. Never interpret missing trials as failures or compare a partial
suite against another model's full suite. Object OOD means unseen as a training
manipulation target; the object may have appeared as a distractor or in pretraining.

## Validation status

Automated tests cover case counts/initial-state mapping, target-specific predicate
restoration, target-instruction routing, first/live robot-state routing, action
clipping, partial-session resumption and success aggregation. Offline training
regressions also pass. The local environment has no LIBERO installation or CUDA;
the full simulator/GPU path and actual success rates are not validated locally.
After perception repair, repeat the smoke test before expanding evaluation.

## LIBERO import path

The notebook explicitly adds the LIBERO checkout to `ENV["PYTHONPATH"]` before
launching subprocesses. An editable install can report success without exposing
LIBERO's outer namespace package. Changing only the notebook kernel's `sys.path`
does not repair the isolated Python subprocess used by `run()`.
