# Focused SAM-assisted ranking repair

Use `notebooks/refine_sam_grounding_colab.ipynb`. This updates the existing
workflow; it does not launch policy caching, training, or robot rollouts.
Preserve `grounding_repair_v1` and `grounding_refinement_v2` unchanged.

## Latest status: focused attempt completed and failed

SAM-masked CLIP v3 selected 6/16 correct boxes with mean target-mask IoU 0.388,
compared with 3/16 and 0.244 for expanded proposals. Four failures were repaired
and one correct selection regressed. Only milk passed the per-task screen, so no
method was frozen and independent validation did not run. Proposal recall remained
16/16. See the [saved summary](../results/perception_repair_v3/development_summary.json).

The instructions below preserve this experiment for reproduction. GPU results for
this development run are no longer pending. Further optimization is deferred;
complete the separate [DINO-box policy comparison](DINO_BOX_ABLATION.md) instead.

## Evidence from the completed 16-frame round

The JSON scores and all 16 HTML overlays were inspected. Recomputing the stored
score formula and argmax exactly reproduced every selection. No correct proposal
was removed by the existing basket-box filter. The expanded pool supplied a box
with IoU >= 0.5 in every frame; ranking selected one in only three.

| Method | Correct target boxes | Good proposal present | Mean target-mask IoU |
|---|---:|---:|---:|
| DINO-base highest confidence | 0/16 | 13/16 | 0.000 |
| Original CLIP selector | 2/16 | 13/16 | 0.157 |
| Square crops, same proposals | 2/16 | 13/16 | 0.166 |
| Expanded proposal pool | 3/16 | 16/16 | 0.244 |
| Expanded pool + confidence | 3/16 | 16/16 | 0.240 |
| Oracle boxes -> SAM | 16/16* | 16/16* | 0.938 |
| SAM-masked CLIP v3 | 6/16 | 16/16 | 0.388 |

*Oracle boxes come from simulator masks; perfect box hits are by construction.
These are perception metrics, not robot success rates. The v3 development results
were returned from Colab; local mocked tests alone do not establish accuracy.

| Target | Expanded-pool box hits | Mask IoU |
|---|---:|---:|
| Alphabet soup | 0/2 | 0.000 |
| BBQ sauce | 2/2 | 0.799 |
| Butter | 0/2 | 0.000 |
| Chocolate pudding | 1/2 | 0.810 |
| Cream cheese | 0/2 | 0.000 |
| Ketchup | 0/2 | 0.000 |
| Milk | 0/2 | 0.000 |
| Orange juice | 0/2 | 0.344 |

The overlays show basket fragments repeatedly selected for soup, butter and
cream cheese, as well as competing grocery objects and robot regions. The existing
box-IoU filter misses small subregions of the basket: a contained fragment can have
low IoU with the whole basket. Seven selected crops have negative target margins
(six are failures); choosing the least-negative score does not establish identity.
Correct proposals often score higher for other food labels or robot parts.

CLIP image/text features are L2-normalized before cosine scoring. The square-crop
code preserves aspect ratio and the complete crop through CLIP center cropping.
No ranking-index, score-formula, or normalization implementation error was found.
Background contamination, small native objects and semantic ambiguity remain
plausible contributors; the reports do not isolate their causal contributions.
Upscaling the existing 128x128 images would not recover lost detail. Changing
simulator resolution would change the observations, so it is not mixed into this
controlled comparison. The full 13-failure candidate-level check is saved in
`results/perception_repair_v3/ranking_diagnosis.json`.

## One fixed improvement

Keep the exact expanded DINO proposals. Segment every valid proposal with frozen
SAM (up to 60 per frame), sharing one image encoding and deduplicating identical
box decodes. A top-k shortlist using the failed CLIP rank would risk discarding
correct proposals, so no such shortlist is used.

1. Exclude empty/tiny predicted masks (<8 pixels), and masks for which >=70% of
   their pixels overlap the **predicted basket mask**. This addresses basket
   fragments without simulator identities, object locations or scene membership.
2. Replace background pixels with neutral RGB `[123,117,104]`. Tightly crop each
   predicted foreground, pad by 10%, and square-pad without distorting its aspect.
   Score these crops with the existing frozen CLIP model, object descriptions and
   distractor texts. Rank by target cosine similarity minus the strongest competing
   label. Do not add DINO confidence or the earlier image-area penalty.

The method keeps the chosen original DINO box and its corresponding SAM mask.
Reference masks are used only for scoring and the explicitly named oracle control.
No minimum CLIP margin is claimed to be calibrated; remaining semantic failures
are visible in the report. The containment filter can also reject a genuine target
if SAM merges it with the basket; this is a hypothesis to validate, not an assured fix.

The new implementation is diagnostic and is not registered with production cache
creation. A pass does not silently change the trained policy's perception contract.

## Run instructions

1. Open the updated `notebooks/refine_sam_grounding_colab.ipynb` in Colab with a GPU.
   Run setup cells in order. Upload the **newly built**
   `data/transfer/sam_project_source.tar.gz` into the archive-upload cell, not the
   notebook or the old archive. The current task already rebuilt this archive.
   If editing source again, run `python scripts/sam/package_source.py` locally.
2. In Section 1, leave `RANKING_FROM` pointing at
   `/content/drive/MyDrive/sam-experiments/repair/grounding_refinement_v2`.
   It must include `plan.json`, `development/report.json`, and each frame's
   `reference.npz`, `reference.json`, `proposals.json`, and overlay PNGs.
   JSON/HTML exports alone cannot replace these intermediate files.
   Output goes to the separate `repair/sam_masked_ranking_v3` folder.
3. Run Sections 2-4. Section 2 prints the existing metrics. Section 3 downloads SAM
   weights and records the fixed configuration/lineage. Section 4 runs the new
   16-frame comparison. It does **not** download datasets, install the simulator,
   rerun DINO or rerun the three measured control methods.
4. Download `sam_masked_ranking_v3/development/report.json` and `review.html`.
   Inspect the side-by-side strip and selected masked crop for each frame.
   The JSON contains target/basket metrics, per-task results, and
   `selection_changes`: `repaired`, `regressed`, `still_failed`, `still_correct`.
5. If incomplete, rerun only Section 4. If complete but failed, **stop** and send
   those two files. Do not freeze or proceed to validation.
6. Only if development passes and the images are sensible, set
   `DEVELOPMENT_REVIEWED = True` in Section 5 and run it. The script independently
   checks the unchanged gate before writing `frozen.json`.
7. Section 6 then installs the pinned simulator, downloads the eight training-task
   datasets, verifies their hashes, and tests the frozen method on the 64 reserved
   frames with original CLIP, expanded-pool and oracle controls. Send its separate
   `validation/report.json` and `validation/review.html`. Stop after review;
   failed/incomplete validation prohibits caching or retraining.

## Validation and resumption

Each task must have >=50% scorable frames, >=75% selected boxes with IoU >=0.5,
and mean target-mask IoU >=0.5. With two development frames per task, both boxes
must be correct. Thresholds are unchanged and are engineering screens, not robot
success guarantees. No failed run writes a fake frozen configuration.

The 16 development frames are exactly the previously inspected frames. The new
attempt retains the earlier 16 untouched validation demos (four frames each).
It rejects reuse if that earlier round has any partial or completed validation
samples, or if additional inspected reports require a fresh plan. Salad dressing
and tomato sauce remain excluded from tuning; all used demos must belong to the
shared training split. Do not rename directories to bypass these checks.

Completed frames resume automatically. SAM candidate predictions are saved before
CLIP, with atomic publication and SHA-256 verification. Identical masked crops
share CLIP score vectors; CLIP evaluates at most 16 distinct crops per call and
caches text features. SAM decodes one prompt at a time to bound GPU memory.
One-hour work limits are checked between frames and may overrun by one frame.
Use the same source archive and output folder after disconnecting. Changed
source/model/split inputs reject incompatible resumption.

## Verification and practical stopping point

Local tests cover masked foreground construction, basket-fragment rejection,
original-box retention, missing-mask handling, shared SAM encoding, intermediate
resumption/corruption checks, and a mocked full development -> freeze -> 64-frame
independent-validation run. They verify that reused development loads neither
DINO nor simulator observations and preserves the old control metrics exactly.

If this focused attempt fails, use the verified ranking failure and strong
oracle-box SAM segmentation as defensible project findings. An oracle-guided
policy experiment must remain a diagnostic ablation. Any later RGB/box/mask policy
comparison should use matched settings on a clearly stated, limited scope where
perception is independently reliable. Do not select favorable held-out outcomes,
claim benchmark success from these frames, or automatically launch another tuning
cycle. Grounding failures do not prove the sole cause of the control failures.
