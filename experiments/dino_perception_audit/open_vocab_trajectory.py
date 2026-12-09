"""Score the production Grounding DINO box path on saved trajectory states."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from src.perception.grounding_dino import GroundingDINO

from .audit import MODELS, box_iou
from .native_mujoco import OOD_OBJECTS
from .report import overlay, page, picture

BOX_THRESHOLD = .30
TEXT_THRESHOLD = .25
PROPOSAL_THRESHOLD = .02
MATCH_IOU = .50
INPUTS = {"stored 128": ("stored", "128"),
          "native 512": ("native_512", "512")}


def score_channel(name, reference, actual_box, confidence, proposals):
    selected_box = actual_box.tolist() if confidence > 0 else None
    row = dict(object=name, reference=reference, selected_box=selected_box,
               selected_score=float(confidence) if selected_box is not None else None,
               selected_iou=None, matching_rank=None, matching_score=None, proposals=proposals)
    if reference is None:
        return row
    row["selected_iou"] = float(box_iou(selected_box, reference)) if selected_box else 0.0
    for rank, proposal in enumerate(proposals, 1):
        if box_iou(proposal["box"], reference) >= MATCH_IOU:
            row["matching_rank"] = rank
            row["matching_score"] = proposal["score"]
            break
    return row


def summary_row(case):
    target, basket = case["channels"]
    both_visible = all(row["selected_iou"] is not None for row in (target, basket))
    pair = (all(row["selected_iou"] >= MATCH_IOU for row in (target, basket))
            if both_visible else None)
    return dict(sample=case["sample"], input=case["input"], target=target["object"],
                target_iou=target["selected_iou"], target_score=target["selected_score"],
                target_proposal_count=len(target["proposals"]),
                target_match_rank=target["matching_rank"], target_match_score=target["matching_score"],
                basket_iou=basket["selected_iou"], basket_score=basket["selected_score"],
                basket_match_rank=basket["matching_rank"], correct_pair=pair,
                elapsed_ms=case["elapsed_ms"], run=case["run"])


def rate_counts(rows):
    visible = [row for row in rows if row["correct_pair"] is not None]
    targets = [row for row in rows if row["target_iou"] is not None]
    baskets = [row for row in rows if row["basket_iou"] is not None]
    return dict(pairs=sum(row["correct_pair"] for row in visible), visible_pairs=len(visible),
                target_hits=sum(row["target_iou"] >= MATCH_IOU for row in targets),
                visible_targets=len(targets),
                target_proposals_002=sum(row["target_match_rank"] is not None for row in targets),
                target_proposals_005=sum((row["target_match_score"] or 0) > .05 for row in targets),
                target_proposals_030=sum((row["target_match_score"] or 0) > BOX_THRESHOLD for row in targets),
                basket_hits=sum(row["basket_iou"] >= MATCH_IOU for row in baskets),
                visible_baskets=len(baskets))


def save_reports(output, rows):
    grouped = {kind: {target: rate_counts([row for row in rows if row["input"] == kind and
                                         row["target"] == target])
                      for target in dict.fromkeys(row["target"] for row in rows if row["input"] == kind)}
               for kind in dict.fromkeys(row["input"] for row in rows)}
    (output / "summary.json").write_text(json.dumps(dict(counts=grouped, trials=rows), indent=2))
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    body = ('<p><a href="summary.csv">CSV</a> · <a href="summary.json">JSON</a> '
            '· <a href="protocol.json">Frozen settings</a></p>'
            '<p>Saved LIBERO trajectories with held-out target instructions. '
            'Selection uses the production detector '
            'at box threshold 0.30 and text threshold 0.25. References evaluate overlap at 0.50 IoU.</p>'
            '<table><tr><th>Input</th><th>Target</th><th>Target selected</th><th>Target in pool 0.30</th>'
            '<th>Target in pool 0.05</th>'
            '<th>Target in pool 0.02</th><th>Basket selected</th><th>Both selected</th></tr>')
    example = output / "same-frame-different-instructions.png"
    if example.is_file():
        body = picture(example.name, "Changing the instruction on one native frame") + body
    for kind, objects in grouped.items():
        for target, counts in objects.items():
            target_count = counts["visible_targets"]
            body += (f'<tr><td>{kind}</td><td>{target}</td>'
                     f'<td>{counts["target_hits"]}/{target_count}</td>'
                     f'<td>{counts["target_proposals_030"]}/{target_count}</td>'
                     f'<td>{counts["target_proposals_005"]}/{target_count}</td>'
                     f'<td>{counts["target_proposals_002"]}/{target_count}</td>'
                     f'<td>{counts["basket_hits"]}/{counts["visible_baskets"]}</td>'
                     f'<td>{counts["pairs"]}/{counts["visible_pairs"]}</td></tr>')
    body += ('</table><h2>Frame results</h2><table><tr><th>Frame</th><th>Input</th><th>Target</th>'
             '<th>Target IoU</th><th>Basket IoU</th><th>Target proposal rank at 0.02</th></tr>')
    for row in rows:
        overlaps = [f'{row[key]:.3f}' if row[key] is not None else 'occluded'
                    for key in ("target_iou", "basket_iou")]
        rank = row["target_match_rank"] or "no match"
        body += (f'<tr><td><a href="{row["run"]}/index.html">{row["sample"]}</a></td>'
                 f'<td>{row["input"]}</td><td>{row["target"]}</td>'
                 f'<td>{overlaps[0]}</td><td>{overlaps[1]}</td><td>{rank}</td></tr>')
    (output / "report.html").write_text(page("Open-vocabulary DINO on recorded trajectories", body + "</table>"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--target", action="append", choices=OOD_OBJECTS[:-1])
    parser.add_argument("--input", action="append", choices=INPUTS, dest="inputs")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, revision = MODELS["tiny"]
    target_names = args.target or OOD_OBJECTS[:-1]
    inputs = {kind: INPUTS[kind] for kind in (args.inputs or INPUTS)}
    frames = json.loads((args.frames / "frames.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(
        dict(model=model, revision=revision, device=args.device, target_prompts=target_names,
             basket_prompt="basket", box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
             proposal_threshold=PROPOSAL_THRESHOLD, match_iou=MATCH_IOU, frames=str(args.frames),
             samples=[sample["sample"] for sample in frames], inputs=inputs), indent=2))
    detector = GroundingDINO(model, args.device, BOX_THRESHOLD, TEXT_THRESHOLD, revision=revision)
    rows = []
    for sample in frames:
        for kind, (name, ref_size) in inputs.items():
            with Image.open(args.frames / sample["sample"] / f"{name}.png") as file:
                image = file.convert("RGB")
            refs = sample["reference_boxes"][ref_size]
            for target in target_names:
                prompts = (target, "basket")
                started = time.perf_counter()
                baseline, candidates = detector.predict_batch(
                    [np.asarray(image)], prompts, return_candidates=True,
                    candidate_threshold=PROPOSAL_THRESHOLD, max_candidates=900)
                elapsed_ms = (time.perf_counter() - started) * 1000
                boxes, confidences = baseline[0]
                scores = [score_channel(label, refs[label], coords, score, proposals)
                          for label, coords, score, proposals in zip(prompts, boxes, confidences, candidates[0])]
                folder = args.output / f'{len(rows) + 1:02d}'
                folder.mkdir()
                case = dict(sample=sample["sample"], input=kind, target=target,
                            elapsed_ms=round(elapsed_ms, 2), channels=scores, run=folder.name)
                (folder / "detections.json").write_text(json.dumps(case, indent=2))
                image.save(folder / "rgb.png")
                selected = [dict(rank=i, score=row["selected_score"], box_xyxy=row["selected_box"])
                            for i, row in enumerate(scores, 1) if row["selected_box"] is not None]
                overlay(image, selected, folder / "selected.png")
                for index, row in enumerate(scores, 1):
                    if row["reference"] is not None:
                        overlay(image, [], folder / f"reference-{index}.png",
                                reference=dict(box_xyxy=row["reference"]))
                detail = ("<p>1. Requested object. 2. Basket. "
                          '<a href="detections.json">Coordinates, scores and all retained proposals</a></p>'
                          '<div class="grid">' + picture("selected.png", "Production selection") +
                          "".join(picture(f"reference-{i}.png", f'{row["object"]} reference')
                                  for i, row in enumerate(scores, 1) if row["reference"] is not None) + "</div>")
                (folder / "index.html").write_text(page(f"{kind} · {sample['sample']} · {target}", detail))
                row = summary_row(case)
                rows.append(row)
                save_reports(args.output, rows)
                print(kind, sample["sample"], target, "target IoU",
                      f'{row["target_iou"]:.2f}' if row["target_iou"] is not None else "occluded",
                      "proposal rank", row["target_match_rank"], flush=True)


if __name__ == "__main__":
    main()
