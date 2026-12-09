"""Test frozen DINO crop confirmation on proposals saved by the trajectory audit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .audit import Detector, box_iou
from .report import overlay, page, picture

CROP_SIZE = 384
PADDING = .15
POOL_SIZE = 6
CANDIDATE_MIN = .05
CROP_MIN = .30
OVERLAP = .50


def shortlist(proposals, basket):
    chosen = []
    for row in proposals:
        if row["score"] <= CANDIDATE_MIN:
            break
        if basket and box_iou(row["box"], basket) >= .70:
            continue
        if any(box_iou(row["box"], other["box"]) >= .90 for other in chosen):
            continue
        chosen.append(row)
        if len(chosen) == POOL_SIZE:
            break
    return chosen


def crop_and_region(image, box):
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * PADDING, (y2 - y1) * PADDING
    low_x, low_y = max(0, int(np.floor(x1 - pad_x))), max(0, int(np.floor(y1 - pad_y)))
    high_x = min(image.width, int(np.ceil(x2 + pad_x)))
    high_y = min(image.height, int(np.ceil(y2 + pad_y)))
    crop = image.crop((low_x, low_y, high_x, high_y))
    side = max(crop.size)
    canvas = Image.new("RGB", (side, side), color=(123, 117, 104))
    left, top = (side - crop.width) // 2, (side - crop.height) // 2
    canvas.paste(crop, (left, top))
    region = [(x1 - low_x + left) / side, (y1 - low_y + top) / side,
              (x2 - low_x + left) / side, (y2 - low_y + top) / side]
    return canvas, region


@torch.inference_mode()
def confirm(detector, image, name, proposals, basket):
    candidates = shortlist(proposals, basket)
    if not candidates:
        return None, []
    crops, regions = zip(*(crop_and_region(image, row["box"]) for row in candidates))
    inputs = detector.processor(images=list(crops), text=[name + "."] * len(crops),
                                size={"shortest_edge": CROP_SIZE, "longest_edge": CROP_SIZE},
                                padding=True, return_tensors="pt").to(detector.device)
    results = detector.model(**inputs)
    pred_boxes = results.pred_boxes.cpu().numpy()
    scores = results.logits.sigmoid().amax(dim=-1).cpu().numpy()
    details = []
    for region, boxes, candidate_scores, row in zip(regions, pred_boxes, scores, candidates):
        half_size = boxes[:, 2:] / 2
        xyxy = np.concatenate((boxes[:, :2] - half_size, boxes[:, :2] + half_size), axis=1)
        xyxy = np.clip(xyxy, 0, 1)
        overlapping = np.flatnonzero([box_iou(candidate_box, region) >= OVERLAP for candidate_box in xyxy])
        support = float(candidate_scores[overlapping].max()) if len(overlapping) else 0.0
        details.append(dict(box=row["box"], full_image_score=row["score"], crop_support=support))
    top = max(details, key=lambda row: row["crop_support"])
    return (top if top["crop_support"] > CROP_MIN else None), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    detector = Detector("base", "cpu")
    protocol = dict(crop_model=detector.metadata["model_id"], revision=detector.metadata["revision"],
                    crop_size=CROP_SIZE, padding=PADDING, max_candidates=POOL_SIZE,
                    full_image_threshold=CANDIDATE_MIN, crop_threshold=CROP_MIN, crop_iou=OVERLAP)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    cases = [r for r in json.loads((args.baseline / "summary.json").read_text())["trials"]
             if r["input"] == "native 512"]
    rows = []
    for case in cases:
        source = args.baseline / case["run"]
        data = json.loads((source / "detections.json").read_text())
        target, basket = data["channels"]
        with Image.open(source / "rgb.png") as file:
            image = file.convert("RGB")
        selected, candidates = confirm(detector, image, target["object"], target["proposals"],
                                       basket["selected_box"])
        new_iou = (float(box_iou(selected["box"], target["reference"])) if selected else 0.0
                   ) if target["reference"] is not None else None
        row = dict(sample=case["sample"], target=case["target"], baseline_iou=case["target_iou"],
                   crop_iou=new_iou, crop_score=selected["crop_support"] if selected else None, run=case["run"])
        rows.append(row)
        folder = args.output / case["run"]
        folder.mkdir()
        (folder / "selection.json").write_text(json.dumps(dict(selected=selected, candidates=candidates), indent=2))
        visuals = []
        if selected:
            visuals.append(dict(rank=1, score=selected["crop_support"], box_xyxy=selected["box"]))
        if basket["selected_box"]:
            visuals.append(dict(rank=2, score=basket["selected_score"], box_xyxy=basket["selected_box"]))
        overlay(image, visuals, folder / "selected.png")
        print(row, flush=True)
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    body = ('<p>Frozen DINO Base independently scores each cropped proposal while the basket '
            'selection stays fixed. Both methods are scored on the same native 512-pixel frames. '
            '<a href="summary.csv">CSV</a> · <a href="protocol.json">Settings</a></p>')
    for target in sorted({row["target"] for row in rows}):
        subset = [row for row in rows if row["target"] == target and row["crop_iou"] is not None]
        old = sum((row["baseline_iou"] or 0) >= .50 for row in subset)
        new = sum(row["crop_iou"] >= .50 for row in subset)
        body += f"<p>{target} · Full-frame {old}/{len(subset)} · Crop reranking {new}/{len(subset)}</p>"
    body += '<div class="grid">'
    for row in rows:
        metric = f'IoU {row["crop_iou"]:.2f}' if row["crop_iou"] is not None else "occluded"
        body += picture(f'{row["run"]}/selected.png', f'{row["sample"]} · {row["target"]} · {metric}')
    body += "</div>"
    (args.output / "report.html").write_text(page("Open-vocabulary DINO crop reranking", body))


if __name__ == "__main__":
    main()
