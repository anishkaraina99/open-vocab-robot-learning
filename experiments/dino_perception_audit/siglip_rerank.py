"""Select DINO proposal crops using a frozen, independent SigLIP scorer."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, SiglipModel

from src.perception.grounding_refinement import square_crop

from .audit import box_iou
from .open_vocab_trajectory import BOX_THRESHOLD, MATCH_IOU
from .report import overlay, page, picture

MODEL = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
CANDIDATE_THRESHOLD = .05
MAX_CANDIDATES = 12
CROP_PADDING = .15
RULES = ("target_similarity", "generic_contrast", "rank_fusion")
NEGATIVES = ("a wicker basket", "a robot arm", "a tabletop", "an empty floor", "unidentifiable clutter")


def protocol():
    return dict(model=MODEL, revision=REVISION, candidate_threshold=CANDIDATE_THRESHOLD,
                max_candidates=MAX_CANDIDATES, crop_padding=CROP_PADDING, unmirror=True,
                negatives=list(NEGATIVES), rules=list(RULES), target_template="a photo of the {}",
                negative_template="a photo of {}")


def proposals(rows, basket):
    selected = []
    for candidate in sorted(rows, key=lambda row: -row["score"]):
        coords = candidate["box"]
        if candidate["score"] <= CANDIDATE_THRESHOLD:
            break
        if basket and box_iou(coords, basket) >= .70:
            continue
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            continue
        if any(box_iou(coords, row["box"]) >= .90 for row in selected):
            continue
        selected.append(candidate)
        if len(selected) == MAX_CANDIDATES:
            break
    return selected


class SiglipScorer:
    def __init__(self, device="cpu"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = SiglipModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
        self.model = self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def score(self, image, target, candidates):
        rgb = np.asarray(image)
        crops = [square_crop(rgb, row["box"], CROP_PADDING, (127, 127, 127))
                 .transpose(Image.Transpose.FLIP_LEFT_RIGHT) for row in candidates]
        texts = [f"a photo of the {target}"] + [f"a photo of {label}" for label in NEGATIVES]
        inputs = self.processor(images=crops, text=texts, padding="max_length", return_tensors="pt")
        logits = self.model(**inputs.to(self.device)).logits_per_image.cpu().numpy()
        return logits


def choose(candidates, logits):
    if not candidates:
        return dict.fromkeys(RULES)
    target = logits[:, 0]
    contrast = target - logits[:, 1:].max(axis=1)
    target_order = np.argsort(-target, kind="stable")
    target_ranks = np.argsort(target_order)
    dino_ranks = np.arange(len(target))
    fusion_order = np.lexsort((dino_ranks, dino_ranks + target_ranks))
    return dict(target_similarity=int(target_order[0]), generic_contrast=int(np.argmax(contrast)),
                rank_fusion=int(fusion_order[0]))


def development_cases(folder):
    detections = [(path.parent, json.loads(path.read_text()))
                  for path in sorted(folder.glob("*/detections.json"))]
    def frame_key(result):
        return result["input"]["demo"], result["input"]["frame"]

    baskets = {}
    for _, result in detections:
        if result["query"] == "basket":
            top = next(iter(result["detections"]), None)
            baskets[frame_key(result)] = (
                top["box_xyxy"] if top and top["score"] > BOX_THRESHOLD else None,
                result["verification"]["reference"]["box_xyxy"],
            )
    for directory, result in detections:
        if result["query"] == "basket":
            continue
        top = next(iter(result["detections"]), None)
        selected = top["box_xyxy"] if top and top["score"] > BOX_THRESHOLD else None
        basket, basket_ref = baskets[frame_key(result)]
        yield dict(sample="-".join(map(str, frame_key(result))), target=result["query"],
                   image=directory / "rgb.png", baseline_box=selected,
                   reference=result["verification"]["reference"]["box_xyxy"], basket=basket,
                   basket_ref=basket_ref, rows=[dict(box=r["box_xyxy"], score=r["score"])
                                                for r in result["detections"]])


def heldout_cases(folders):
    for folder in folders:
        baseline = json.loads((folder / "protocol.json").read_text())
        source = Path(baseline["frames"])
        renderer = json.loads((source / "config.json").read_text())
        if renderer["render_to_stored_corrected_flip_axes"] != [1]:
            raise ValueError("The crop unmirroring expects horizontally mirrored RGB frames.")
        for case in json.loads((folder / "summary.json").read_text())["trials"]:
            if case["input"] != "native 512":
                continue
            directory = folder / case["run"]
            details = json.loads((directory / "detections.json").read_text())
            target, basket = details["channels"]
            yield dict(sample=case["sample"], target=case["target"], image=directory / "rgb.png",
                       baseline_box=target["selected_box"], reference=target["reference"],
                       basket=basket["selected_box"], basket_ref=basket["reference"],
                       rows=target["proposals"])


def iou(box, reference):
    if reference is None:
        return None
    return float(box_iou(box, reference)) if box is not None else 0.0


def count_pairs(rows, rule):
    return sum(row[rule] >= MATCH_IOU and row["basket_iou"] >= MATCH_IOU for row in rows
               if row[rule] is not None and row["basket_iou"] is not None)


def format_iou(value):
    return f"{value:.2f}" if value is not None else "occluded"


def render_report(output, rows, rules, mode):
    columns = ("baseline_iou", "shortlist_dino_iou", *rules)
    targets = dict.fromkeys(row["target"] for row in rows)
    body = ('<p><a href="summary.csv">CSV</a> · <a href="protocol.json">Settings</a>. '
            'A match requires both the target and basket to reach IoU 0.50.</p>'
            '<table><tr><th>Target</th><th>Visible pairs</th><th>Target in shortlist</th>' +
            "".join(f"<th>{rule}</th>" for rule in columns) + "</tr>")
    for target in targets:
        subset = [row for row in rows if row["target"] == target]
        visible = sum(row["baseline_iou"] is not None and row["basket_iou"] is not None for row in subset)
        covered = sum((row["shortlist_iou"] or 0) >= MATCH_IOU for row in subset)
        body += f"<tr><td>{target}</td><td>{visible}</td><td>{covered}</td>" + "".join(
            f"<td>{count_pairs(subset, rule)}</td>" for rule in columns) + "</tr>"
    body += '</table><h2>Frame results</h2><table><tr><th>Frame</th><th>Target</th>'
    body += "".join(f"<th>{rule}</th>" for rule in columns) + "<th>Basket IoU</th></tr>"
    for row in rows:
        body += (f'<tr><td><a href="{row["run"]}/index.html">{row["sample"]}</a></td><td>{row["target"]}</td>' +
                 "".join(f"<td>{format_iou(row[key])}</td>" for key in columns) +
                 f'<td>{format_iou(row["basket_iou"])}</td></tr>')
    (output / "report.html").write_text(page(f"SigLIP open-vocabulary reranking · {mode}", body + "</table>"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("development", "heldout"), required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Rule chosen on development data.")
    args = parser.parse_args()
    if args.mode == "development":
        if len(args.input) != 1:
            parser.error("Use one development audit directory.")
        cases = development_cases(args.input[0])
        rules = RULES
    else:
        if not args.selection:
            parser.error("Provide the frozen --selection from the development run.")
        selected = json.loads(args.selection.read_text())
        if selected["protocol"] != protocol() or selected["chosen_rule"] not in RULES:
            parser.error("The frozen selection file does not match this protocol.")
        cases = heldout_cases(args.input)
        rules = (selected["chosen_rule"],)
    cases = list(cases)
    if not cases:
        parser.error("No completed case records matched the requested inputs.")
    torch.set_num_threads(4)
    if args.output.exists():
        raise FileExistsError(args.output)
    scorer = SiglipScorer()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(protocol(), indent=2))
    rows = []
    for index, case in enumerate(cases, 1):
        with Image.open(case["image"]) as file:
            image = file.convert("RGB")
        candidates = proposals(case["rows"], case["basket"])
        logits = scorer.score(image, case["target"], candidates) if candidates else []
        chosen = choose(candidates, logits)
        run = f"{index:02d}"
        folder = args.output / run
        folder.mkdir()
        row = dict(sample=case["sample"], target=case["target"], run=run,
                   baseline_iou=iou(case["baseline_box"], case["reference"]),
                   shortlist_dino_iou=iou(candidates[0]["box"] if candidates else None,
                                          case["reference"]),
                   basket_iou=iou(case["basket"], case["basket_ref"]),
                   shortlist_iou=(max((iou(candidate["box"], case["reference"])
                                      for candidate in candidates), default=0.0)
                                  if case["reference"] is not None else None))
        visible = []
        for rule in rules:
            match = chosen[rule]
            predicted = candidates[match]["box"] if match is not None else None
            row[rule] = iou(predicted, case["reference"])
            visible.append((rule, predicted))
        (folder / "scores.json").write_text(json.dumps(
            dict(candidates=candidates, logits=np.asarray(logits).tolist(), choices=chosen, metrics=row), indent=2))
        basket = [dict(rank=2, score=None, box_xyxy=case["basket"])] if case["basket"] else []
        body = '<p>Box 1 is the requested object. Box 2 is the basket.</p><div class="grid">'
        for name, box in (("baseline", case["baseline_box"]), *visible):
            target = [dict(rank=1, score=None, box_xyxy=box)] if box is not None else []
            overlay(image, target + basket, folder / f"{name}.png")
            body += picture(f"{name}.png", name.replace("_", " "))
        if case["reference"]:
            overlay(image, [], folder / "reference.png", reference=dict(box_xyxy=case["reference"]))
            body += picture("reference.png", "Target reference")
        body += '</div><p><a href="scores.json">Candidate scores</a></p>'
        (folder / "index.html").write_text(page(f'{case["sample"]} · {case["target"]}', body))
        rows.append(row)
        print(row, flush=True)
    if args.mode == "development":
        counts = {rule: count_pairs(rows, rule) for rule in rules}
        chosen_rule = max(counts, key=counts.get)
        (args.output / "selection.json").write_text(json.dumps(
            dict(protocol=protocol(), chosen_rule=chosen_rule, development_pair_counts=counts,
                 development_baseline_pairs=count_pairs(rows, "baseline_iou"), observed_frames=len(rows)), indent=2))
        print(f"Frozen rule {chosen_rule}. Development pair counts {counts}", flush=True)
    with (args.output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render_report(args.output, rows, rules, args.mode)


if __name__ == "__main__":
    main()
