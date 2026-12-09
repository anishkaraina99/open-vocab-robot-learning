"""Validate frozen detect-once perception at LIBERO's original trajectory rate."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from .audit import box_iou
from .native_mujoco import match_orientation, model_xml, object_mask, restore, box
from .report import page
from .siglip_rerank import protocol
from .tracking_benchmark import detection, draw_panel, load_detector, start_tracker, track

DEMO = "demo_17"
TRAIN = ("bbq sauce", "butter", "chocolate pudding", "cream cheese",
         "ketchup", "milk", "orange juice", "tomato sauce")
HELDOUT = ("alphabet soup", "salad dressing")
MATCH_IOU = .50


def build_protocol(selection):
    saved = json.loads(selection.read_text())
    if saved["protocol"] != protocol() or saved["chosen_rule"] != "target_similarity":
        raise ValueError("Expected the frozen SigLIP rule used in the prior tracking comparison.")
    return dict(selection=saved["chosen_rule"], siglip=protocol(),
                dino_id="IDEA-Research/grounding-dino-tiny",
                dino_revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
                initialize_at=0, target_selection_box_threshold=.05, text_threshold=.25,
                basket_box_threshold=.30, frame_stride=1, native_size=512, csrt="default",
                basket="fixed initial DINO box", reacquisition=False,
                training_targets=list(TRAIN), heldout_targets=list(HELDOUT), demo=DEMO,
                match_iou=MATCH_IOU)


class DetectOnce:
    """One episode of RGB-only perception, with fresh tracker state on reset."""
    def __init__(self, cv2, detector, scorer):
        self.cv2 = cv2
        self.detector = detector
        self.scorer = scorer
        self.tracker = None
        self.basket = None

    def reset(self, rgb, target, filename):
        image = Image.fromarray(rgb)
        self.basket = detection(self.detector, self.scorer, filename, image, "basket")
        selected = detection(self.detector, self.scorer, filename, image, target, self.basket)
        self.tracker = start_tracker(self.cv2, self.to_bgr(rgb), selected)
        return selected, self.basket

    def to_bgr(self, rgb):
        return self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)

    def update(self, rgb):
        attempted = self.tracker is not None
        selected = track(self.tracker, self.to_bgr(rgb)) if attempted else None
        if selected is None:
            self.tracker = None
        return selected, self.basket, attempted


def match(coords, reference):
    if reference is None:
        return None
    return float(box_iou(coords, reference)) if coords is not None else 0.0


def assign_identity(prediction, references):
    if prediction is None:
        return None
    scores = [(match(prediction, coords), label) for label, coords in references.items() if coords]
    if not scores:
        return None
    overlap, label = max(scores)
    return label if overlap >= MATCH_IOU else None


def unique_objects(xml):
    bodies = ET.fromstring(xml).iter("body")
    return [node.get("name")[:-7].replace("_", " ") for node in bodies
            if node.get("name", "").endswith("_1_main")]


def summarize(rows):
    initial, *later = rows
    visible = [row for row in later if row["target_iou"] is not None]
    baskets = [row for row in rows if row["basket_iou"] is not None]
    updates = [row["perception_ms"] for row in later if row["update_attempted"]]
    return dict(initial_target_iou=initial["target_iou"], initial_basket_iou=initial["basket_iou"],
                initialization_ms=initial["perception_ms"], visible_tracking_frames=len(visible),
                tracking_matches=sum(row["target_iou"] >= MATCH_IOU for row in visible),
                mean_tracking_iou=float(np.mean([row["target_iou"] for row in visible])) if visible else None,
                update_attempts=len(updates), tracker_reported_failures=sum(row["reported_loss"] for row in later),
                no_box_while_visible=sum(not row["target_box_returned"] for row in visible),
                first_missing_frame=next((row["frame"] for row in visible if not row["target_box_returned"]), None),
                identity_switches=sum(row["identity_switch"] for row in later),
                wrong_visible_identity_frames=sum(row["identity"] not in (None, row["target"]) for row in later),
                tracker_median_ms=float(np.median(updates)) if updates else None,
                tracker_p95_ms=float(np.percentile(updates, 95)) if updates else None,
                basket_matches=sum(row["basket_iou"] >= MATCH_IOU for row in baskets),
                visible_basket_frames=len(baskets),
                mean_basket_iou=float(np.mean([row["basket_iou"] for row in baskets])) if baskets else None,
                min_basket_vs_initial_ref_iou=min((row["basket_drift_iou"] for row in baskets
                                                   if row["basket_drift_iou"] is not None), default=None))


def load_scene(source, asset_dir, get_assets):
    with np.load(source / "trajectory.npz") as packed:
        states, stored, indices = (packed[name] for name in ("states", "stored_frames", "stored_indices"))
    metadata = json.loads((source / "source.json").read_text())
    xml = model_xml((source / "model.xml").read_text(), asset_dir, download=get_assets)
    return states, stored, indices, metadata, xml


def episode(mujoco, encoder, perception, source, destination, assets, get_assets):
    states, stored, indices, metadata, xml = load_scene(source, assets, get_assets)
    target = metadata["target"]
    labels = unique_objects(xml)
    if target not in labels or "basket" not in labels:
        raise ValueError(f"Expected {target} and basket in saved scene.")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    alignment = {}
    with mujoco.Renderer(model, 128, 128) as check:
        for index, raw in zip(indices, stored):
            mujoco.mj_resetData(model, data)
            restore(mujoco, model, data, states[index])
            check.update_scene(data, camera="agentview", scene_option=options)
            axes, errors = match_orientation(check.render(), raw[::-1, ::-1])
            if axes != (1,) or errors[axes] > 8:
                raise ValueError(f"Stored/native alignment failed for {target} frame {index}: {errors}")
            alignment[int(index)] = errors[axes]

    destination.mkdir(parents=True, exist_ok=False)
    fps = metadata["source_hz"]
    movie = encoder(str(destination / "tracking.mp4"), (1024, 578), fps=fps,
                    codec="libx264", macro_block_size=1,
                    output_params=["-movflags", "+faststart", "-crf", "22"])
    movie.send(None)
    rows, previous_identity, first_basket = [], None, None
    try:
        with mujoco.Renderer(model, 512, 512) as renderer:
            for index, state in enumerate(states):
                mujoco.mj_resetData(model, data)
                restore(mujoco, model, data, state)
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data, camera="agentview", scene_option=options)
                rgb = np.ascontiguousarray(renderer.render()[:, ::-1])
                start = time.perf_counter()
                if index == 0:
                    target_box, basket_box = perception.reset(rgb, target, source / "source.json")
                    attempted = False
                else:
                    target_box, basket_box, attempted = perception.update(rgb)
                elapsed = (time.perf_counter() - start) * 1000
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera="agentview", scene_option=options)
                segmentation = renderer.render()[:, ::-1]
                refs = {name: box(object_mask(mujoco, model, segmentation, name)) for name in labels}
                if index == 0:
                    first_basket = refs["basket"]
                identity = assign_identity(target_box, refs)
                switched = bool(identity is not None and previous_identity is not None and
                                identity != previous_identity)
                if identity is not None:
                    previous_identity = identity
                target_iou = match(target_box, refs[target])
                basket_iou = match(basket_box, refs["basket"])
                rows.append(dict(frame=index, target=target, target_iou=target_iou, basket_iou=basket_iou,
                                 target_box_returned=target_box is not None, update_attempted=attempted,
                                 reported_loss=attempted and target_box is None, identity=identity,
                                 identity_switch=switched, perception_ms=elapsed,
                                 basket_drift_iou=match(first_basket, refs["basket"])))
                image = Image.fromarray(rgb)
                canvas = Image.new("RGB", (1024, 578), "#182537")
                title = f"{target} | detect once + CSRT"
                outcome = "target hidden" if target_iou is None else f"target IoU {target_iou:.2f}"
                draw_panel(canvas, image, 0, title, target_box, basket_box, outcome, index)
                draw_panel(canvas, image, 512, "Simulator reference", refs[target], refs["basket"],
                           "evaluation only", index)
                movie.send(canvas.tobytes())
    finally:
        movie.close()
    with (destination / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(metadata, native_alignment_mae=alignment, frames=len(rows), **summarize(rows))
    (destination / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"{target}: init IoU {result['initial_target_iou']}, "
          f"tracking {result['tracking_matches']}/{result['visible_tracking_frames']}, "
          f"switches {result['identity_switches']}", flush=True)
    return result


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"


def report(output, results, split):
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    body = ('<p><a href="summary.csv">CSV</a> · <a href="protocol.json">Frozen settings</a></p>'
            '<p>Native 512-pixel rendering of saved expert states at the original rate. '
            'The detector initializes the CSRT target once. The basket box remains fixed. '
            'Simulator references are evaluated after prediction. An identity switch requires '
            'the box to match a different named scene object at IoU ≥ 0.50. '
            'Tracking latency excludes rendering and video encoding.</p>'
            '<table><tr><th>Object</th><th>Initial target IoU</th><th>Tracked visible frames</th>'
            '<th>Mean target IoU</th><th>CSRT losses</th><th>Identity switches</th>'
            '<th>Wrong identity frames</th><th>Median update ms</th><th>Fixed basket matches</th></tr>')
    for row in results:
        slug = row["target"].replace(" ", "-")
        values = (fmt(row["initial_target_iou"]),
                  f'{row["tracking_matches"]}/{row["visible_tracking_frames"]}',
                  fmt(row["mean_tracking_iou"]), row["tracker_reported_failures"],
                  row["identity_switches"], row["wrong_visible_identity_frames"],
                  fmt(row["tracker_median_ms"], 1),
                  f'{row["basket_matches"]}/{row["visible_basket_frames"]}')
        body += (f'<tr><td><a href="#{slug}">{row["target"]}</a></td>' +
                 "".join(f"<td>{value}</td>" for value in values) + "</tr>")
    body += "</table>"
    for row in results:
        slug = row["target"].replace(" ", "-")
        body += (f'<h2 id="{slug}">{row["target"]} · {row["demo"]}</h2>'
                 f'<p><a href="{slug}/tracking.mp4">MP4</a> · '
                 f'<a href="{slug}/frames.csv">Frame measurements</a></p>'
                 f'<video controls preload="metadata" style="width:100%" src="{slug}/tracking.mp4"></video>')
    (output / "report.html").write_text(page(f"Full-rate tracking validation · {split}", body))


def main():
    import cv2
    import imageio_ffmpeg
    import mujoco
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("training", "heldout"), required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("data/libero-render-assets"))
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--training-result", type=Path)
    parser.add_argument("--download-assets", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = build_protocol(args.selection)
    if args.split == "heldout":
        if not args.training_result:
            parser.error("Provide the completed training-task result before evaluating held-out tasks.")
        training = json.loads((args.training_result / "summary.json").read_text())
        if json.loads((args.training_result / "protocol.json").read_text()) != settings:
            raise ValueError("The held-out settings must exactly match the training-task run.")
        if {row["target"] for row in training} != set(TRAIN):
            raise ValueError("Complete all eight training-task trajectories before the held-out pass.")
    targets = TRAIN if args.split == "training" else HELDOUT
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(json.dumps(settings, indent=2))
    detector, scorer = load_detector()
    perception = DetectOnce(cv2, detector, scorer)
    results = []
    for target in targets:
        slug = target.replace(" ", "-")
        source = args.samples / slug
        metadata = json.loads((source / "source.json").read_text())
        if metadata["target"] != target or metadata["demo"] != DEMO:
            raise ValueError(f"Unexpected sample identity for {target}.")
        result = episode(mujoco, imageio_ffmpeg.write_frames, perception, source,
                         args.output / slug, args.assets, args.download_assets)
        results.append(result)
        report(args.output, results, args.split)


if __name__ == "__main__":
    main()
