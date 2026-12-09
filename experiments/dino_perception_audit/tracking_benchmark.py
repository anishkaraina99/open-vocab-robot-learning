"""Compare open-vocabulary detection and tracking on recorded LIBERO trajectories."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audit import DATASET, box_iou
from .native_mujoco import box, match_orientation, model_xml, object_mask, restore
from .report import page

CONTROL_HZ = 20
METHODS = ("frame_detection", "track_once", "track_recheck")
TITLES = ("DINO + SigLIP", "Detect once + CSRT", "CSRT + recheck")
TRAINING_TARGETS = ("tomato sauce", "milk")
IOU_THRESHOLD = .50


def render(args):
    import mujoco

    filename = f'pick_up_the_{args.target.replace(" ", "_")}_and_place_it_in_the_basket_demo.hdf5'
    dataset = args.dataset_dir / filename
    args.output.mkdir(parents=True, exist_ok=False)
    with h5py.File(dataset) as file:
        demo = file[f"data/{args.demo}"]
        states = demo["states"]
        indices = sorted(set(range(0, len(states), args.stride)) | {len(states) - 1})
        xml = model_xml(demo.attrs["model_file"], args.assets, download=args.download_assets)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        options = mujoco.MjvOption()
        options.geomgroup[0] = 0
        state = states[0]
        restore(mujoco, model, data, state)
        stored = demo["obs/agentview_rgb"][0][::-1, ::-1]
        with mujoco.Renderer(model, 128, 128) as aligned:
            aligned.update_scene(data, camera="agentview", scene_option=options)
            axes, errors = match_orientation(aligned.render(), stored)
        if axes != (1,) or errors[axes] > 8:
            raise ValueError(f"Unexpected agentview orientation or alignment: {errors}")

        rows = []
        with mujoco.Renderer(model, 512, 512) as renderer:
            for index in indices:
                mujoco.mj_resetData(model, data)
                restore(mujoco, model, data, states[index])
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data, camera="agentview", scene_option=options)
                rgb = np.ascontiguousarray(np.flip(renderer.render(), axes))
                image_path = f"frame-{index:04d}.png"
                Image.fromarray(rgb).save(args.output / image_path)
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera="agentview", scene_option=options)
                labels = np.flip(renderer.render(), axes)
                references = {target: box(object_mask(mujoco, model, labels, target))
                              for target in (args.target, "basket")}
                rows.append(dict(index=index, image=image_path, references=references))
        metadata = dict(dataset=str(dataset), target=args.target, demo=args.demo, stride=args.stride,
                        source_hz=CONTROL_HZ, native_resolution=512, frames=rows,
                        stored_native_128_mae=errors[axes], orientation_flip=list(axes))
        (args.output / "clip.json").write_text(json.dumps(metadata, indent=2))
        print(f'{args.target} {args.demo}: rendered {len(rows)} views over {len(states)} recorded steps', flush=True)


def load_detector():
    from .audit import Detector
    from .siglip_rerank import SiglipScorer

    return Detector("tiny", "cpu"), SiglipScorer("cpu")


def detection(detector, scorer, filename, image, target, basket=None):
    from .audit import frame_from_array
    from .siglip_rerank import CANDIDATE_THRESHOLD, proposals

    frame = frame_from_array(np.asarray(image), False, dict(image=str(filename)))
    if target == "basket":
        result = detector.predict(frame, target, .30, .25)
        best = next(iter(result["detections"]), None)
        return best["box_xyxy"] if best else None

    result = detector.predict(frame, target, CANDIDATE_THRESHOLD, .25)
    rows = [dict(box=row["box_xyxy"], score=row["score"]) for row in result["detections"]]
    candidates = proposals(rows, basket)
    if not candidates:
        return None
    logits = scorer.score(image, target, candidates)
    return candidates[int(logits[:, 0].argmax())]["box"]


def start_tracker(cv2, image, coords):
    if coords is None:
        return None
    x1, y1, x2, y2 = coords
    x, y = math.floor(x1), math.floor(y1)
    rect = (x, y, max(1, math.ceil(x2) - x), max(1, math.ceil(y2) - y))
    tracker = cv2.TrackerCSRT_create()
    tracker.init(image, rect)
    return tracker


def track(tracker, image):
    if tracker is None:
        return None
    ok, (x, y, w, h) = tracker.update(image)
    if not ok:
        return None
    width, height = image.shape[1], image.shape[0]
    clipped = [max(0, x), max(0, y), min(width, x + w), min(height, y + h)]
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else None


def recheck_tracker(cv2, tracker, tracked, scanned, bgr, image, target, scorer, due):
    if tracked is None:
        return start_tracker(cv2, bgr, scanned), scanned, scanned is not None
    if not due or scanned is None:
        return tracker, tracked, False
    overlap = box_iou(tracked, scanned)
    if overlap >= .5:
        return start_tracker(cv2, bgr, scanned), scanned, True
    logits = scorer.score(image, target, [dict(box=tracked), dict(box=scanned)])
    if logits[1, 0] > logits[0, 0]:
        return start_tracker(cv2, bgr, scanned), scanned, True
    return tracker, tracked, False


def match(actual, reference):
    if reference is None:
        return None
    return float(box_iou(actual, reference)) if actual is not None else 0.0


def draw_panel(canvas, image, offset, name, target, basket, outcome, frame):
    canvas.paste(image, (offset, 66))
    draw = ImageDraw.Draw(canvas)
    draw.text((offset + 10, 6), name, font=ImageFont.load_default(size=24), fill="#ffffff")
    draw.text((offset + 10, 38), f"Frame {frame} | {outcome}", font=ImageFont.load_default(size=18),
              fill="#d1dbe6")
    for coords, color, name in ((target, "#11e4a8", "target"), (basket, "#ffae53", "basket")):
        if not coords:
            continue
        x1, y1, x2, y2 = coords
        draw.rectangle((x1 + offset, y1 + 66, x2 + offset, y2 + 66), outline=color, width=3)
        draw.text((x1 + offset, max(67, y1 + 48)), name, font=ImageFont.load_default(size=15),
                  fill=color, stroke_width=1, stroke_fill="#000000")


def video_frame(image, row, boxes, basket, reference, frame):
    width, height = image.size
    sheet = Image.new("RGB", (width * 4, height + 66), "#182537")
    for index, (name, title) in enumerate(zip(METHODS, TITLES)):
        score = row[f"{name}_iou"]
        outcome = "target hidden" if score is None else ("box missing" if boxes[name] is None else f"target IoU {score:.2f}")
        draw_panel(sheet, image, index * width, title, boxes[name], basket, outcome, frame)
    draw_panel(sheet, image, 3 * width, "Simulator reference", reference["target"],
               reference["basket"], "evaluation only", frame)
    return sheet


def compare_clip(cv2, encoder, detector, scorer, folder, output):
    manifest = json.loads((folder / "clip.json").read_text())
    target = manifest["target"]
    fps = CONTROL_HZ / manifest["stride"]
    tracker, hybrid, basket = None, None, None
    destination = output / f'{target.replace(" ", "-")}-{manifest["demo"]}'
    destination.mkdir()
    movie = encoder(str(destination / "comparison.mp4"), (2048, 578), fps=fps,
                    codec="libx264", macro_block_size=1,
                    output_params=["-movflags", "+faststart", "-crf", "20"])
    movie.send(None)
    rows = []
    try:
        for t, step in enumerate(manifest["frames"]):
            started = time.perf_counter()
            path = folder / step["image"]
            with Image.open(path) as file:
                image = file.convert("RGB")
            bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            if t == 0:
                basket = detection(detector, scorer, path, image, "basket")
            scanned = detection(detector, scorer, path, image, target, basket)
            if t == 0:
                tracker = start_tracker(cv2, bgr, scanned)
                hybrid = start_tracker(cv2, bgr, scanned)
                tracked, hybrid_box = scanned, scanned
                checked, reset = False, False
            else:
                tracked = track(tracker, bgr)
                if tracked is None:
                    tracker = None
                candidate = track(hybrid, bgr)
                checked = t % max(1, round(fps)) == 0 or candidate is None
                hybrid, hybrid_box, reset = recheck_tracker(cv2, hybrid, candidate, scanned,
                                                            bgr, image, target, scorer, checked)
            boxes = dict(zip(METHODS, (scanned, tracked, hybrid_box)))
            references = dict(target=step["references"][target], basket=step["references"]["basket"])
            row = dict(frame=step["index"], seconds=step["index"] / CONTROL_HZ,
                       basket_iou=match(basket, references["basket"]), recheck=checked, reset=reset)
            for method, coords in boxes.items():
                row[f"{method}_iou"] = match(coords, references["target"])
                row[f"{method}_has_box"] = coords is not None
            rows.append(row)
            movie.send(video_frame(image, row, boxes, basket, references, step["index"]).tobytes())
            if (t + 1) % 5 == 0 or t + 1 == len(manifest["frames"]):
                print(f'{destination.name}: {t + 1}/{len(manifest["frames"])} frames '
                      f'({time.perf_counter() - started:.1f}s latest)', flush=True)
    finally:
        movie.close()
    with (destination / "frames.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(name=destination.name, fps=fps, rows=rows)


def result_counts(clip):
    results = {}
    for method in METHODS:
        rows = clip["rows"]
        visible = [row for row in rows if row[f"{method}_iou"] is not None and row["basket_iou"] is not None]
        hidden = [row for row in rows if row[f"{method}_iou"] is None]
        successes = sum(row[f"{method}_iou"] >= IOU_THRESHOLD and row["basket_iou"] >= IOU_THRESHOLD
                        for row in visible)
        results[method] = dict(correct_pairs=successes, visible_pairs=len(visible),
                               target_hidden_frames=len(hidden),
                               boxes_on_hidden_frames=sum(row[f"{method}_has_box"] for row in hidden))
    return results


def write_report(output, clips):
    summaries = {clip["name"]: result_counts(clip) for clip in clips}
    (output / "summary.json").write_text(json.dumps(summaries, indent=2))
    body = ("<p>Recorded expert motion sampled at the displayed video frame rate. The first panel "
            "detects on every sampled frame, the second tracks once initialized, and the third "
            "also checks the detection about once a second and when CSRT reports a failure. "
            "A fixed-camera basket box is detected on the first frame and shared by all three methods. "
            "Pairs are scored when both objects are visible, using box IoU ≥ 0.50 for each.</p>")
    for clip in clips:
        name = clip["name"]
        content = " · ".join(
            f'{title} {value["correct_pairs"]}/{value["visible_pairs"]}'
            for title, value in zip(TITLES, summaries[name].values()))
        body += (f'<h2>{name}</h2><p>{content} · {clip["fps"]:.1f} fps · '
                 f'<a href="{name}/frames.csv">Frame scores</a> · '
                 f'<a href="{name}/comparison.mp4">MP4</a></p>'
                 f'<video controls preload="metadata" style="width:100%" src="{name}/comparison.mp4"></video>')
    (output / "report.html").write_text(page("Tracking on recorded LIBERO trajectories", body))


def compare(args):
    import cv2
    import imageio_ffmpeg
    import torch

    from .siglip_rerank import protocol

    selection = json.loads(args.selection.read_text())
    if selection["protocol"] != protocol() or selection["chosen_rule"] != "target_similarity":
        raise ValueError("Expected the frozen target-similarity SigLIP selector.")
    if not hasattr(cv2, "TrackerCSRT_create"):
        raise RuntimeError("Install opencv-contrib-python-headless for CSRT.")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    detector, scorer = load_detector()
    clips = []
    for source in args.clip:
        clips.append(compare_clip(cv2, imageio_ffmpeg.write_frames, detector, scorer, source, args.output))
        write_report(args.output, clips)
    print(args.output / "report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    frames = sub.add_parser("render")
    frames.add_argument("--target", choices=TRAINING_TARGETS, required=True)
    frames.add_argument("--demo", required=True)
    frames.add_argument("--dataset-dir", type=Path, default=DATASET)
    frames.add_argument("--assets", type=Path, default=Path("data/libero-render-assets"))
    frames.add_argument("--download-assets", action="store_true")
    frames.add_argument("--stride", type=int, default=5)
    frames.add_argument("--output", type=Path, required=True)
    comparison = sub.add_parser("compare")
    comparison.add_argument("--clip", type=Path, action="append", required=True)
    comparison.add_argument("--selection", type=Path, required=True)
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "render":
        if args.stride < 1:
            parser.error("--stride must be positive.")
        render(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
