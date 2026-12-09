"""RGB-only perception for the known LIBERO asset inventory in this experiment."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from .audit import box_iou, source_options, load_frame
from .native_mujoco import OBJECTS
from .report import overlay, page, picture


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class ObjectNet(nn.Module):
    """Small fully convolutional model trained on randomized static asset renders."""
    def __init__(self):
        super().__init__()
        self.full = block(3, 16)
        self.encode_half = block(16, 24)
        self.quarter = block(24, 40)
        self.eighth = block(40, 56)
        self.up_quarter = block(56 + 40, 32)
        self.up_half = block(32 + 24, 24)
        self.up_full = block(24 + 16, 16)
        self.output = nn.Conv2d(16, len(OBJECTS) + 1, 1)

    def forward(self, image):
        full = self.full(image)
        half = self.encode_half(F.max_pool2d(full, 2))
        quarter = self.quarter(F.max_pool2d(half, 2))
        eighth = self.eighth(F.max_pool2d(quarter, 2))
        up_quarter = self.up_quarter(torch.cat([F.interpolate(eighth, scale_factor=2), quarter], dim=1))
        up_half = self.up_half(torch.cat([F.interpolate(up_quarter, scale_factor=2), half], dim=1))
        up_full = self.up_full(torch.cat([F.interpolate(up_half, scale_factor=2), full], dim=1))
        return self.output(up_full)


def train(data, weights, epochs, batch_size, device):
    if weights.exists():
        raise FileExistsError(weights)
    with np.load(data) as file:
        images = torch.from_numpy(file["images"]).permute(0, 3, 1, 2)
        labels = torch.from_numpy(file["labels"])
    net = ObjectNet().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    counts = torch.bincount(labels.flatten().long(), minlength=len(OBJECTS) + 1)
    class_weights = (counts.float().median() / counts.float().clamp_min(1)).sqrt().clamp(.12, 3).to(device)
    for epoch in range(epochs):
        losses = []
        for indices in torch.randperm(len(images)).split(batch_size):
            rgb = images[indices].to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
            target = labels[indices].to(device, dtype=torch.long)
            # Mirror and perturb colors so the network can use appearance in either half.
            if torch.rand(()) < 0.5:
                rgb, target = rgb.flip((-1,)), target.flip((-1,))
            gain = 0.8 + 0.4 * torch.rand((len(rgb), 3, 1, 1), device=device)
            bias = -.04 + .08 * torch.rand((len(rgb), 3, 1, 1), device=device)
            logits = net((rgb * gain + bias).clamp(0, 1))
            ce = F.cross_entropy(logits, target, weight=class_weights)
            probs = logits.softmax(dim=1)[:, 1:]
            masks = target[:, None] == torch.arange(1, len(OBJECTS) + 1, device=device)[None, :, None, None]
            dice = (2 * (probs * masks).sum((0, 2, 3)) + 1) / ((probs + masks).sum((0, 2, 3)) + 1)
            loss = ce + .5 * (1 - dice.mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        print(f"epoch {epoch + 1}/{epochs}: loss {np.mean(losses):.3f}", flush=True)
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(weights=net.state_dict(), labels=OBJECTS, size=128,
                    data=str(data), epochs=epochs, batch_size=batch_size), weights)


def parse_task(task):
    text = re.sub(r"[^a-z0-9 ]", " ", task.lower())
    text = " ".join(text.split())
    text = re.sub(r"^(?:pick up|pick|grasp|grab|take|place|put) (?:the |a )?", "", text)
    pieces = re.split(r" (?:(?:and )?(?:place|put) (?:it )?)?(?:into|in) (?:the |a )?",
                      text, maxsplit=1)
    if pieces[0] not in OBJECTS:
        raise ValueError("Supported objects are " + ", ".join(OBJECTS) + ".")
    if len(pieces) == 2 and (pieces[1] != "basket" or pieces[0] == "basket"):
        raise ValueError("Use the basket as the destination for a pickup task.")
    return pieces


class TaskPerception:
    def __init__(self, path, device):
        self.device = device
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if tuple(checkpoint["labels"]) != OBJECTS or checkpoint["size"] != 128:
            raise ValueError("The object inventory in these weights differs from the detector.")
        self.net = ObjectNet().to(device).eval()
        self.net.load_state_dict(checkpoint["weights"])

    @torch.inference_mode()
    def scores(self, image):
        rgb = np.array(image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR))
        batch = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(self.device).float() / 255
        return self.net(batch).softmax(1)[0].cpu().numpy()

    @staticmethod
    def select(image, probs, targets, threshold):
        labels = probs.argmax(axis=0)
        detections = []
        for target in targets:
            index = OBJECTS.index(target) + 1
            score = probs[index]
            components, count = ndimage.label((labels == index) & (score >= threshold))
            candidates = []
            for component in range(1, count + 1):
                mask = components == component
                y, x = np.nonzero(mask)
                if len(y) >= 5:
                    confidence = float(score[mask].mean())
                    candidate = dict(label=target, score=confidence,
                                     box_xyxy=[x.min() * image.width / 128, y.min() * image.height / 128,
                                               (x.max() + 1) * image.width / 128, (y.max() + 1) * image.height / 128])
                    candidates.append((confidence * np.sqrt(len(y)), candidate))
            if candidates:
                detections.append(max(candidates, key=lambda item: item[0])[1])
        return detections

    def predict(self, image, task, threshold=.50):
        targets = parse_task(task)
        return self.select(image, self.scores(image), targets, threshold)


def save_prediction(output, image, task, detections):
    output.mkdir(parents=True, exist_ok=False)
    (output / "result.json").write_text(json.dumps(dict(task=task, detections=detections), indent=2))
    image.save(output / "rgb.png")
    visualization = [dict(row, rank=i) for i, row in enumerate(detections, 1)]
    overlay(image, visualization, output / "selected.png")
    for detection in visualization:
        box = detection["box_xyxy"]
        image.crop(tuple(box)).save(output / f'{detection["rank"]}.png')
    captions = ", ".join(f'{i}. {row["label"]} ({row["score"]:.2f})'
                         for i, row in enumerate(detections, 1))
    from html import escape
    (output / "index.html").write_text(page(task, f"<p>{escape(captions)}</p>" +
                                            picture("selected.png", "Selected task objects")))


def evaluate(detector, dataset, output, threshold):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    tasks = tuple(f"pick up the {obj} and place it in the basket" for obj in OBJECTS if obj != "basket")
    for frame in json.loads((dataset / "frames.json").read_text()):
        reference = frame["reference_boxes"]["128"]
        for kind in ("stored", "native_512"):
            with Image.open(dataset / frame["sample"] / f"{kind}.png") as source:
                image = source.convert("RGB")
            size = image.width
            boxes = {target: [coord * size / 128 for coord in value] if value else None
                     for target, value in reference.items()}
            if kind == "native_512":
                boxes = frame["reference_boxes"]["512"]
            scores = detector.scores(image)
            for task in tasks:
                targets = parse_task(task)
                detections = detector.select(image, scores, targets, threshold)
                mapping = {row["label"]: row for row in detections}
                ious = {label: (box_iou(mapping[label]["box_xyxy"], boxes[label])
                                 if label in mapping else 0.0) if boxes[label] else None
                        for label in targets}
                folder = output / f'{frame["sample"]}-{kind}-{targets[0].replace(" ", "-")}'
                save_prediction(folder, image, task, detections)
                rows.append(dict(frame=frame["sample"], input=kind, target=targets[0],
                                 task=task, iou=ious, shown=list(mapping), run=folder.name,
                                 all_visible_and_correct=all(value is not None and value >= .5
                                                             for value in ious.values())))
    (output / "evaluation.json").write_text(json.dumps(rows, indent=2))
    body = ("<p>Both the requested object and basket must reach box IoU ≥ 0.50 against the "
            "aligned simulator reference. Table totals include tasks where both objects are visible.</p>"
            "<table><tr><th>Input</th><th>Task target</th><th>Correct pairs</th><th>Visible pairs</th>"
            "<th>Correct targets</th><th>Correct baskets</th></tr>")
    for kind in ("stored", "native_512"):
        for target in OBJECTS:
            matches = [row for row in rows if row["input"] == kind and row["target"] == target
                       and None not in row["iou"].values()]
            if matches:
                values = (kind, target, sum(row["all_visible_and_correct"] for row in matches),
                          len(matches), sum(row["iou"][target] >= .5 for row in matches),
                          sum(row["iou"]["basket"] >= .5 for row in matches))
                body += "<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
    body += ("</table><h2>Frame results</h2><table><tr><th>Frame</th><th>Input</th>"
             "<th>Task target</th><th>Box IoUs</th><th>Correct pair</th></tr>")
    for row in rows:
        values = ", ".join(f"{name} {value:.2f}" if value is not None else f"{name} occluded"
                           for name, value in row["iou"].items())
        body += (f'<tr><td><a href="{row["run"]}/index.html">{row["frame"]}</a></td>'
                 f'<td>{row["input"]}</td><td>{row["target"]}</td><td>{values}</td>'
                 f'<td>{"yes" if row["all_visible_and_correct"] else "no"}</td></tr>')
    (output / "report.html").write_text(page("Task perception evaluation", body + "</table>"))
    for kind in ("stored", "native_512"):
        matches = [row for row in rows if row["input"] == kind and None not in row["iou"].values()]
        print(kind, sum(row["all_visible_and_correct"] for row in matches), "/", len(matches), "task pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_options(parser)
    parser.add_argument("--mode", choices=["train", "evaluate", "predict", "serve"], default="predict")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--training-data", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--instruction", default="pick up the alphabet soup and place it in the basket")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=.50)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    torch.manual_seed(46)
    torch.set_num_threads(4)
    if args.mode == "train":
        if args.training_data is None:
            parser.error("--training-data is required for training.")
        train(args.training_data, args.weights, args.epochs, args.batch_size, args.device)
    else:
        if args.output is None:
            parser.error("--output is required.")
        detector = TaskPerception(args.weights, args.device)
        if args.mode == "evaluate":
            if args.references is None:
                parser.error("--references is required for evaluation.")
            evaluate(detector, args.references, args.output, args.threshold)
        else:
            frame = load_frame(args)
            if args.mode == "serve":
                from .task_viewer import serve
                serve(detector, frame.image, args)
            else:
                detections = detector.predict(frame.image, args.instruction, args.threshold)
                save_prediction(args.output, frame.image, args.instruction, detections)
                print(args.output / "index.html")


if __name__ == "__main__":
    main()
