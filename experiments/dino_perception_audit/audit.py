"""Inspect Grounding DINO detections on stored LIBERO frames or RGB files."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import time
from types import SimpleNamespace

import h5py
import numpy as np
from PIL import Image

from src.policies.libero_images import IMAGE_TRANSFORM, policy_image

from .report import save_query, save_report

TASK = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
DATASET = Path("data/libero/libero_object")
OUTPUT = Path("data/dino_perception_audit")
MODELS = {
    "tiny": ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71"),
    "base": ("IDEA-Research/grounding-dino-base", "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"),
}
PROMPTS = (
    "alphabet soup", "a can of alphabet soup", "soup can",
    "blue and yellow soup can", "cylindrical food can", "canned food", "packaged food",
)
FRAMES = (("demo_3", 0), ("demo_3", 109), ("demo_1", 0))


@dataclass
class Frame:
    raw: Image.Image
    image: Image.Image
    metadata: dict


def frame_from_array(raw, corrected, source):
    rgb = policy_image(raw) if corrected else raw
    image = Image.fromarray(rgb, "RGB")
    metadata = dict(source, width=image.width, height=image.height,
                    orientation=IMAGE_TRANSFORM if corrected else "as_stored",
                    rgb_sha256=sha256(image.tobytes()).hexdigest())
    return Frame(Image.fromarray(raw, "RGB"), image, metadata)


def load_frame(args, *, orientation=None, demo=None, frame=None):
    orientation = orientation or args.orientation or ("raw" if args.image else "corrected")
    if args.image:
        with Image.open(args.image) as image:
            raw = np.asarray(image.convert("RGB"))
        source = {"image": str(args.image.resolve())}
    else:
        demo = demo or args.demo
        frame = args.frame if frame is None else frame
        path = args.dataset or args.dataset_dir / f"{args.task}_demo.hdf5"
        key = f"data/{demo}/obs/agentview_rgb"
        with h5py.File(path, "r") as dataset:
            if not 0 <= frame < len(dataset[key]):
                raise ValueError(f"Frame {frame} is outside {key}")
            raw = dataset[key][frame]
        source = dict(dataset=str(path.resolve()), task=args.task, demo=demo, frame=frame,
                      hdf5_key=key)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3:
        raise ValueError("Expected uint8 HWC RGB")
    return frame_from_array(raw, orientation == "corrected", source)


def load_sweep_frame(args, demo, frame, orientation="corrected"):
    if not args.frames_dir:
        return load_frame(args, orientation=orientation, demo=demo, frame=frame)
    folder = args.frames_dir / f"{demo}-{frame}"
    metadata = json.loads((folder / "frame.json").read_text())
    if (metadata.get("task"), metadata.get("demo"), metadata.get("frame")) != (TASK, demo, frame):
        raise ValueError(f"Frame provenance differs from the requested example: {folder}")
    with Image.open(folder / "stored_rgb.png") as image:
        raw = np.asarray(image.convert("RGB"))
    corrected = frame_from_array(raw, True, metadata)
    if corrected.metadata["rgb_sha256"] != metadata["rgb_sha256"]:
        raise ValueError(f"Stored PNG and corrected RGB digest disagree: {folder}")
    return corrected if orientation == "corrected" else frame_from_array(raw, False, metadata)


def box_iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(overlap))
    union = np.prod(np.subtract(a[2:], a[:2])) + np.prod(np.subtract(b[2:], b[:2])) - intersection
    return intersection / union if union > 0 else 0.0


def verified_result(frame, detections, references, target):
    ref = references.get(frame.metadata["rgb_sha256"], {}).get(target)
    if ref is None:
        return dict(status="manual verification needed", target=target)
    overlaps = [box_iou(row["box_xyxy"], ref["box_xyxy"]) for row in detections]
    matches = [row for row, iou in zip(detections, overlaps) if iou >= 0.5]
    match = matches[0] if matches else None
    return dict(status="matched" if match else "no retained match",
                target=target, reference=ref, iou_threshold=0.5,
                rank=match["rank"] if match else None,
                score=match["score"] if match else None,
                best_iou=max(overlaps, default=0.0),
                matching_query_indices=[row["query_index"] for row in matches])


class Detector:
    def __init__(self, variant, device, revision=None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("PyTorch MPS is unavailable. Use --device cpu.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("PyTorch CUDA is unavailable. Use --device cpu.")
        model_id, pinned = MODELS[variant]
        revision = revision or pinned
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, revision=revision, use_safetensors=True, disable_custom_kernels=True
        ).to(self.device).eval().requires_grad_(False)
        self.metadata = dict(model=variant, model_id=model_id,
                             revision=self.model.config._commit_hash or revision,
                             device=str(self.device), torch=version("torch"),
                             transformers=version("transformers"), torch_threads=torch.get_num_threads(),
                             numpy=version("numpy"), pillow=version("Pillow"), custom_kernels=False,
                             processor=self.processor.image_processor.to_dict())
        self.last_key = None

    def predict(self, frame, prompt, box_threshold, text_threshold):
        prompt = prompt.strip().lower().rstrip(".").rstrip()
        if not prompt:
            raise ValueError("Enter a nonempty language query.")
        prompt += "."
        key = (frame.metadata["rgb_sha256"], prompt)
        reused = key == self.last_key
        if not reused:
            self.last_key = None
            start = time.perf_counter()
            inputs = self.processor(images=frame.image, text=prompt,
                                    return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                outputs = self.model(**inputs)
            self.logits = outputs.logits.cpu()
            self.boxes = outputs.pred_boxes.cpu()
            self.input_ids = inputs.input_ids.cpu()
            self.forward_ms = (time.perf_counter() - start) * 1000
            self.processed_hw = list(inputs.pixel_values.shape[-2:])
            self.last_key = key
        start = time.perf_counter()
        post = self.processor.post_process_grounded_object_detection
        threshold_arg = "box_threshold" if "box_threshold" in inspect.signature(post).parameters else "threshold"
        outputs = SimpleNamespace(logits=self.logits, pred_boxes=self.boxes)
        result = post(outputs, self.input_ids, **{threshold_arg: box_threshold},
                      text_threshold=text_threshold, target_sizes=[(frame.image.height, frame.image.width)])[0]
        probs = self.logits[0].sigmoid()
        query_ids = (probs.max(dim=-1).values > box_threshold).nonzero().flatten().tolist()
        labels = result["text_labels"] if "text_labels" in result else result["labels"]
        if len(query_ids) != len(labels):
            raise RuntimeError("Processor scores and decoder queries disagree")
        token_ids = self.input_ids[0].tolist()
        tokenizer = self.processor.tokenizer
        encoded = tokenizer(prompt, return_offsets_mapping=True)
        if token_ids != encoded.input_ids:
            raise RuntimeError("Prompt tokenization does not match the detector input")
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
        phrases = []
        cursor = 0
        for phrase in prompt.split("."):
            token_indices = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                             if b > a and cursor <= a and b <= cursor + len(phrase)]
            if token_indices:
                phrases.append((phrase.strip(), token_indices))
            cursor += len(phrase) + 1

        detections = []
        for index in result["scores"].argsort(descending=True, stable=True).tolist():
            query_id = query_ids[index]
            scores = probs[query_id, :len(tokens)].tolist()
            box = result["boxes"][index].tolist()
            clipped = np.clip(box, [0, 0, 0, 0], [frame.image.width, frame.image.height] * 2).tolist()
            detections.append(dict(rank=len(detections) + 1, query_index=query_id,
                                   score=float(result["scores"][index]), label=str(labels[index]),
                                   box_xyxy=clipped, unclipped_box_xyxy=box,
                                   token_scores=scores,
                                   phrase_mean_scores={phrase: sum(scores[i] for i in indices) / len(indices)
                                                       for phrase, indices in phrases}))
        phrase_ranks = {}
        for phrase, _ in phrases:
            order = sorted(detections, key=lambda row: -row["phrase_mean_scores"][phrase])
            phrase_ranks[phrase] = [row["query_index"] for row in order]
        return dict(self.metadata, processed_hw=self.processed_hw,
                    normalized_prompt=prompt, tokens=tokens, query_count=len(probs),
                    box_threshold=box_threshold, text_threshold=text_threshold,
                    detections=detections, phrase_ranked_query_indices=phrase_ranks,
                    forward_ms=self.forward_ms, reused_forward=reused,
                    postprocess_ms=(time.perf_counter() - start) * 1000)


def run_query(detector, frame, prompt, box_threshold, text_threshold, shown, output, references,
              target=None, experiment="query"):
    result = detector.predict(frame, prompt, box_threshold, text_threshold)
    phrases = list(result["phrase_ranked_query_indices"])
    target = target or (phrases[0] if phrases else prompt)
    verification = verified_result(frame, result["detections"], references, target)
    result.update(input=frame.metadata, query=prompt, displayed_proposals=shown,
                  experiment=experiment,
                  verification=verification,
                  verification_by_target={
                      phrase: verified_result(frame, result["detections"], references, phrase)
                      for phrase in phrases if phrase != target
                  })
    save_query(output, frame, result)
    return result


def source_options(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="RGB file. Defaults to as-is orientation.")
    source.add_argument("--dataset", type=Path, help="Exact LIBERO task HDF5 path.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--demo", default="demo_3")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--orientation", choices=["raw", "corrected"])


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("Enter a threshold between 0 and 1.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_options(parser)
    parser.add_argument("--mode", choices=["query", "sweep", "extract", "serve"], default="query")
    parser.add_argument("--frames-dir", type=Path, help="Use a previously extracted frame set for the sweep.")
    parser.add_argument("--query", action="append", help="Repeat to test prompts with one loaded model.")
    parser.add_argument("--visible", action="append", default=[], help="Visually confirmed extra object prompt for the sweep.")
    parser.add_argument("--model", choices=MODELS, default="tiny")
    parser.add_argument("--revision")
    parser.add_argument("--box-threshold", type=probability, default=0.30)
    parser.add_argument("--text-threshold", type=probability, default=0.25)
    parser.add_argument("--show", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--references", type=Path, help="Human or aligned reference boxes keyed by exact RGB SHA-256.")
    parser.add_argument("--target", help="Reference object name for an arbitrary query.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.show <= 0 or args.threads <= 0:
        parser.error("--show and --threads must be positive.")
    if args.mode in {"sweep", "extract"} and (args.image or args.task != TASK):
        parser.error("The initial sweep and extraction use the alphabet soup task.")
    if args.frames_dir and (args.mode != "sweep" or args.dataset):
        parser.error("--frames-dir is available for the sweep as an alternative to HDF5.")
    references = json.loads(args.references.read_text()) if args.references else {}
    output = args.output or OUTPUT / time.strftime("%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    if args.mode in {"extract", "sweep"}:
        frames = {(demo, t): load_sweep_frame(args, demo, t)
                  for demo, t in FRAMES}
        for (demo, t), frame in frames.items():
            folder = output / f"{demo}-{t}"
            folder.mkdir()
            frame.raw.save(folder / "stored_rgb.png")
            frame.image.save(folder / "corrected_rgb.png")
            assert np.array_equal(np.asarray(frame.image), np.asarray(frame.raw)[::-1, ::-1])
            (folder / "frame.json").write_text(json.dumps(frame.metadata, indent=2))
        if args.mode == "extract":
            print(output.resolve())
            return

    import torch
    torch.set_num_threads(args.threads)
    detector = Detector(args.model, args.device, args.revision)
    if args.mode == "serve":
        from .viewer import serve
        serve(detector, load_frame(args), args, output, references)
        return
    if args.mode == "sweep":
        primary = frames[FRAMES[0]]
        raw = load_sweep_frame(args, *FRAMES[0], orientation="raw")
        cases = [("threshold", primary, PROMPTS[0], value) for value in (0.30, 0.05, 0.02)]
        cases += [("prompt", primary, prompt, 0.05) for prompt in PROMPTS[1:]]
        cases += [("separate", primary, prompt, 0.05) for prompt in dict.fromkeys(["basket", *args.visible])]
        cases += [("joint", primary, prompt, 0.05) for prompt in
                  ("alphabet soup. basket", "a can of alphabet soup. basket")]
        cases += [("orientation", raw, prompt, 0.05) for prompt in (PROMPTS[0], "basket")]
        cases += [("additional frame", frames[key], prompt, 0.05)
                  for key in FRAMES[1:] for prompt in (PROMPTS[0], PROMPTS[-1])]
    else:
        frame = load_frame(args)
        cases = [("query", frame, prompt, args.box_threshold)
                 for prompt in (args.query or [PROMPTS[0]])]

    reports = []
    for index, (group, frame, prompt, threshold) in enumerate(cases, 1):
        folder = output / f"{index:02d}"
        result = run_query(detector, frame, prompt, threshold, args.text_threshold,
                           args.show, folder, references,
                           "alphabet soup" if args.mode == "sweep" and
                           prompt not in {"basket", *args.visible} else args.target,
                           experiment=group)
        reports.append((folder, group, result))
        save_report(output, reports)
        print(f"{index:02d} {group} | {prompt} | {threshold:.2f} | "
              f"{len(result['detections'])} proposals | {result['forward_ms']:.0f} ms", flush=True)
    print((output / "report.html").resolve())


if __name__ == "__main__":
    main()
