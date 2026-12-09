"""Restore one LIBERO state and render native agent-view RGB at three resolutions."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .audit import DATASET, MODELS, TASK, Detector, frame_from_array, probability, run_query
from .report import save_report


def image_error(a, b):
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET / f"{TASK}_demo.hdf5")
    parser.add_argument("--demo", default="demo_3")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--infer", action="store_true", help="Run DINO after closing the simulator.")
    parser.add_argument("--model", choices=MODELS, default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--query", action="append")
    parser.add_argument("--box-threshold", type=probability, default=0.05)
    parser.add_argument("--text-threshold", type=probability, default=0.25)
    args = parser.parse_args()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.utils.utils import postprocess_model_xml
    from robosuite import macros

    with h5py.File(args.dataset, "r") as file:
        demo = file[f"data/{args.demo}"]
        if not 0 <= args.frame < min(len(demo["obs/agentview_rgb"]), len(demo["states"])):
            parser.error("The frame must have both a stored RGB observation and a simulator state.")
        stored = demo["obs/agentview_rgb"][args.frame]
        state = demo["states"][args.frame]
        stored_xml = demo.attrs.get("model_file")
        convention = file["data"].attrs.get("macros_image_convention", macros.IMAGE_CONVENTION)
    macros.IMAGE_CONVENTION = convention.decode() if isinstance(convention, bytes) else str(convention)
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task = next(task for task in (suite.get_task(i) for i in range(suite.n_tasks))
                if task.name == TASK)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(dataset=str(args.dataset.resolve()), task=TASK, demo=args.demo, frame=args.frame,
                    camera="agentview", state_sha256=sha256(state.tobytes()).hexdigest(),
                    bddl_sha256=sha256(bddl.read_bytes()).hexdigest(), mujoco=version("mujoco"),
                    robosuite=version("robosuite"), image_convention=macros.IMAGE_CONVENTION,
                    renders=[])
    stored_frame = frame_from_array(stored, True, {})
    stored_frame.raw.save(args.output / "stored_raw.png")
    stored_frame.image.save(args.output / "stored_corrected.png")
    for size in (128, 256, 512):
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
        env.seed(0)
        try:
            env.reset()
            if stored_xml is not None:
                xml = stored_xml.decode() if isinstance(stored_xml, bytes) else str(stored_xml)
                env.reset_from_xml_string(postprocess_model_xml(xml, {}))
            if env.get_sim_state().shape != state.shape:
                raise ValueError("Simulator and dataset state layouts differ.")
            obs = env.set_init_state(state)
            actual_state = env.get_sim_state()
            if not np.allclose(state, actual_state, atol=1e-7, rtol=0):
                raise ValueError("The restored simulator state differs from the stored state.")
            rgb = np.asarray(obs["agentview_image"])
            if rgb.shape != (size, size, 3):
                raise ValueError(f"Expected a native {size}×{size} agent-view image, got {rgb.shape}.")
            frame = frame_from_array(rgb, True, dict(source="native", resolution=size))
            frame.raw.save(args.output / f"native_{size}_raw.png")
            frame.image.save(args.output / f"native_{size}.png")
            metadata["renders"].append(frame.metadata)
        finally:
            env.close()
        if size == 128 and stored.shape == rgb.shape:
            metadata["native_128_alignment"] = dict(raw_to_stored_mae=image_error(rgb, stored),
                rotated_to_stored_mae=image_error(rgb[::-1, ::-1], stored),
                raw_pixel_exact=bool(np.array_equal(rgb, stored)))
    native_128 = args.output / "native_128.png"
    with Image.open(native_128) as image:
        for size in (256, 512):
            image.resize((size, size), Image.Resampling.BICUBIC).save(args.output / f"upsampled_{size}.png")
    metadata["used_stored_model_xml"] = stored_xml is not None
    (args.output / "render.json").write_text(json.dumps(metadata, indent=2))
    if args.infer:
        import torch

        torch.set_num_threads(4)
        detector = Detector(args.model, args.device)
        reports = []
        compared = ("stored_corrected", "native_128", "native_256", "native_512",
                    "upsampled_256", "upsampled_512")
        for name in compared:
            path = args.output / f"{name}.png"
            with Image.open(path) as image:
                frame = frame_from_array(np.asarray(image.convert("RGB")), False,
                                         dict(image=str(path.resolve()), demo=args.demo,
                                              frame=args.frame, task=TASK, rendering=name))
                frame.metadata["orientation"] = stored_frame.metadata["orientation"]
            for i, prompt in enumerate(args.query or ["alphabet soup", "packaged food"], 1):
                folder = args.output / f"{name}-{i}"
                result = run_query(detector, frame, prompt, args.box_threshold,
                                   args.text_threshold, 12, folder, {}, experiment=name)
                reports.append((folder, name, result))
                save_report(args.output, reports)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
