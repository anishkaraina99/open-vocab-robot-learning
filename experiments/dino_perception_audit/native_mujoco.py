"""Render saved LIBERO states with MuJoCo and obtain aligned evaluation boxes."""
import argparse
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import posixpath
from urllib.request import urlopen
from xml.etree import ElementTree as ET

import h5py
import numpy as np
from PIL import Image

from .audit import DATASET, TASK

REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
ASSETS = f"https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/{REVISION}/libero/libero/assets/"
DEVELOPMENT = (("demo_3", "0"), ("demo_3", "109"), ("demo_1", "0"))
EVALUATION = tuple((f"demo_{index}", time) for index in (5, 9, 14, 23, 35, 44)
                   for time in ("0", "middle"))
OBJECTS = ("alphabet soup", "milk", "basket", "butter", "cream cheese")
OOD_OBJECTS = ("salad dressing", "tomato sauce", "basket")
OOD_TRAJECTORY_SAMPLES = tuple((f"demo_{index}", time) for index in (5, 14, 35)
                               for time in ("0", "middle", "last"))
HELDOUT_DEMOS = {"salad dressing": (5, 1, 47, 37, 41), "tomato sauce": (47, 32, 43, 5, 14)}


def model_xml(xml, folder, *, download=False):
    """Resolve the original absolute asset paths against the local asset libraries."""
    root = ET.fromstring(xml)
    robot = find_spec("robosuite")
    if robot is None:
        raise RuntimeError("Install robosuite to access its Panda visual meshes.")
    robot_root = Path(robot.origin).parent
    for element in root.iter():
        value = element.get("file")
        if value is None:
            continue
        if "/chiliocosm/assets/" in value or "/libero/assets/" in value:
            relative = posixpath.normpath(value.split("/assets/", 1)[1])
            if relative.startswith(("../", "/")):
                raise ValueError(f"Unexpected LIBERO asset path: {value}")
            path = folder / relative
            if download and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with urlopen(ASSETS + relative, timeout=30) as response:
                    payload = response.read()
                staging = path.with_suffix(path.suffix + ".part")
                staging.write_bytes(payload)
                staging.replace(path)
        elif "/robosuite/models/assets/" in value:
            path = robot_root / ("models/assets/" + value.split("/robosuite/models/assets/", 1)[1])
        else:
            raise ValueError(f"Unexpected saved asset path: {value}")
        if not path.is_file():
            raise FileNotFoundError(path)
        element.set("file", str(path.resolve()))
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_settings = visual.find("global")
    if global_settings is None:
        global_settings = ET.SubElement(visual, "global")
    global_settings.attrib.update(offwidth="512", offheight="512")
    return ET.tostring(root, encoding="unicode")


def restore(mujoco, model, data, state):
    if len(state) != 1 + model.nq + model.nv or model.na:
        raise ValueError("Unexpected saved time/qpos/qvel layout.")
    data.time = state[0]
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:]
    mujoco.mj_forward(model, data)


def match_orientation(rendered, stored):
    errors = {}
    for axis in ((), (0,), (1,), (0, 1)):
        rgb = np.flip(rendered, axis=axis)
        errors[axis] = float(np.abs(rgb.astype(np.int16) - stored.astype(np.int16)).mean())
    return min(errors, key=errors.get), errors


def box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if len(x) else None


def object_mask(mujoco, model, segmentation, target):
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    body_id = model.body(target.replace(" ", "_") + "_1_main").id
    geom_ids = np.flatnonzero(model.geom_bodyid == body_id)
    return (segmentation[..., 1] == geom_type) & np.isin(segmentation[..., 0], geom_ids)


def render_dataset(dataset, asset_dir, output, samples, *, objects=OBJECTS, sizes=(128, 256, 512)):
    import mujoco

    output.mkdir(parents=True, exist_ok=False)
    rows = []
    orientation = None
    with h5py.File(dataset) as file:
        for demo, time in samples:
            demonstration = file[f"data/{demo}"]
            states = demonstration["states"]
            positions = {"middle": len(states) // 2, "last": len(states) - 1}
            frame = positions[time] if time in positions else int(time)
            state = states[frame]
            raw = demonstration["obs/agentview_rgb"][frame]
            name = f"{demo}-{frame}"
            directory = output / name
            directory.mkdir()
            stored = raw[::-1, ::-1]
            Image.fromarray(stored).save(directory / "stored.png")
            rgb = {}
            refs = {}
            align = None
            xml = model_xml(demonstration.attrs["model_file"], asset_dir)
            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            restore(mujoco, model, data, state)
            options = mujoco.MjvOption()
            options.geomgroup[0] = 0
            for size in sizes:
                with mujoco.Renderer(model, size, size) as renderer:
                    renderer.update_scene(data, camera="agentview", scene_option=options)
                    pixels = renderer.render().copy()
                    renderer.enable_segmentation_rendering()
                    renderer.update_scene(data, camera="agentview", scene_option=options)
                    segmentation = renderer.render().copy()
                if size == 128:
                    best_axis, errors = match_orientation(pixels, stored)
                    if orientation is None:
                        orientation = best_axis
                    align = errors[orientation]
                    if best_axis != orientation or align > 8:
                        raise ValueError(f"Stored/native alignment failed on {name}: {errors}")
                pixels = np.ascontiguousarray(np.flip(pixels, axis=orientation))
                segmentation = np.flip(segmentation, axis=orientation)
                masks = np.stack([object_mask(mujoco, model, segmentation, label) for label in objects])
                rgb[size] = sha256(pixels.tobytes()).hexdigest()
                refs[size] = {label: box(mask) for label, mask in zip(objects, masks)}
                Image.fromarray(pixels).save(directory / f"native_{size}.png")
                np.savez_compressed(directory / f"masks_{size}.npz", labels=objects, masks=masks)
            rows.append(dict(sample=name, demo=demo, frame=frame, stored_to_native_128_mae=align,
                             rgb_sha256=rgb, reference_boxes=refs))
            (output / "frames.json").write_text(json.dumps(rows, indent=2))
            print(name, f"stored/native 128 MAE {align:.2f}", flush=True)
    (output / "config.json").write_text(json.dumps(
        dict(dataset=str(dataset), asset_revision=REVISION, mujoco=mujoco.__version__,
             camera="agentview", render_to_stored_corrected_flip_axes=orientation), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET / f"{TASK}_demo.hdf5")
    parser.add_argument("--asset-dir", type=Path, default=Path("data/libero-render-assets"))
    parser.add_argument("--download-assets", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["development", "evaluation", "ood", "heldout-task"],
                        default="development")
    args = parser.parse_args()
    if args.download_assets:
        with h5py.File(args.dataset) as file:
            model_xml(file["data/demo_3"].attrs["model_file"], args.asset_dir, download=True)
    if args.output:
        if args.split == "heldout-task":
            matching = [obj for obj in HELDOUT_DEMOS if args.dataset.name ==
                        f'pick_up_the_{obj.replace(" ", "_")}_and_place_it_in_the_basket_demo.hdf5']
            if not matching:
                parser.error("--split heldout-task requires a salad-dressing or tomato-sauce HDF5.")
            target = matching[0]
            samples = tuple((f"demo_{index}", time) for index in HELDOUT_DEMOS[target]
                            for time in ("0", "middle"))
            render_dataset(args.dataset, args.asset_dir, args.output, samples,
                           objects=(target, "basket"), sizes=(128, 512))
        elif args.split == "ood":
            render_dataset(args.dataset, args.asset_dir, args.output, OOD_TRAJECTORY_SAMPLES,
                           objects=OOD_OBJECTS, sizes=(128, 512))
        else:
            render_dataset(args.dataset, args.asset_dir, args.output,
                           DEVELOPMENT if args.split == "development" else EVALUATION)
    elif not args.download_assets:
        parser.error("Specify --output or --download-assets.")


if __name__ == "__main__":
    main()
