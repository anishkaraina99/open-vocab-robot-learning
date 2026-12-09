"""Create independent static RGB training examples from LIBERO assets."""
import argparse
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np

from .audit import DATASET, TASK
from .native_mujoco import OBJECTS, REVISION, model_xml, object_mask, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET / f"{TASK}_demo.hdf5")
    parser.add_argument("--assets", type=Path, default=Path("data/libero-render-assets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=420)
    parser.add_argument("--seed", type=int, default=122)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    seed_episodes = ("demo_0", "demo_1", "demo_2", "demo_3", "demo_4")
    with h5py.File(args.dataset) as dataset:
        xml = model_xml(dataset["data/demo_3"].attrs["model_file"], args.assets)
        states = np.concatenate([dataset[f"data/{demo}/states"][:] for demo in seed_episodes])
        first = dataset["data/demo_3/states"][0]
        raw = dataset["data/demo_3/obs/agentview_rgb"][0][::-1, ::-1]

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    movable = (*OBJECTS, "salad dressing", "tomato sauce")
    indices = [model.jnt_qposadr[model.joint(name.replace(" ", "_") + "_1_joint0").id]
               for name in movable]
    width = 128
    rng = np.random.default_rng(args.seed)
    images = np.empty((args.count, width, width, 3), dtype=np.uint8)
    labels = np.empty((args.count, width, width), dtype=np.uint8)
    with mujoco.Renderer(model, width, width) as renderer:
        restore(mujoco, model, data, first)
        renderer.update_scene(data, camera="agentview", scene_option=options)
        rendered = renderer.render()
        flips = min(((), (0,), (1,), (0, 1)), key=lambda axes:
                    np.abs(np.flip(rendered, axes).astype(np.int16) - raw).mean())
        for index in range(args.count):
            state = states[rng.integers(len(states))].copy()
            # Perturb the saved static scene. No controls or simulation steps are applied.
            for address in indices:
                start = 1 + address
                state[start:start + 2] += rng.uniform(-0.045, 0.045, 2)
                yaw = rng.uniform(-0.35, 0.35)
                quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
                mujoco.mju_mulQuat(state[start + 3:start + 7], quat,
                                   state[start + 3:start + 7].copy())
            restore(mujoco, model, data, state)
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera="agentview", scene_option=options)
            images[index] = np.flip(renderer.render(), flips)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera="agentview", scene_option=options)
            segmentation = np.flip(renderer.render(), flips)
            target = np.zeros((width, width), dtype=np.uint8)
            for i, name in enumerate(OBJECTS, 1):
                target[object_mask(mujoco, model, segmentation, name)] = i
            labels[index] = target
            if (index + 1) % 100 == 0:
                print(index + 1, "static training samples", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "training.npz", images=images, labels=labels)
    (args.output / "config.json").write_text(json.dumps(
        dict(asset_revision=REVISION, source_episodes=seed_episodes, classes=OBJECTS,
             seed=args.seed, count=args.count, xy_jitter_max_m=0.045, yaw_jitter_max_rad=0.35), indent=2))


if __name__ == "__main__":
    main()
