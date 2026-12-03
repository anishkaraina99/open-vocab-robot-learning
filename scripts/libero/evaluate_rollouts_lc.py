"""Closed-loop LIBERO evaluation from held-out demonstration initial states."""
import sys
import json
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

sys.path.insert(0, "src/policies")

from lc_model import LanguageConditionedPolicy
from encode_text_embeddings import encode_instructions

SCENE_ID_TO_NAME = {
    1: "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    2: "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
    3: "pick_up_the_butter_and_place_it_in_the_basket",
    4: "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
    5: "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    6: "pick_up_the_ketchup_and_place_it_in_the_basket",
    7: "pick_up_the_milk_and_place_it_in_the_basket",
    8: "pick_up_the_orange_juice_and_place_it_in_the_basket",
    9: "pick_up_the_salad_dressing_and_place_it_in_the_basket",
    10: "pick_up_the_tomato_sauce_and_place_it_in_the_basket"
}

SCENE_OBJECTS = {
    1 : ["alphabet soup", "salad dressing", "tomato sauce", "milk", "cream cheese", "butter"],
    2 : ["bbq sauce", "chocolate pudding", "cream cheese", "ketchup", "alphabet soup", "salad dressing"],
    3 : ["butter", "tomato sauce", "ketchup", "bbq sauce", "orange juice", "chocolate pudding"],
    4 : ["chocolate pudding", "salad dressing", "ketchup", "bbq sauce", "orange juice", "alphabet soup"],
    5 : ["cream cheese", "alphabet soup", "tomato sauce", "orange juice", "milk", "butter"],
    6 : ["ketchup", "alphabet soup", "bbq sauce", "milk", "salad dressing", "cream cheese"],
    7 : ["milk", "orange juice", "cream cheese", "butter", "chocolate pudding", "tomato sauce"],
    8 : ["orange juice", "salad dressing", "ketchup", "bbq sauce", "butter", "chocolate pudding"],
    9 : ["salad dressing", "alphabet soup", "tomato sauce", "milk", "ketchup", "cream cheese"],
    10 : ["tomato sauce", "orange juice", "milk", "bbq sauce", "chocolate pudding", "butter"]
}

OBJECT_TASK_NAMES = {
    "alphabet soup": "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    "bbq sauce": "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
    "butter": "pick_up_the_butter_and_place_it_in_the_basket",
    "chocolate pudding": "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
    "cream cheese": "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "ketchup": "pick_up_the_ketchup_and_place_it_in_the_basket",
    "milk": "pick_up_the_milk_and_place_it_in_the_basket",
    "orange juice": "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "salad dressing": "pick_up_the_salad_dressing_and_place_it_in_the_basket",
    "tomato sauce": "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
}

EVALUATION_PAIRS = [
    (scene_id, object_name)
    for scene_id, objects in SCENE_OBJECTS.items()
    for object_name in objects
]

assert len(EVALUATION_PAIRS) == 60

def instruction_for_object(object_name):
    task_name = OBJECT_TASK_NAMES[object_name]
    return task_name.replace("_", " ").capitalize() + "."


def object_instance_name(object_name):
    """Convert a human-readable object name to its BDDL instance name."""
    return object_name.replace(" ", "_") + "_1"


def check_target_success(env, target_object_instance):
    """
    Check whether the specified object is inside the basket
    using LIBERO's native In predicate.
    """
    # OffScreenRenderEnv wraps the actual BDDL domain environment.
    domain_env = env.env

    original_goal = domain_env.parsed_problem["goal_state"]

    if not original_goal:
        raise ValueError("Environment has no parsed BDDL goal.")

    if len(original_goal[0]) != 3:
        raise ValueError(f"Unexpected BDDL goal structure: {original_goal}")

    original_predicate = original_goal[0][0]
    basket_region = original_goal[0][2]

    if original_predicate.lower() != "in":
        raise ValueError(
            f"Expected native In predicate, got {original_predicate!r}"
        )

    if target_object_instance not in domain_env.object_states_dict:
        raise KeyError(
            f"Object {target_object_instance!r} not found. "
            f"Available objects: "
            f"{list(domain_env.object_states_dict.keys())}"
        )

    if basket_region not in domain_env.object_states_dict:
        raise KeyError(
            f"Basket region {basket_region!r} not found."
        )

    try:
        domain_env.parsed_problem["goal_state"] = [
            (original_predicate, target_object_instance, basket_region)
        ]

        return bool(domain_env._check_success())

    finally:
        domain_env.parsed_problem["goal_state"] = original_goal


def read_test_demos(split_file):
    with open(split_file) as f:
        split = json.load(f)

    demos = split.get("test", [])
    if not demos:
        raise ValueError(f"No test demonstrations in {split_file}")
    
    return [(p.split("/", 1)[0], p.split("/", 1)[1]) for p in demos]


def robot_state_from_obs(obs):
    # Reconstruct the live 9D robot-state vector from simulator observations.
    # This is intended to match the dataset's robot_states representation:
    # [gripper_qpos(2), eef_position(3), eef_quaternion(4)].
    # The first rollout action uses demo["robot_states"][0] directly to ensure
    # the initial policy input exactly matches the stored training representation.
    state = np.concatenate([
        np.asarray(obs["robot0_gripper_qpos"]).reshape(-1),
        np.asarray(obs["robot0_eef_pos"]).reshape(-1),
        np.asarray(obs["robot0_eef_quat"]).reshape(-1),
    ]).astype(np.float32)

    if state.shape != (9,):
        raise ValueError(f"Expected 9D robot state, got {state.shape}")
    
    return state


def image_from_obs(obs, output_size=128):
    image = np.asarray(obs["agentview_image"])

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 agentview image, got {image.shape}")

    image = np.rot90(image, 2)
    image = np.ascontiguousarray(image)

    if output_size is not None:
        image = cv2.resize(
            image,
            (output_size, output_size),
            interpolation=cv2.INTER_AREA
        )

    return image


def policy_action(model, image, state, language, device):
    image = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    state = torch.from_numpy(state).float().unsqueeze(0).to(device)

    with torch.inference_mode():
        action = model(image, state, language)[0].cpu().numpy().astype(np.float32)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError(f"Invalid policy action: {action}")
    
    return np.clip(action, -1.0, 1.0)


def rollout_one(env, hdf5_path, demo_name, model, language, device,
                horizon, video_path, target_object):
    with h5py.File(hdf5_path, "r") as f:
        demo_key = f"data/{demo_name}"

        if demo_key not in f:
            raise KeyError(f"Missing {demo_key} in {hdf5_path}")
        demo = f[demo_key]

        if "states" not in demo or len(demo["states"]) == 0:
            raise KeyError(f"{demo_key} has no simulator states")
        if "robot_states" not in demo or len(demo["robot_states"]) == 0:
            raise KeyError(f"{demo_key} has no robot_states for input validation")
        initial_state = np.asarray(demo["states"][0]).copy()
        reference_robot_state = np.asarray(demo["robot_states"][0]).astype(np.float32)

    # Reconstruct the held-out demo's initial state; do not replay its actions.
    env.reset()
    obs = env.set_init_state(initial_state)
    observed_robot_state = robot_state_from_obs(obs)
    if reference_robot_state.shape != (9,):
        raise ValueError(
            f"Expected demo robot_states[0] to be 9D, got {reference_robot_state.shape}"
        )
    state_max_abs_error = float(
        np.max(np.abs(observed_robot_state - reference_robot_state))
    )
    if state_max_abs_error > 1e-3:
        print(
            "WARNING: simulator state at set_init_state differs from the "
            f"stored demo robot_states[0] (max abs error={state_max_abs_error:.6g}). "
            "Check state ordering, quaternion convention, and demo/environment versions.",
            flush=True,
        )

    writer = None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            20,
            (512, 512)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create video {video_path}")

    success, steps = False, 0
    try:
        for t in range(horizon):
            # High-resolution image for video recording.
            video_image = image_from_obs(obs, output_size=None)

            # Low-resolution image for policy input.
            image = cv2.resize(
                video_image,
                (128, 128),
                interpolation=cv2.INTER_AREA
            )

            # At t=0, use the exact precomputed state representation that
            # was supplied to the policy during training. After the first
            # environment step, construct the current state from live
            # simulator observations (the policy cannot use future demo data).
            if t == 0:
                state = reference_robot_state.copy()
            else:
                state = robot_state_from_obs(obs)

            action = policy_action(model, image, state, language, device)
            if writer is not None:
                video_frame = cv2.resize(
                    video_image,
                    (512, 512),
                    interpolation=cv2.INTER_CUBIC
                )
                writer.write(cv2.cvtColor(video_frame, cv2.COLOR_RGB2BGR))
            obs, reward, done, info = env.step(action.tolist())
            steps = t + 1

            if check_target_success(env, object_instance_name(target_object)):
                success = True
                break
            if done:
                break
    finally:
        if writer is not None:
            writer.release()

    return {"demo": demo_name, "success": bool(success), "steps": steps,
            "initial_state_max_abs_error": state_max_abs_error,
            "video": str(video_path) if video_path else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/lc_baseline/best.pt")
    parser.add_argument("--dataset-dir", default="LIBERO/libero/datasets/libero_object")
    parser.add_argument("--splits", default="configs/libero_dataset_splits.json")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output-dir", default="results/lc_baseline/test_rollouts")
    args = parser.parse_args()

    if args.horizon < 1:
        parser.error("--horizon must be positive")

    dataset_dir, split_file = Path(args.dataset_dir), Path(args.splits)
    checkpoint_path, output_dir = Path(args.checkpoint), Path(args.output_dir)
    for path, label in [(dataset_dir, "dataset directory"),
                        (split_file, "split manifest"),
                        (checkpoint_path, "checkpoint")]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Evaluation device:", device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = LanguageConditionedPolicy(9, 512, 7, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_demos = read_test_demos(split_file)

    # Precompute one CLIP embedding for each scene/object instruction.
    instructions = [
        instruction_for_object(object_name)
        for _, object_name in EVALUATION_PAIRS
    ]

    embeddings = encode_instructions(instructions).detach().cpu()

    language = {
        pair: embeddings[i:i+1].to(device)
        for i, pair in enumerate(EVALUATION_PAIRS)
    }

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task_lookup = {suite.get_task(i).name: suite.get_task(i) for i in range(suite.n_tasks)}

    all_results = []

    # We assume scene IDs 1-10 correspond to the task order
    # in the LIBERO-Object benchmark.
    if suite.n_tasks != len(SCENE_OBJECTS):
        raise ValueError(
            f"Expected {len(SCENE_OBJECTS)} LIBERO-Object tasks, "
            f"found {suite.n_tasks}"
        )

    # Group held-out demos by task.
    demos_by_task = {}
    for task_name, demo_name in test_demos:
        demos_by_task.setdefault(task_name, []).append(demo_name)

    for scene_id, objects in SCENE_OBJECTS.items():
        # Retrieve the original LIBERO task associated with this scene.
        task_name = SCENE_ID_TO_NAME[scene_id]
        task = task_lookup[task_name]

        if task_name not in demos_by_task:
            raise ValueError(
                f"No held-out demonstrations found for scene {scene_id}, "
                f"task {task_name}"
            )

        demos = demos_by_task[task_name]

        selected_demos = sorted(
            demos,
            key=lambda x: int(x.split("_")[1])
        )

        if not selected_demos:
            raise ValueError(
                f"No held-out demonstrations found for scene {scene_id}"
            )

        print(
            f"\nUsing {len(selected_demos)} held-out initial demos: "
            f"{selected_demos}",
            flush=True
        )

        bddl = (
            Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )

        if not bddl.is_file():
            raise FileNotFoundError(f"BDDL file not found: {bddl}")

        hdf5_path = dataset_dir / f"{task_name}_demo.hdf5"

        if not hdf5_path.is_file():
            raise FileNotFoundError(f"Task HDF5 not found: {hdf5_path}")

        print(
            f"\nScene {scene_id}: {task_name}",
            flush=True
        )

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=512,
            camera_widths=512
        )
        env.seed(args.seed)

        try:
            for demo_name in selected_demos:
                print(f"\n  Initial demo: {demo_name}", flush=True)

                for object_name in objects:
                    print(
                        f"  Evaluating target: {object_name}",
                        flush=True
                    )

                    video = None
                    if not args.no_video:
                        video = (
                            output_dir
                            / f"scene_{scene_id:02d}"
                            / f"{object_name.replace(' ', '_')}.mp4"
                        )

                    result = rollout_one(
                        env=env,
                        hdf5_path=hdf5_path,
                        demo_name=demo_name,
                        model=model,
                        language=language[(scene_id, object_name)],
                        device=device,
                        horizon=args.horizon,
                        video_path=video,
                        target_object=object_name,
                    )

                    result["scene_id"] = scene_id
                    result["task_name"] = task_name
                    result["target_object"] = object_name
                    result["instruction"] = instruction_for_object(object_name)
                    result["initial_demo"] = demo_name

                    all_results.append(result)

                    print(
                        f"    {'SUCCESS' if result['success'] else 'FAILED'} "
                        f"({result['steps']} steps)",
                        flush=True
                    )

                    # Save progress after every rollout.
                    with open(output_dir / "episodes.json", "w") as f:
                        json.dump(all_results, f, indent=2)
        
        finally:
            env.close()

    per_scene_object = {}

    for scene_id, object_name in EVALUATION_PAIRS:
        rows = [
            r for r in all_results
            if r["scene_id"] == scene_id
            and r["target_object"] == object_name
        ]

        wins = [r for r in rows if r["success"]]

        per_scene_object[f"scene_{scene_id}_{object_name.replace(' ', '_')}"] = {
            "scene_id": scene_id,
            "target_object": object_name,
            "episodes": len(rows),
            "successes": len(wins),
            "success_rate": len(wins) / len(rows) if rows else 0.0,
            "average_success_steps": (
                float(np.mean([r["steps"] for r in wins]))
                if wins else None
            ),
        }

    successes = sum(r["success"] for r in all_results)

    summary = {
        "checkpoint": str(checkpoint_path),
        "dataset_dir": str(dataset_dir),
        "split": "test",
        "initial_state_source": "held-out demo states[0]",
        "benchmark": "libero_object",
        "evaluation_design": "10 scenes x 6 target objects",
        "num_episodes": len(all_results),
        "num_successes": int(successes),
        "success_rate": (
            successes / len(all_results) if all_results else 0.0
        ),
        "horizon": args.horizon,
        "scene_object_results": per_scene_object,
        "episodes": all_results,
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nOverall success: {successes}/{len(all_results)} "
        f"({summary['success_rate']:.1%})"
    )
    print("Saved:", output_dir / "summary.json")


if __name__ == "__main__":
    main()
