
"""Closed-loop LIBERO evaluation using initial states from configured test demos."""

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


# Maps each target object to the language instruction used to evaluate it.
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


def instruction_for_object(object_name):
    """Return the language instruction associated with a target object."""
    task_name = OBJECT_TASK_NAMES[object_name]
    return task_name.replace("_", " ").capitalize() + "."


def object_instance_name(object_name):
    """Convert a human-readable object name to its BDDL instance name."""
    return object_name.replace(" ", "_") + "_1"


def read_evaluation_config(split_file):
    """
    Read test demonstrations and target objects from the split config.

    Expected test entries:
        task_name/demo_1

    Expected evaluation_objects structure:
        {
            "task_name": ["object 1", "object 2"]
        }
    """
    with open(split_file) as f:
        config = json.load(f)

    test_demos = config.get("test", [])
    evaluation_objects = config.get("evaluation_objects", {})

    if not test_demos:
        raise ValueError(f"No test demonstrations in {split_file}")

    if not evaluation_objects:
        raise ValueError(
            f"No evaluation_objects defined in {split_file}"
        )

    demos_by_task = {}

    for path in test_demos:
        if "/" not in path:
            raise ValueError(
                f"Invalid test demonstration path: {path}. "
                "Expected task_name/demo_name."
            )

        task_name, demo_name = path.split("/", 1)

        if not task_name or not demo_name:
            raise ValueError(
                f"Invalid test demonstration path: {path}"
            )

        demos_by_task.setdefault(task_name, []).append(demo_name)

    # Validate the configured evaluation tasks and objects.
    for task_name, objects in evaluation_objects.items():

        if task_name not in demos_by_task:
            raise ValueError(
                f"No test demonstrations found for configured task: "
                f"{task_name}"
            )

        if not objects:
            raise ValueError(
                f"No target objects specified for {task_name}"
            )

        if len(objects) != len(set(objects)):
            raise ValueError(
                f"Duplicate target objects specified for {task_name}"
            )

        for object_name in objects:
            if object_name not in OBJECT_TASK_NAMES:
                raise ValueError(
                    f"Unknown target object: {object_name}. "
                    f"Valid objects: {list(OBJECT_TASK_NAMES.keys())}"
                )

    return demos_by_task, evaluation_objects


def sort_demo_names(demo_names):
    """Sort demo_2 before demo_10, rather than lexicographically."""
    def demo_number(name):
        try:
            return int(name.split("_")[-1])
        except ValueError:
            raise ValueError(
                f"Unexpected demonstration name: {name}. "
                "Expected a name such as demo_1."
            )

    return sorted(demo_names, key=demo_number)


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
        raise ValueError(
            f"Unexpected BDDL goal structure: {original_goal}"
        )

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


def robot_state_from_obs(obs):
    """
    Reconstruct the live 9D robot-state vector from simulator observations.

    Representation:
        [gripper_qpos(2), eef_position(3), eef_quaternion(4)]
    """
    state = np.concatenate([
        np.asarray(obs["robot0_gripper_qpos"]).reshape(-1),
        np.asarray(obs["robot0_eef_pos"]).reshape(-1),
        np.asarray(obs["robot0_eef_quat"]).reshape(-1),
    ]).astype(np.float32)

    if state.shape != (9,):
        raise ValueError(
            f"Expected 9D robot state, got {state.shape}"
        )

    return state


def image_from_obs(obs, output_size=128):
    image = np.asarray(obs["agentview_image"])

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"Expected HxWx3 agentview image, got {image.shape}"
        )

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
    image = (
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .to(device) / 255.0
    )

    state = (
        torch.from_numpy(state)
        .float()
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():
        action = (
            model(image, state, language)[0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError(f"Invalid policy action: {action}")

    return np.clip(action, -1.0, 1.0)


def rollout_one(
    env,
    hdf5_path,
    demo_name,
    model,
    language,
    device,
    horizon,
    video_path,
    target_object,
):
    """
    Evaluate one target object from one demonstration's initial state.

    The demonstration's actions are NOT replayed. Only states[0] is used
    to initialize the simulator.
    """
    with h5py.File(hdf5_path, "r") as f:
        demo_key = f"data/{demo_name}"

        if demo_key not in f:
            raise KeyError(
                f"Missing {demo_key} in {hdf5_path}"
            )

        demo = f[demo_key]

        if "states" not in demo or len(demo["states"]) == 0:
            raise KeyError(
                f"{demo_key} has no simulator states"
            )

        if "robot_states" not in demo or len(demo["robot_states"]) == 0:
            raise KeyError(
                f"{demo_key} has no robot_states for input validation"
            )

        initial_state = np.asarray(demo["states"][0]).copy()

        reference_robot_state = (
            np.asarray(demo["robot_states"][0]).astype(np.float32)
        )

    # Reset and reconstruct the demonstration's initial simulator state.
    # This happens independently for every target object.
    env.reset()
    obs = env.set_init_state(initial_state)

    observed_robot_state = robot_state_from_obs(obs)

    if reference_robot_state.shape != (9,):
        raise ValueError(
            "Expected demo robot_states[0] to be 9D, "
            f"got {reference_robot_state.shape}"
        )

    state_max_abs_error = float(
        np.max(
            np.abs(observed_robot_state - reference_robot_state)
        )
    )

    if state_max_abs_error > 1e-3:
        print(
            "WARNING: simulator state at set_init_state differs from "
            "the stored demo robot_states[0] "
            f"(max abs error={state_max_abs_error:.6g}). "
            "Check state ordering, quaternion convention, and "
            "demo/environment versions.",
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
            raise RuntimeError(
                f"Could not create video {video_path}"
            )

    success = False
    steps = 0

    try:
        for t in range(horizon):

            if writer is not None:
                video_image = image_from_obs(
                    obs,
                    output_size=None
                )

                image = cv2.resize(
                    video_image,
                    (128, 128),
                    interpolation=cv2.INTER_AREA
                )

            else:
                image = image_from_obs(
                    obs,
                    output_size=128
                )

                video_image = None

            # At t=0, use the exact stored robot state representation.
            # After the first action, use live simulator observations.
            if t == 0:
                state = reference_robot_state.copy()
            else:
                state = robot_state_from_obs(obs)

            action = policy_action(
                model,
                image,
                state,
                language,
                device
            )

            if writer is not None:
                writer.write(
                    cv2.cvtColor(
                        video_image,
                        cv2.COLOR_RGB2BGR
                    )
                )

            obs, reward, done, info = env.step(action.tolist())

            steps = t + 1

            if check_target_success(
                env,
                object_instance_name(target_object)
            ):
                success = True
                break

            if done:
                break

    finally:
        if writer is not None:
            writer.release()

    return {
        "demo": demo_name,
        "success": bool(success),
        "steps": steps,
        "initial_state_max_abs_error": state_max_abs_error,
        "video": str(video_path) if video_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/lc_baseline/best.pt"
    )

    parser.add_argument(
        "--dataset-dir",
        default="LIBERO/libero/datasets/libero_object"
    )

    parser.add_argument(
        "--splits",
        default="configs/libero_dataset_splits.json",
        help="Split config containing test and evaluation_objects."
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=400
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--no-video",
        action="store_true"
    )

    parser.add_argument(
        "--output-dir",
        default="results/lc_baseline/test_rollouts"
    )

    args = parser.parse_args()

    if args.horizon < 1:
        parser.error("--horizon must be positive")

    dataset_dir = Path(args.dataset_dir)
    split_file = Path(args.splits)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    for path, label in [
        (dataset_dir, "dataset directory"),
        (split_file, "split manifest"),
        (checkpoint_path, "checkpoint"),
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"{label} not found: {path}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Device and model
    # ---------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Evaluation device:", device, flush=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model = LanguageConditionedPolicy(
        9,
        512,
        7,
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # ---------------------------------------------------------
    # Read evaluation configuration
    # ---------------------------------------------------------

    demos_by_task, evaluation_objects = read_evaluation_config(
        split_file
    )

    evaluation_pairs = [
        (task_name, object_name)
        for task_name, objects in evaluation_objects.items()
        for object_name in objects
    ]

    print("\nEvaluation configuration:", flush=True)

    total_rollouts = 0

    for task_name, objects in evaluation_objects.items():
        selected_demos = sort_demo_names(
            demos_by_task[task_name]
        )

        num_rollouts = len(selected_demos) * len(objects)
        total_rollouts += num_rollouts

        print(f"\nTask: {task_name}", flush=True)
        print(
            f"  Initial demonstrations: {selected_demos}",
            flush=True
        )
        print(
            f"  Target objects: {objects}",
            flush=True
        )
        print(
            f"  Rollouts: {num_rollouts}",
            flush=True
        )

    print(
        f"\nTotal evaluation rollouts: {total_rollouts}",
        flush=True
    )

    # ---------------------------------------------------------
    # Precompute language embeddings
    # ---------------------------------------------------------

    instructions = [
        instruction_for_object(object_name)
        for _, object_name in evaluation_pairs
    ]

    embeddings = encode_instructions(
        instructions
    ).detach().cpu()

    language = {
        pair: embeddings[i:i + 1].to(device)
        for i, pair in enumerate(evaluation_pairs)
    }

    # ---------------------------------------------------------
    # Load LIBERO benchmark tasks
    # ---------------------------------------------------------

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_object"]()

    task_lookup = {
        suite.get_task(i).name: suite.get_task(i)
        for i in range(suite.n_tasks)
    }

    # Validate all configured task names before starting rollouts.
    for task_name in evaluation_objects:
        if task_name not in task_lookup:
            raise ValueError(
                f"Task not found in LIBERO-Object benchmark: "
                f"{task_name}"
            )

    # ---------------------------------------------------------
    # Run evaluation
    # ---------------------------------------------------------

    all_results = []

    for task_name, objects in evaluation_objects.items():

        task = task_lookup[task_name]

        selected_demos = sort_demo_names(
            demos_by_task[task_name]
        )

        print(
            f"\n{'=' * 70}\n"
            f"Task: {task_name}\n"
            f"{'=' * 70}",
            flush=True
        )

        bddl = (
            Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )

        if not bddl.is_file():
            raise FileNotFoundError(
                f"BDDL file not found: {bddl}"
            )

        hdf5_path = (
            dataset_dir / f"{task_name}_demo.hdf5"
        )

        if not hdf5_path.is_file():
            raise FileNotFoundError(
                f"Task HDF5 not found: {hdf5_path}"
            )

        render_size = 128 if args.no_video else 512

        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_heights=render_size,
            camera_widths=render_size
        )

        env.seed(args.seed)

        try:
            for demo_name in selected_demos:

                print(
                    f"\n  Initial demonstration: {demo_name}",
                    flush=True
                )

                for object_name in objects:

                    print(
                        f"    Evaluating target: {object_name}",
                        flush=True
                    )

                    # Each rollout gets a unique video path.
                    video = None

                    if not args.no_video:
                        video = (
                            output_dir
                            / task_name
                            / (
                                f"{demo_name}_"
                                f"{object_name.replace(' ', '_')}.mp4"
                            )
                        )

                    result = rollout_one(
                        env=env,
                        hdf5_path=hdf5_path,
                        demo_name=demo_name,
                        model=model,
                        language=language[
                            (task_name, object_name)
                        ],
                        device=device,
                        horizon=args.horizon,
                        video_path=video,
                        target_object=object_name,
                    )

                    result["task_name"] = task_name
                    result["target_object"] = object_name
                    result["instruction"] = (
                        instruction_for_object(object_name)
                    )
                    result["initial_demo"] = demo_name

                    all_results.append(result)

                    print(
                        f"      "
                        f"{'SUCCESS' if result['success'] else 'FAILED'} "
                        f"({result['steps']} steps)",
                        flush=True
                    )

                    # Save progress after every rollout.
                    with open(
                        output_dir / "episodes.json",
                        "w"
                    ) as f:
                        json.dump(
                            all_results,
                            f,
                            indent=2
                        )

        finally:
            env.close()

    # ---------------------------------------------------------
    # Aggregate results by task and target object
    # ---------------------------------------------------------

    per_task_object = {}

    for task_name, objects in evaluation_objects.items():

        for object_name in objects:

            rows = [
                r for r in all_results
                if r["task_name"] == task_name
                and r["target_object"] == object_name
            ]

            wins = [
                r for r in rows
                if r["success"]
            ]

            key = (
                f"{task_name}__"
                f"{object_name.replace(' ', '_')}"
            )

            per_task_object[key] = {
                "task_name": task_name,
                "target_object": object_name,
                "episodes": len(rows),
                "successes": len(wins),
                "success_rate": (
                    len(wins) / len(rows)
                    if rows else 0.0
                ),
                "average_success_steps": (
                    float(
                        np.mean([
                            r["steps"] for r in wins
                        ])
                    )
                    if wins else None
                ),
            }

    # ---------------------------------------------------------
    # Overall summary
    # ---------------------------------------------------------

    successes = sum(
        r["success"] for r in all_results
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "dataset_dir": str(dataset_dir),
        "split_file": str(split_file),
        "split": "test",
        "initial_state_source": (
            "test demo simulator states[0]"
        ),
        "benchmark": "libero_object",
        "evaluation_objects": evaluation_objects,
        "num_tasks": len(evaluation_objects),
        "num_episodes": len(all_results),
        "num_successes": int(successes),
        "success_rate": (
            successes / len(all_results)
            if all_results else 0.0
        ),
        "horizon": args.horizon,
        "task_object_results": per_task_object,
        "episodes": all_results,
    }

    with open(
        output_dir / "summary.json",
        "w"
    ) as f:
        json.dump(
            summary,
            f,
            indent=2
        )

    print(
        f"\n{'=' * 70}\n"
        f"OVERALL RESULTS\n"
        f"{'=' * 70}",
        flush=True
    )

    print(
        f"Successful rollouts: {successes}/{len(all_results)}",
        flush=True
    )

    print(
        f"Overall success rate: {summary['success_rate']:.1%}",
        flush=True
    )

    print(
        "\nPer-task, per-object results:",
        flush=True
    )

    for key, result in per_task_object.items():
        print(
            f"  {result['task_name']} | "
            f"{result['target_object']}: "
            f"{result['successes']}/{result['episodes']} "
            f"({result['success_rate']:.1%})",
            flush=True
        )

    print(
        f"\nSaved results to: {output_dir}",
        flush=True
    )

    print(
        f"Summary: {output_dir / 'summary.json'}",
        flush=True
    )


if __name__ == "__main__":
    main()
