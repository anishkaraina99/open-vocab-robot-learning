
import json
import argparse
from pathlib import Path
from collections import defaultdict


# Task ordering must match the ordering used to define the experiments.
TASK_ORDER = [
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
    "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
    "pick_up_the_butter_and_place_it_in_the_basket",
    "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "pick_up_the_ketchup_and_place_it_in_the_basket",
    "pick_up_the_milk_and_place_it_in_the_basket",
    "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "pick_up_the_salad_dressing_and_place_it_in_the_basket",
    "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
]


# 1-based task indices for each held-out pair.
EXPERIMENTS = {
    1: [1, 2],
    2: [3, 4],
    3: [5, 6],
    4: [7, 8],
    5: [9, 10],
}


def task_from_demo(demo_path):
    """Extract task name from task_name/demo_name."""
    return demo_path.split("/")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="configs/libero_dataset_splits.json",
        help="Original train/val/test split config",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="configs/ood_experiments",
        help="Directory for generated experiment configs",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(input_path, "r") as f:
        original = json.load(f)

    # Verify that the input contains exactly the expected tasks.
    original_tasks = {
        task_from_demo(demo)
        for split in ["train", "val", "test"]
        for demo in original[split]
    }

    expected_tasks = set(TASK_ORDER)

    if original_tasks != expected_tasks:
        raise ValueError(
            "Task mismatch!\n"
            f"Missing: {expected_tasks - original_tasks}\n"
            f"Unexpected: {original_tasks - expected_tasks}"
        )

    for experiment_id, heldout_indices in EXPERIMENTS.items():

        heldout_tasks = {
            TASK_ORDER[i - 1] for i in heldout_indices
        }
        training_tasks = expected_tasks - heldout_tasks

        # Keep training and validation demonstrations only
        # for the 8 training tasks.
        new_split = {
            "seed": original["seed"],
            "train": [
                demo for demo in original["train"]
                if task_from_demo(demo) in training_tasks
            ],
            "val": [
                demo for demo in original["val"]
                if task_from_demo(demo) in training_tasks
            ],

            # Preserve test demonstrations for ALL 10 tasks.
            "test": list(original["test"]),
        }

        # Recalculate per-task counts.
        task_counts = defaultdict(
            lambda: {"train": 0, "val": 0, "test": 0, "total": 0}
        )

        for split_name in ["train", "val", "test"]:
            for demo in new_split[split_name]:
                task_name = task_from_demo(demo)
                task_counts[task_name][split_name] += 1
                task_counts[task_name]["total"] += 1

        new_split["task_counts"] = {
            task: dict(task_counts[task])
            for task in TASK_ORDER
        }

        # Save the experiment configuration.
        output_path = output_dir / f"experiment_{experiment_id}.json"

        with open(output_path, "w") as f:
            json.dump(new_split, f, indent=2)

        print(f"\nExperiment {experiment_id}")
        print(f"  Training tasks: {len(training_tasks)}")
        print(f"  Held-out tasks: {len(heldout_tasks)}")
        print(f"  Train demos:    {len(new_split['train'])}")
        print(f"  Val demos:      {len(new_split['val'])}")
        print(f"  Test demos:     {len(new_split['test'])}")
        print(f"  Saved: {output_path}")

        # Verify that no held-out task appears in train/val.
        for split_name in ["train", "val"]:
            split_tasks = {
                task_from_demo(demo)
                for demo in new_split[split_name]
            }
            assert split_tasks.isdisjoint(heldout_tasks)

        # Verify that all held-out tasks remain in test.
        test_tasks = {
            task_from_demo(demo)
            for demo in new_split["test"]
        }
        assert heldout_tasks.issubset(test_tasks)

    print("\nAll experiment splits generated successfully.")


if __name__ == "__main__":
    main()
