
import os
import json
import h5py
import numpy as np

DATASET_DIR = (
    "/Users/anabellafalk/cs6758/LIBERO/libero/datasets/libero_object"
)

OUTPUT = "configs/ood_experiments/ood_object_experiment.json"

SEED = 42
TEST_DEMOS_PER_SCENE = 3

# Experiment scene IDs, independent of LIBERO benchmark ordering.
HELDOUT_SCENES = [1, 9]
TEST_SCENES = [2, 4]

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
    10: "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
}

# Reverse mapping: task name -> experiment scene ID.
TASK_NAME_TO_SCENE_ID = {
    task_name: scene_id
    for scene_id, task_name in SCENE_ID_TO_NAME.items()
}

rng = np.random.default_rng(SEED)

splits = {
    "seed": SEED,
    "train": [],
    "val": [],
    "test": [],
    "task_counts": {}
}

total_demos = 0

# --------------------------------------------------
# 1. Find dataset task files by name
# --------------------------------------------------

dataset_files = [
    filename
    for filename in os.listdir(DATASET_DIR)
    if filename.endswith("_demo.hdf5")
]

# Build task-name -> filename mapping.
TASK_NAME_TO_FILE = {
    filename.removesuffix("_demo.hdf5"): filename
    for filename in dataset_files
}

# --------------------------------------------------
# 2. Process demonstrations using task names
# --------------------------------------------------

for task_name in sorted(TASK_NAME_TO_SCENE_ID):

    scene_id = TASK_NAME_TO_SCENE_ID[task_name]

    filename = TASK_NAME_TO_FILE[task_name]
    filepath = os.path.join(DATASET_DIR, filename)

    with h5py.File(filepath, "r") as f:

        demos = sorted(
            f["data"].keys(),
            key=lambda x: int(x.split("_")[1])
        )

        n = len(demos)
        total_demos += n

        # Scenes 1 and 9 are excluded from training.
        if scene_id in HELDOUT_SCENES:
            train_demos = []
        else:
            # Use all demonstrations from training scenes.
            train_demos = demos.copy()

        # No validation set.
        val_demos = []

        # Select random test demonstrations from Scenes 2 and 6.
        if scene_id in TEST_SCENES:

            if n < TEST_DEMOS_PER_SCENE:
                raise ValueError(
                    f"Scene {scene_id} ({task_name}) has only "
                    f"{n} demonstrations; need "
                    f"{TEST_DEMOS_PER_SCENE}."
                )

            test_demos = rng.choice(
                demos,
                size=TEST_DEMOS_PER_SCENE,
                replace=False
            ).tolist()

        else:
            test_demos = []

        # Store task and demonstration names together.
        splits["train"].extend(
            [f"{task_name}/{demo}" for demo in train_demos]
        )

        splits["val"].extend(
            [f"{task_name}/{demo}" for demo in val_demos]
        )

        splits["test"].extend(
            [f"{task_name}/{demo}" for demo in test_demos]
        )

        splits["task_counts"][task_name] = {
            "scene_id": scene_id,
            "train": len(train_demos),
            "val": len(val_demos),
            "test": len(test_demos),
            "total": n
        }

        print(
            f"\nScene {scene_id}: {task_name}\n"
            f"  Total: {n} | "
            f"Train: {len(train_demos)} | "
            f"Val: {len(val_demos)} | "
            f"Test: {len(test_demos)}"
        )

# --------------------------------------------------
# 3. Shuffle combined training and test lists
# --------------------------------------------------

rng.shuffle(splits["train"])
rng.shuffle(splits["test"])

# --------------------------------------------------
# 4. Verify the split
# --------------------------------------------------

assert len(splits["val"]) == 0

# Verify held-out scenes are absent from training.
for scene_id in HELDOUT_SCENES:

    task_name = SCENE_ID_TO_NAME[scene_id]

    assert not any(
        demo.startswith(task_name + "/")
        for demo in splits["train"]
    ), f"Held-out scene {scene_id} found in training!"

# Verify training scenes are present in training.
for scene_id, task_name in SCENE_ID_TO_NAME.items():

    if scene_id not in HELDOUT_SCENES:
        assert any(
            demo.startswith(task_name + "/")
            for demo in splits["train"]
        ), f"Training scene {scene_id} missing from training!"

# Verify exactly 3 test demonstrations per evaluation scene.
assert len(splits["test"]) == (
    len(TEST_SCENES) * TEST_DEMOS_PER_SCENE
)

for scene_id in TEST_SCENES:

    task_name = SCENE_ID_TO_NAME[scene_id]

    scene_test_demos = [
        demo for demo in splits["test"]
        if demo.startswith(task_name + "/")
    ]

    assert len(scene_test_demos) == TEST_DEMOS_PER_SCENE

# Verify all test demonstrations are also in training.
assert set(splits["test"]).issubset(set(splits["train"]))

# --------------------------------------------------
# 5. Save split manifest
# --------------------------------------------------

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

with open(OUTPUT, "w") as out:
    json.dump(splits, out, indent=2)

# --------------------------------------------------
# 6. Print overall statistics
# --------------------------------------------------

print("\n========== EXPERIMENT SUMMARY ==========")
print("Total demonstrations:", total_demos)
print("Training demonstrations:", len(splits["train"]))
print("Validation demonstrations:", len(splits["val"]))
print("Test demonstrations:", len(splits["test"]))

# Count frames across each split.
for split in ["train", "val", "test"]:

    total_frames = 0

    for demo_path in splits[split]:

        task_name, demo_name = demo_path.split("/", 1)

        filename = TASK_NAME_TO_FILE[task_name]
        filepath = os.path.join(DATASET_DIR, filename)

        with h5py.File(filepath, "r") as f:
            total_frames += len(
                f["data"][demo_name]["actions"]
            )

    print(
        f"{split}: {len(splits[split])} demos, "
        f"{total_frames} frames"
    )

# --------------------------------------------------
# 7. Print selected test demonstrations
# --------------------------------------------------

print("\nSelected test demonstrations:")

for demo in splits["test"]:
    print(" ", demo)

print("\nAll split checks passed.")
print("Saved splits to:", OUTPUT)
