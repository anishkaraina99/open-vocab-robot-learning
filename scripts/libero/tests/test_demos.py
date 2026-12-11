import h5py
import numpy as np

hdf5_path = "/Users/anabellafalk/cs6758/LIBERO/libero/datasets/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5"

with h5py.File(hdf5_path, "r") as f:
    data = f["data"]

    demo_names = sorted(
        data.keys(),
        key=lambda x: int(x.split("_")[1])
    )

    print("Number of demonstrations:", len(demo_names))

    initial_states = {
        name: np.asarray(data[name]["states"][0])
        for name in demo_names
    }

    initial_robot_states = {
        name: np.asarray(data[name]["robot_states"][0])
        for name in demo_names
    }

    print("\nInitial state differences:")
    for i in range(min(10, len(demo_names))):
        for j in range(i + 1, min(10, len(demo_names))):
            a, b = demo_names[i], demo_names[j]

            state_diff = np.max(
                np.abs(initial_states[a] - initial_states[b])
            )

            robot_diff = np.max(
                np.abs(initial_robot_states[a] - initial_robot_states[b])
            )

            print(
                f"{a} vs {b}: "
                f"simulator={state_diff:.6f}, "
                f"robot={robot_diff:.6f}"
            )