"""Fetch one recorded trajectory without downloading an entire LIBERO task file."""
import argparse
import io
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import h5py
import numpy as np

from .audit import DATASET

DATASET_ID = "yifengzhu-hf/LIBERO-datasets"
REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
BLOCK_SIZE = 512 * 1024


class HttpRanges(io.RawIOBase):
    def __init__(self, url, size):
        self.url = url
        self.size = size
        self.position = 0
        self.blocks = {}

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer):
        count = 0
        end = min(self.position + len(buffer), self.size)
        while self.position < end:
            start = self.position // BLOCK_SIZE * BLOCK_SIZE
            offset = self.position - start
            data = self.blocks.get(start)
            if data is None:
                last = min(start + BLOCK_SIZE, self.size) - 1
                request = Request(self.url, headers={"Range": f"bytes={start}-{last}"})
                for attempt in range(4):
                    try:
                        with urlopen(request, timeout=30) as response:
                            expected = f"bytes {start}-{last}/{self.size}"
                            if response.status != 206 or response.headers["Content-Range"] != expected:
                                raise ValueError(f"Unexpected byte range for {self.url}")
                            data = response.read()
                        if len(data) != last - start + 1:
                            raise ConnectionError("Incomplete range response")
                        break
                    except (OSError, ConnectionError):
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt)
                self.blocks[start] = data
            part = data[offset:offset + end - self.position]
            buffer[count:count + len(part)] = part
            count += len(part)
            self.position += len(part)
        return count


def source_metadata(target, dataset_dir):
    slug = f'pick_up_the_{target.replace(" ", "_")}_and_place_it_in_the_basket'
    filename = f"{slug}_demo.hdf5"
    path = dataset_dir / filename
    if path.is_file():
        return path, dict(source=str(path.resolve()), source_type="local HDF5")
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(DATASET_ID, filename=f"libero_object/{filename}", repo_type="dataset",
                     revision=REVISION)
    metadata = get_hf_file_metadata(url, timeout=30)
    if metadata.commit_hash != REVISION or metadata.size is None:
        raise ValueError("The dataset response did not match the pinned revision.")
    return HttpRanges(url, metadata.size), dict(source=url, source_type="HTTP byte ranges",
                                                 revision=REVISION, etag=metadata.etag,
                                                 dataset_size=metadata.size)


def save_sample(target, demo, dataset_dir, output):
    source, metadata = source_metadata(target, dataset_dir)
    with h5py.File(source, "r") as dataset:
        episode = dataset[f"data/{demo}"]
        states = episode["states"][:]
        pixels = episode["obs/agentview_rgb"]
        image_shape = pixels.shape
        selected = sorted({0, len(states) // 2, len(states) - 1})
        stored = np.stack([pixels[i] for i in selected])
        xml = episode.attrs["model_file"]
        convention = dataset["data"].attrs.get("macros_image_convention", "opengl")
        control_hz = json.loads(dataset["data"].attrs["env_args"])["env_kwargs"]["control_freq"]
    if isinstance(xml, bytes):
        xml = xml.decode()
    if isinstance(convention, bytes):
        convention = convention.decode()
    if len(image_shape) != 4 or len(states) != image_shape[0] or convention != "opengl":
        raise ValueError("Unexpected state/RGB layout or camera convention.")
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "trajectory.npz", states=states, stored_frames=stored,
                        stored_indices=np.asarray(selected))
    (output / "model.xml").write_text(xml)
    (output / "source.json").write_text(json.dumps(
        dict(metadata, target=target, demo=demo, steps=len(states), source_hz=control_hz,
             stored_rgb_indices=selected, image_convention=convention), indent=2))
    print(f"{target} | {demo} | {len(states)} states | {metadata['source_type']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--demo", default="demo_17")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save_sample(args.target, args.demo, args.dataset_dir, args.output)


if __name__ == "__main__":
    main()
