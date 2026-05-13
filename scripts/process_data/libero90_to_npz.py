#!/usr/bin/env python3
from pathlib import Path

import cv2
import numpy as np


def decode_mp4(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return np.stack(frames, axis=0)


def main():

    src_candidates = [
        Path("/data/liwan/iVideoGPT/work_dirs/Datasets/libero/90"),
        Path("/data/liwan/iVideoGPT/work_dirs/Datasets/90"),
    ]
    src_root = next((p for p in src_candidates if p.exists()), None)
    if src_root is None:
        raise FileNotFoundError(
            f"cannot find source libero/90 in: {src_candidates}")
    dst_root = Path("/data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz/90")
    dst_root.mkdir(parents=True, exist_ok=True)

    episode_dirs = sorted([p for p in src_root.glob("*/*") if p.is_dir()])

    for episode_dir in episode_dirs:
        task_name = episode_dir.parent.name
        demo_id = episode_dir.name
        episode_key = f"{task_name}__{demo_id}"

        actions = np.load(episode_dir / "actions.npy")

        for view in ("head", "hand"):
            images = decode_mp4(episode_dir / f"{view}.mp4")

            t = min(images.shape[0], actions.shape[0])
            img_idx = np.linspace(0, images.shape[0] - 1,
                                  t).round().astype(np.int64)
            act_idx = np.linspace(0, actions.shape[0] - 1,
                                  t).round().astype(np.int64)

            aligned_images = images[img_idx].astype(np.uint8)
            aligned_actions = actions[act_idx]

            out_file = dst_root / f"{episode_key}__{view}.npz"
            np.savez_compressed(out_file,
                                image=aligned_images,
                                action=aligned_actions)

    print(f"Done. Output dir: {dst_root}")


if __name__ == "__main__":
    main()
