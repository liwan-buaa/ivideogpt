#!/usr/bin/env python3
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg as imf
import numpy as np


EXCLUDED_TASKS = set()


def decode_mp4(path: Path, out_h: int, out_w: int) -> np.ndarray:
    gen = imf.read_frames(
        str(path),
        pix_fmt="rgb24",
        output_params=["-vf", f"scale={out_w}:{out_h}"],
    )
    meta = next(gen)

    width, height = meta["size"]
    frame_bytes = int(width) * int(height) * 3

    frames = []
    for frm in gen:
        if len(frm) != frame_bytes:
            raise RuntimeError(
                f"unexpected frame bytes in {path}: got {len(frm)} expected {frame_bytes}"
            )
        arr = np.frombuffer(frm, dtype=np.uint8).reshape(int(height), int(width), 3)
        frames.append(arr)

    if not frames:
        raise RuntimeError(f"no decodable frame in video: {path}")

    return np.stack(frames, axis=0)


def align_uniform(images: np.ndarray, actions: np.ndarray, t: int):
    img_idx = np.linspace(0, images.shape[0] - 1, t).round().astype(np.int64)
    act_idx = np.linspace(0, actions.shape[0] - 1, t).round().astype(np.int64)
    return images[img_idx].astype(np.uint8), actions[act_idx].astype(np.float32)


def _task_name_from_actions_rel(actions_rel: str) -> str:
    parts = Path(actions_rel).parts
    if len(parts) < 3:
        raise ValueError(f"invalid actions path in annotation: {actions_rel}")
    return parts[-3]


def _process_episode(task: Tuple[str, str, str, Dict[str, str], int, int, int, bool]) -> int:
    dataset_root_str, out_dir_str, actions_rel, videos, num_frames, out_h, out_w, skip_existing = task
    dataset_root = Path(dataset_root_str)
    out_dir = Path(out_dir_str)

    actions_path = dataset_root / actions_rel
    actions = np.load(actions_path).astype(np.float32)
    episode_key = actions_path.parent.relative_to(dataset_root).as_posix().replace("/", "__")

    saved = 0
    for view, rel_video in sorted(videos.items()):
        out_file = out_dir / f"{episode_key}__{view}.npz"
        if skip_existing and out_file.exists():
            continue

        video_path = dataset_root / rel_video
        images = decode_mp4(video_path, out_h=out_h, out_w=out_w)

        t = min(images.shape[0], actions.shape[0])
        if isinstance(num_frames, int) and num_frames > 0:
            t = min(t, num_frames)
        if t <= 0:
            raise RuntimeError(f"empty aligned length for {video_path}")

        aligned_images, aligned_actions = align_uniform(images, actions, t)
        np.savez_compressed(out_file, image=aligned_images, action=aligned_actions)
        saved += 1

    return saved


def _build_tasks(
    dataset_root: Path,
    out_dir: Path,
    samples: List[dict],
    out_h: int,
    out_w: int,
    skip_existing: bool,
) -> List[Tuple[str, str, str, Dict[str, str], int, int, int, bool]]:
    tasks = []
    for item in samples:
        actions_rel = item["actions"]
        task_name = _task_name_from_actions_rel(actions_rel)
        if task_name in EXCLUDED_TASKS:
            continue
        tasks.append(
            (
                str(dataset_root),
                str(out_dir),
                actions_rel,
                item["videos"],
                item.get("num_frames", -1),
                out_h,
                out_w,
                skip_existing,
            )
        )
    return tasks


def convert_split(
    dataset_root: Path,
    ann_file: Path,
    out_dir: Path,
    num_workers: int,
    out_h: int,
    out_w: int,
    skip_existing: bool,
) -> None:
    samples = json.load(open(ann_file, "r"))
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = _build_tasks(dataset_root, out_dir, samples, out_h, out_w, skip_existing)
    skipped = len(samples) - len(tasks)

    print(
        f"[{ann_file.name}] samples={len(samples)} -> {out_dir}, "
        f"workers={num_workers}, resize={out_h}x{out_w}, excluded={skipped}"
    )

    total_saved = 0
    total_episodes = len(tasks)

    if total_episodes == 0:
        print("  nothing to process")
        return

    if num_workers <= 1:
        for i, task in enumerate(tasks, 1):
            total_saved += _process_episode(task)
            if i % 20 == 0 or i == total_episodes:
                print(f"  progress {i}/{total_episodes} episodes, saved={total_saved}")
        return

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=num_workers) as pool:
        for i, saved in enumerate(pool.imap_unordered(_process_episode, tasks, chunksize=1), 1):
            total_saved += saved
            if i % 20 == 0 or i == total_episodes:
                print(f"  progress {i}/{total_episodes} episodes, saved={total_saved}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert Agibot dataset to npz format for training")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="/data/liwan/iVideoGPT/work_dirs/Datasets/agibot",
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="/shared/lw/agibot_npz",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=192,
    )
    parser.add_argument(
        "--width",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of worker processes for episode-level parallel conversion",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-generate existing npz files instead of skipping them",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_root = Path(args.out_root)

    train_ann = dataset_root / "annotations_train.json"
    eval_ann = dataset_root / "annotations_eval.json"

    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset root not found: {dataset_root}")
    if not train_ann.exists() or not eval_ann.exists():
        raise FileNotFoundError(
            f"annotation files not found: {train_ann}, {eval_ann}"
        )

    if args.height <= 0 or args.width <= 0:
        raise ValueError(f"invalid target size: {args.height}x{args.width}")

    skip_existing = not args.no_skip_existing

    convert_split(
        dataset_root,
        train_ann,
        out_root / "train",
        args.num_workers,
        args.height,
        args.width,
        skip_existing,
    )
    convert_split(
        dataset_root,
        eval_ann,
        out_root / "eval",
        args.num_workers,
        args.height,
        args.width,
        skip_existing,
    )

    print(f"Done. Output root: {out_root}")


if __name__ == "__main__":
    main()
