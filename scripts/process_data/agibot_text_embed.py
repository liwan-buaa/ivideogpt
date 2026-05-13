#!/usr/bin/env python3
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def parse_episode_key_from_head_path(head_path):
    if not isinstance(head_path, str):
        raise ValueError(f"videos.head must be str, got: {type(head_path)}")
    norm = head_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) < 3:
        raise ValueError(f"invalid videos.head path: {head_path}")
    task_name = parts[-3]
    ep_id = parts[-2]
    if not task_name or not ep_id:
        raise ValueError(f"invalid videos.head path: {head_path}")
    return f"{task_name}__{ep_id}"


def load_annotations(ann_path):
    with open(ann_path, "r") as f:
        items = json.load(f)
    if not isinstance(items, list):
        raise ValueError(f"annotation must be a list, got: {type(items)}")

    episode_to_text = {}
    skipped = 0
    for i, row in enumerate(items):
        if not isinstance(row, dict):
            raise ValueError(f"annotation[{i}] must be dict, got: {type(row)}")
        videos = row.get("videos", None)
        instructions = row.get("instructions", None)
        if not isinstance(videos, dict) or "head" not in videos:
            raise ValueError(f"annotation[{i}] missing videos.head")
        if not isinstance(instructions, list) or len(instructions) == 0:
            skipped += 1
            continue
        text = str(instructions[0]).strip()
        if len(text) == 0:
            skipped += 1
            continue
        ep_key = parse_episode_key_from_head_path(videos["head"])
        if ep_key in episode_to_text and episode_to_text[ep_key] != text:
            raise ValueError(
                f"conflicting instructions[0] for {ep_key}: "
                f"{episode_to_text[ep_key]!r} vs {text!r}"
            )
        episode_to_text[ep_key] = text

    keys = sorted(episode_to_text.keys())
    texts = [episode_to_text[k] for k in keys]
    return keys, texts, skipped


@torch.no_grad()
def encode_texts(texts, tokenizer, model, device, max_length, batch_size):
    all_vecs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="encode", leave=False):
        batch_text = texts[i:i + batch_size]
        encoded = tokenizer(
            batch_text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        out = model(**encoded)
        hidden = out.last_hidden_state  # [B, L, D]
        mask = encoded["attention_mask"].unsqueeze(-1).float()  # [B, L, 1]
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        all_vecs.append(pooled.detach().cpu().float().numpy())
    if len(all_vecs) == 0:
        return np.zeros((0, int(model.config.hidden_size)), dtype=np.float32)
    return np.concatenate(all_vecs, axis=0).astype(np.float32)


def write_split(ann_path, out_npz, tokenizer, model, device, max_length, batch_size):
    keys, texts, skipped = load_annotations(ann_path)
    print(f"[{Path(ann_path).name}] unique_episodes={len(keys)} skipped={skipped}")
    embeds = encode_texts(texts, tokenizer, model, device, max_length, batch_size)
    np.savez_compressed(
        out_npz,
        episode_keys=np.asarray(keys),
        text_embeds=embeds,
    )
    print(f"saved: {out_npz} shape={embeds.shape}")
    return int(embeds.shape[1]) if embeds.shape[0] > 0 else int(model.config.hidden_size)


def main():
    parser = argparse.ArgumentParser(description="Offline text embedding for Agibot annotations")
    parser.add_argument("--train_ann", type=str, default="work_dirs/Datasets/agibot/annotations_train.json")
    parser.add_argument("--eval_ann", type=str, default="work_dirs/Datasets/agibot/annotations_eval_small.json")
    parser.add_argument("--out_dir", type=str, default="work_dirs/Datasets/agibot_text_emb")
    parser.add_argument("--encoder_name_or_path", type=str, default="work_dirs/Checkpoints/bert-base-uncased")
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder_name_or_path, local_files_only=True)
    model = AutoModel.from_pretrained(args.encoder_name_or_path, local_files_only=True).eval().to(args.device)

    emb_dim = write_split(
        args.train_ann,
        out_dir / "train_text_emb.npz",
        tokenizer,
        model,
        args.device,
        args.max_length,
        args.batch_size,
    )
    write_split(
        args.eval_ann,
        out_dir / "eval_text_emb.npz",
        tokenizer,
        model,
        args.device,
        args.max_length,
        args.batch_size,
    )

    meta = {
        "encoder_name_or_path": args.encoder_name_or_path,
        "pooling": "mean",
        "instruction_rule": "instructions[0]",
        "embedding_dim": emb_dim,
        "max_length": args.max_length,
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved: {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
