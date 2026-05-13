import copy
import os
import warnings

current_path = os.getcwd()
print("current_path is: ", current_path)

import numpy as np
import torch
from tqdm import tqdm, trange
import time
import sys
from datetime import timedelta

import argparse
import json
import logging
import math
import os
import random
from pathlib import Path
import imageio

import datasets
import torch
from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from accelerate.logging import get_logger
from accelerate.utils import set_seed, ProjectConfiguration
from tqdm.auto import tqdm
import torchvision.transforms as T
import torchvision.transforms.functional as TVF

from safetensors.torch import load_file, save_file
import transformers
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers import (
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    SchedulerType,
    get_scheduler,
)
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version

from ivideogpt.vq_model.compressive_vq_model_rect import CompressiveVQModel
from ivideogpt.transformer import HeadModelWithAction, HeadModelWithText
from ivideogpt.utils.video_metric import Evaluator, FeatureStats
from ivideogpt.data import *
from peft import LoraConfig, TaskType, get_peft_model
from einops import rearrange

# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.39.0.dev0")

logger = get_logger(__name__)

require_version(
    "datasets>=1.8.0",
    "To fix: pip install -r examples/pytorch/language-modeling/requirements.txt"
)

MODEL_CONFIG_CLASSES = list(MODEL_MAPPING.keys())


def _resolve_split_dir(dataset_path, split_name):
    root = Path(dataset_path)
    if root.name in ("train", "eval"):
        if root.name == split_name:
            return root
        sibling = root.parent / split_name
        if sibling.exists():
            return sibling
        raise FileNotFoundError(
            f"cannot resolve split '{split_name}' from {dataset_path}")
    split_dir = root / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"split dir not found: {split_dir}")
    return split_dir


def _group_episode_views(npz_dir):
    files = sorted(Path(npz_dir).glob("*.npz"))
    episode_to_views = {}
    for fp in files:
        stem = fp.stem
        if "__" not in stem:
            continue
        ep_key, view = stem.rsplit("__", 1)
        if ep_key not in episode_to_views:
            episode_to_views[ep_key] = {}
        episode_to_views[ep_key][view] = fp
    return episode_to_views


def _parse_episode_key_from_head_path(head_path):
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


def load_episode_keys_from_annotations(annotation_path):
    ann_path = Path(annotation_path)
    if not ann_path.exists():
        raise FileNotFoundError(
            f"annotation file not found: {annotation_path}")

    with open(ann_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"annotation must be a list, got: {type(data)}")

    keys = []
    for i, sample in enumerate(data):
        if not isinstance(sample, dict):
            raise ValueError(
                f"annotation[{i}] must be dict, got: {type(sample)}")
        videos = sample.get("videos", None)
        if not isinstance(videos, dict):
            raise ValueError(f"annotation[{i}] missing videos dict")
        if "head" not in videos:
            raise ValueError(f"annotation[{i}] missing videos.head")
        keys.append(_parse_episode_key_from_head_path(videos["head"]))

    return set(keys)


class AgibotEpisodeDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        split_dir,
        train,
        load_action,
        frame_height,
        frame_width,
        model_resolution,
        random_selection,
        random_shuffle,
        goal_conditioned,
        segment_length,
        context_length,
        stepsize,
        segment_horizon,
        random_resized_crop_scale,
        random_resized_crop_ratio,
        brightness,
        contrast,
        saturation,
        hue,
        no_aug,
        maxsize=None,
        load_text=False,
        text_emb_path=None,
        text_missing_ok=False,
        annotations_path=None,
    ):
        self.split_dir = Path(split_dir)
        self.train = train
        self.load_action = load_action
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.model_resolution = model_resolution
        self.random_selection = random_selection
        self.random_shuffle = random_shuffle
        self.goal_conditioned = goal_conditioned
        self.segment_length = segment_length
        self.context_length = context_length
        self.stepsize = stepsize
        self.segment_horizon = segment_horizon or segment_length
        self.random_resized_crop_scale = random_resized_crop_scale
        self.random_resized_crop_ratio = random_resized_crop_ratio
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.no_aug = no_aug
        self.display_key = "image"
        self.load_text = load_text
        self.text_emb_path = text_emb_path
        self.text_missing_ok = text_missing_ok

        self.episode_to_views = _group_episode_views(self.split_dir)
        self.episode_keys = sorted(k for k, v in self.episode_to_views.items()
                                   if len(v) > 0)
        if annotations_path is not None:
            ann_keys = load_episode_keys_from_annotations(annotations_path)
            self.episode_keys = [k for k in self.episode_keys if k in ann_keys]
        if maxsize is not None:
            state = random.getstate()
            random.seed(0)
            self.episode_keys = random.choices(self.episode_keys, k=maxsize)
            random.setstate(state)
        self.size = len(self.episode_keys)
        if self.size == 0:
            raise ValueError(
                f"[AgibotEpisodeDataset] no episodes in {self.split_dir}")

        if self.load_text:
            if self.text_emb_path is None:
                raise ValueError("load_text=True requires text_emb_path.")
            text_npz = np.load(self.text_emb_path, allow_pickle=True)
            episode_keys = text_npz["episode_keys"]
            text_embeds = text_npz["text_embeds"].astype(np.float32)
            if episode_keys.shape[0] != text_embeds.shape[0]:
                raise ValueError(
                    f"text embedding file mismatch: keys={episode_keys.shape[0]} embeds={text_embeds.shape[0]}"
                )
            self.text_embed_map = {
                str(k): text_embeds[i]
                for i, k in enumerate(episode_keys)
            }
            self.text_embed_dim = int(text_embeds.shape[1])

        print(
            f"[AgibotEpisodeDataset] split={self.split_dir.name} episodes={self.size}"
        )

    @staticmethod
    def get_crop_params(img, scale, ratio):
        _, height, width = TVF.get_dimensions(img)
        area = min(height, width)**2
        log_ratio = torch.log(torch.tensor(ratio))
        for _ in range(10):
            target_area = area * torch.empty(1).uniform_(scale[0],
                                                         scale[1]).item()
            aspect_ratio = torch.exp(
                torch.empty(1).uniform_(log_ratio[0], log_ratio[1])).item()
            w = int(round(math.sqrt(target_area * aspect_ratio)))
            h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < w <= width and 0 < h <= height:
                i = torch.randint(0, height - h + 1, size=(1, )).item()
                j = torch.randint(0, width - w + 1, size=(1, )).item()
                return i, j, h, w
        in_ratio = float(width) / float(height)
        if in_ratio < min(ratio):
            w = width
            h = int(round(w / min(ratio)))
        elif in_ratio > max(ratio):
            h = height
            w = int(round(h * max(ratio)))
        else:
            w = width
            h = height
        i = (height - h) // 2
        j = (width - w) // 2
        return i, j, h, w

    @staticmethod
    def get_jittor_params(brightness, contrast, saturation, hue):
        fn_idx = torch.randperm(4)
        b = None if brightness is None else float(
            torch.empty(1).uniform_(brightness[0], brightness[1]))
        c = None if contrast is None else float(
            torch.empty(1).uniform_(contrast[0], contrast[1]))
        s = None if saturation is None else float(
            torch.empty(1).uniform_(saturation[0], saturation[1]))
        h = None if hue is None else float(
            torch.empty(1).uniform_(hue[0], hue[1]))
        return fn_idx, b, c, s, h

    def get_segment(self, episode, action=None):
        if self.goal_conditioned:
            seg_len = self.segment_length - 1
            stepsize = max(1,
                           len(episode) //
                           seg_len) if self.stepsize * seg_len > len(
                               episode) else self.stepsize
            start = np.random.randint(
                max(len(episode) - stepsize * seg_len + 1, 1))
            images = [
                episode[min(start + stepsize * i,
                            len(episode) - 1)] for i in range(seg_len)
            ]
            images = images[-1:] + images
            actions = None
        elif self.random_shuffle:
            stepsize = max(1,
                           len(episode) // self.segment_horizon
                           ) if self.stepsize * self.segment_horizon > len(
                               episode) else self.stepsize
            start = np.random.randint(
                max(len(episode) - stepsize * self.segment_horizon + 1, 1))
            idx = np.random.choice(self.segment_horizon,
                                   self.segment_length,
                                   replace=False)
            images = [
                episode[min(start + stepsize * i,
                            len(episode) - 1)] for i in idx
            ]
            actions = None
        elif self.random_selection:
            stepsize = max(1,
                           len(episode) // self.segment_horizon
                           ) if self.stepsize * self.segment_horizon > len(
                               episode) else self.stepsize
            start = np.random.randint(
                max(len(episode) - stepsize * self.segment_horizon + 1, 1))
            all_images = [
                step for step in episode[start:start +
                                         stepsize * self.segment_horizon]
            ]
            context_images = all_images[:stepsize *
                                        self.context_length:stepsize]
            after_images = all_images[stepsize * self.context_length:]
            idx = np.random.choice(
                len(after_images),
                min(len(after_images),
                    self.segment_length - self.context_length),
                replace=False,
            )
            idx = np.sort(idx)
            after_images = [after_images[i] for i in idx]
            images = context_images + after_images
            if action is not None:
                all_actions = [
                    a for a in action[start:start +
                                      stepsize * self.segment_horizon]
                ]
                context_actions = all_actions[:stepsize *
                                              self.context_length:stepsize]
                after_actions = all_actions[stepsize * self.context_length:]
                after_actions = [after_actions[i] for i in idx]
                actions = context_actions + after_actions
            else:
                actions = None
        else:
            stepsize = max(1,
                           len(episode) // self.segment_length
                           ) if self.stepsize * self.segment_length > len(
                               episode) else self.stepsize
            start = np.random.randint(
                max(len(episode) - stepsize * self.segment_length + 1, 1))
            images = [
                step
                for step in episode[start:start +
                                    stepsize * self.segment_length:stepsize]
            ]
            if action is not None:
                actions = [
                    a for a in action[start:start +
                                      stepsize * self.segment_length:stepsize]
                ]
            else:
                actions = None

        while len(images) < self.segment_length:
            images.append(images[-1])
            if actions is not None:
                actions.append(actions[-1])
        return images, actions

    def data_augmentation(self, images):
        i, j, h, w = self.get_crop_params(images,
                                          self.random_resized_crop_scale,
                                          self.random_resized_crop_ratio)
        fn_idx, b, c, s, h_factor = self.get_jittor_params(
            self.brightness, self.contrast, self.saturation, self.hue)
        to_pil = T.ToPILImage()
        to_tensor = T.ToTensor()
        new_images = []
        for image in images:
            image = TVF.resized_crop(image, i, j, h, w,
                                     [self.frame_height, self.frame_width])
            image = to_pil(image / 255.0)
            for fn_id in fn_idx:
                if fn_id == 0 and b is not None:
                    image = TVF.adjust_brightness(image, b)
                elif fn_id == 1 and c is not None:
                    image = TVF.adjust_contrast(image, c)
                elif fn_id == 2 and s is not None:
                    image = TVF.adjust_saturation(image, s)
                elif fn_id == 3 and h_factor is not None:
                    image = TVF.adjust_hue(image, h_factor)
            new_images.append(to_tensor(image))
        return torch.stack(new_images)

    def centercrop(self, images):
        images = images / 255.0
        images = TVF.resize(images, [self.frame_height, self.frame_width])
        return images

    def __getitem__(self, item):
        idx = np.random.randint(self.size) if self.train else (item %
                                                               self.size)
        ep_key = self.episode_keys[idx]
        views = self.episode_to_views[ep_key]
        view_names = sorted(views.keys())
        if self.train:
            view = random.choice(view_names)
        else:
            view = view_names[item % len(view_names)]
        fp = views[view]

        data = np.load(fp)
        episode = data[self.display_key]
        action = data["action"] if self.load_action else None
        images, actions = self.get_segment(episode, action)

        images = torch.tensor(np.array(images)).permute(0, 3, 1, 2)
        images = self.centercrop(
            images) if self.no_aug else self.data_augmentation(images)

        if self.load_action:
            actions = torch.tensor(np.array(actions), dtype=torch.float32)
            if self.load_text:
                text = self.text_embed_map.get(ep_key, None)
                if text is None:
                    if not self.text_missing_ok:
                        raise KeyError(
                            f"missing text embedding for episode key: {ep_key}"
                        )
                    text = np.zeros((self.text_embed_dim, ), dtype=np.float32)
                text_embed = torch.from_numpy(text.astype(np.float32))
                return images, actions, text_embed
            return images, actions
        if self.load_text:
            text = self.text_embed_map.get(ep_key, None)
            if text is None:
                if not self.text_missing_ok:
                    raise KeyError(
                        f"missing text embedding for episode key: {ep_key}")
                text = np.zeros((self.text_embed_dim, ), dtype=np.float32)
            text_embed = torch.from_numpy(text.astype(np.float32))
            return images, text_embed
        return images

    def __len__(self):
        return self.size * 10000000 if self.train else self.size


def get_dataloaders(args):
    train_dir = _resolve_split_dir(args.dataset_path, "train")
    eval_dir = _resolve_split_dir(args.dataset_path, "eval")

    if args.strong_aug:
        augmentation_args = {
            'brightness': [0.6, 1.4],
            'contrast': [0.6, 1.4],
            'saturation': [0.6, 1.4],
            'hue': [-0.5, 0.5],
            'random_resized_crop_scale': (0.6, 1.0),
            'random_resized_crop_ratio': (0.75, 1.3333),
            'no_aug': args.no_aug,
        }
    else:
        augmentation_args = {
            'brightness': [0.9, 1.1],
            'contrast': [0.9, 1.1],
            'saturation': [0.9, 1.1],
            'hue': [-0.05, 0.05],
            'random_resized_crop_scale': (0.8, 1.0),
            'random_resized_crop_ratio': (0.9, 1.1),
            'no_aug': args.no_aug,
        }
    segment_args = {
        'random_selection': False,
        'random_shuffle': False,
        'goal_conditioned': args.goal_conditioned,
        'segment_length': args.segment_length,
        'context_length': args.context_length,
        'stepsize': args.video_stepsize,
        'segment_horizon': None,
    }

    train_dataset = AgibotEpisodeDataset(
        split_dir=train_dir,
        train=True,
        load_action=args.action_conditioned,
        load_text=args.text_conditioned,
        text_emb_path=args.text_emb_train_path,
        text_missing_ok=args.text_missing_ok,
        annotations_path=args.train_annotations_path,
        frame_height=args.frame_height,
        frame_width=args.frame_width,
        model_resolution=args.resolution,
        maxsize=args.dataset_size,
        **augmentation_args,
        **segment_args,
    )
    eval_dataset = AgibotEpisodeDataset(
        split_dir=eval_dir,
        train=False,
        load_action=args.action_conditioned,
        load_text=args.text_conditioned,
        text_emb_path=args.text_emb_eval_path,
        text_missing_ok=args.text_missing_ok,
        annotations_path=args.eval_annotations_path,
        frame_height=args.frame_height,
        frame_width=args.frame_width,
        model_resolution=args.resolution,
        maxsize=None,
        **augmentation_args,
        **segment_args,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=12)
    eval_dataloader = torch.utils.data.DataLoader(
        eval_dataset,
        batch_size=args.per_device_eval_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=False,
        pin_memory=True,
    )
    return train_dataloader, eval_dataloader


def get_tokenizer(args):
    if args.vqgan_type == 'vqgan':
        raise NotImplementedError
        vq_model = VQModel.from_pretrained(args.pretrained_model_name_or_path,
                                           subfolder=None,
                                           revision=None,
                                           variant=None,
                                           use_safetensor=True).eval()
        vocab_size = vq_model.num_vq_embeddings
    elif args.vqgan_type == 'ctx_vqgan':
        vq_model = CompressiveVQModel.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder=None,
            revision=None,
            variant=None,
            use_safetensor=True,
            low_cpu_mem_usage=False,
            device_map=None,
        ).eval()
        if args.context_length != vq_model.context_length:
            print(
                f"[Warning] pretrained context length of vq_model mismatch, change from {vq_model.context_length} to {args.context_length}"
            )
            vq_model.set_context_length(args.context_length)
        vocab_size = vq_model.num_vq_embeddings + vq_model.num_dyn_embeddings
        if args.special_token:
            vocab_size += 2
    else:
        raise NotImplementedError
    return vq_model, vocab_size


def generate_multiple_times(
    gen_times,
    accelerator,
    model,
    gen_input,
    actions,
    text_embeds,
    gen_kwargs,
    max_batch_size=None,
    verbose=False,
    reward_prediction=False,
):
    max_batch_size = max_batch_size or gen_input.shape[0]
    assert max_batch_size % gen_input.shape[0] == 0
    repeat_times = max_batch_size // gen_input.shape[0]
    assert gen_times % (max_batch_size // gen_input.shape[0]) == 0
    repeat_iters = gen_times // (max_batch_size // gen_input.shape[0])
    results = []
    rewards = []
    for i in trange(repeat_iters, disable=not verbose):
        model_kwargs = {}
        if actions is not None:
            model_kwargs["action"] = actions.repeat(repeat_times, 1, 1)
        if text_embeds is not None:
            model_kwargs["text_embeds"] = text_embeds.repeat(repeat_times, 1)
        if reward_prediction:
            generated_tokens, reward = accelerator.unwrap_model(
                model).generate(
                    gen_input.repeat(repeat_times, 1),
                    **gen_kwargs,
                    **model_kwargs,
                    pad_token_id=
                    50256,  # this is meaningless but supressing warning
                )
            results.append(generated_tokens)
            rewards.append(reward)
        else:
            generated_tokens = accelerator.unwrap_model(model).generate(
                gen_input.repeat(repeat_times, 1),
                **gen_kwargs,
                **model_kwargs,
                pad_token_id=50256,  # this is meaningless but supressing warning
            )
            results.append(generated_tokens)
    if reward_prediction:
        return torch.cat(results, dim=0), torch.cat(rewards, dim=0)
    results = torch.cat(
        results, dim=0)  # [t*B, ...] where t means number of generation times
    return results


def batch_forward(batch_size, input, forward, verbose=False):
    return torch.cat([
        forward(input[i:i + batch_size])
        for i in trange(0, input.shape[0], batch_size, disable=not verbose)
    ],
                     dim=0)


def parse_args():
    parser = argparse.ArgumentParser(
        description=
        "Finetune a transformers model on a causal language modeling task")
    parser.add_argument(
        "--config_name",
        type=str,
        default="configs/llama/config.json",
        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument('--llama_attn_drop', default=None, type=float)
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.")
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=None,
        help="Batch size (per device) for the evaluation dataloader.")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use."
    )
    parser.add_argument("--weight_decay",
                        type=float,
                        default=0.0,
                        help="Weight decay to use.")
    parser.add_argument("--num_train_epochs",
                        type=int,
                        default=1,
                        help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=1000000,
        help=
        "Total number of training steps to perform. If provided, overrides num_train_epochs."
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help=
        "Number of updates steps to accumulate before performing a backward/update pass."
    )
    parser.add_argument("--lr_scheduler_type",
                        type=SchedulerType,
                        default="constant_with_warmup",
                        help="The scheduler type to use.",
                        choices=[
                            "linear", "cosine", "cosine_with_restarts",
                            "polynomial", "constant", "constant_with_warmup"
                        ])
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=5000,
        help="Number of steps for the warmup in the lr scheduler.")
    parser.add_argument("--output_dir",
                        type=str,
                        default="trm-output",
                        help="Where to store the final model.")
    parser.add_argument("--seed",
                        type=int,
                        default=None,
                        help="A seed for reproducible training.")
    parser.add_argument("--vqgan_type",
                        type=str,
                        default="vqgan",
                        choices=['vqgan', 'ctx_vqgan'],
                        help="VQGAN model type to use.")
    parser.add_argument('--pretrained_model_name_or_path',
                        type=str,
                        required=True)
    parser.add_argument('--pretrained_transformer_path',
                        type=str,
                        default=None)
    parser.add_argument('--load_internal_llm',
                        default=False,
                        action='store_true')
    parser.add_argument(
        "--trust_remote_code",
        type=bool,
        default=False,
        help=
        ("Whether or not to allow for custom models defined on the Hub in their own modeling files. This option "
         "should only be set to `True` for repositories you trust and in which you have read the code, as it will "
         "execute code present on the Hub on your local machine."),
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=5000,
        help=
        "Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch."
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.")
    parser.add_argument(
        "--with_tracking",
        type=bool,
        default=True,
        help="Whether to enable experiment trackers for logging.")
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=
        ('The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
         ' `"wandb"`, `"comet_ml"` and `"clearml"`. Use `"all"` (default) to report to all integrations. '
         "Only applicable when `--with_tracking` is passed."),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=
        ("Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
         " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
         " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
         ),
    )
    parser.add_argument('--exp_name', default=None, type=str)
    parser.add_argument('--lora', default=False, action='store_true')
    parser.add_argument('--lora_r', default=8, type=int)
    parser.add_argument('--lora_alpha', default=32, type=float)
    parser.add_argument('--lora_dropout', default=0.0, type=float)
    parser.add_argument('--gradient_checkpointing',
                        default=False,
                        action='store_true')
    parser.add_argument("--max_grad_norm",
                        default=None,
                        type=float,
                        help="Max gradient norm.")

    parser.add_argument('--reward_prediction',
                        default=False,
                        action='store_true')
    parser.add_argument('--start_completed_steps', default=None, type=int)
    parser.add_argument('--action_recon', default=None, type=float)

    # datasets
    parser.add_argument(
        "--segment_length",
        type=int,
        default=59,
        help="The length of the segmented trajectories to use for the training."
    )
    parser.add_argument("--context_length", type=int, default=2)
    parser.add_argument('--video_stepsize', default=1, type=int)
    parser.add_argument(
        '--dataset_path',
        default='/data/liwan/iVideoGPT/work_dirs/Datasets/agibot_npz',
        type=str,
        help='Path to the tensorflow datasets')
    parser.add_argument('--dataset_size', default=None, type=int)
    parser.add_argument(
        '--sthsth_root_path',
        default=
        '/data/something-something-v2/20bn-something-something-v2-frames-64',
        type=str)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument(
        "--frame_height",
        type=int,
        default=192,
        help="AgiBot frame height before padding to model canvas.")
    parser.add_argument(
        "--frame_width",
        type=int,
        default=256,
        help="AgiBot frame width before padding to model canvas.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help=
        ("Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
         ),
    )
    parser.add_argument('--strong_aug', default=False, action='store_true')
    parser.add_argument('--no_aug', default=False, action='store_true')
    parser.add_argument('--oxe_data_mixes_type', default='select', type=str)

    parser.add_argument("--log_steps",
                        type=int,
                        default=100,
                        help=("Print logs every X steps."))
    parser.add_argument("--validation_steps", type=int, default=5000)
    parser.add_argument('--skip_first_val', default=False, action='store_true')
    parser.add_argument('--latest_checkpoint_only',
                        default=False,
                        action='store_true')
    parser.add_argument('--special_token', default=True, action='store_true')
    parser.add_argument('--action_conditioned',
                        default=False,
                        action='store_true')
    parser.add_argument('--action_dim',
                        default=16,
                        type=int,
                        help='action dimension for the task')
    parser.add_argument('--text_conditioned',
                        default=False,
                        action='store_true')
    parser.add_argument('--text_emb_train_path', default=None, type=str)
    parser.add_argument('--text_emb_eval_path', default=None, type=str)
    parser.add_argument('--text_embed_dim', default=None, type=int)
    parser.add_argument('--text_missing_ok',
                        default=False,
                        action='store_true')
    parser.add_argument(
        '--train_annotations_path',
        default='work_dirs/Datasets/agibot/annotations_train.json',
        type=str)
    parser.add_argument(
        '--eval_annotations_path',
        default='work_dirs/Datasets/agibot/annotations_eval_small.json',
        type=str)
    parser.add_argument('--embed_no_wd', default=False, action='store_true')
    parser.add_argument('--goal_conditioned',
                        default=False,
                        action='store_true')

    # evaluation
    parser.add_argument('--max_eval_iters', default=100, type=int)
    parser.add_argument('--use_eval_dataset',
                        default=False,
                        action='store_true')
    parser.add_argument('--i3d_path',
                        default='pretrained_models/i3d/i3d_torchscript.pt',
                        type=str,
                        help='path to the i3d model')
    parser.add_argument('--use_frame_metrics',
                        default=False,
                        action='store_true')
    parser.add_argument('--use_fvd', default=False, action='store_true')
    parser.add_argument('--eval_generate_times',
                        default=1,
                        type=int,
                        help='for eval, fvd')
    parser.add_argument('--max_generate_batchsize', default=None, type=int)
    parser.add_argument('--max_decode_batchsize', default=None, type=int)
    parser.add_argument('--eval_only', default=False, action='store_true')
    parser.add_argument('--log_gif_interval', default=10, type=int)

    args = parser.parse_args()
    args.model_type = args.config_name.split('/')[1]
    if args.model_type not in ['gpt2', 'llama']:
        assert False, f"model_type {args.model_type} is not supported."

    if args.per_device_eval_batch_size is None:
        args.per_device_eval_batch_size = args.per_device_train_batch_size

    assert not (args.action_conditioned and not args.special_token), \
        "Action conditioned model must have special token enabled."
    assert not (args.text_conditioned and not args.special_token), \
        "Text conditioned model must have special token enabled."
    assert not (args.action_conditioned and args.text_conditioned), \
        "action_conditioned + text_conditioned is not supported yet."

    if args.text_conditioned:
        if args.text_emb_train_path is None:
            raise ValueError(
                "--text_conditioned requires --text_emb_train_path")
        if args.text_emb_eval_path is None:
            default_eval = Path(
                args.text_emb_train_path).with_name("eval_text_emb.npz")
            if default_eval.exists():
                args.text_emb_eval_path = str(default_eval)
            else:
                args.text_emb_eval_path = args.text_emb_train_path

    return args


@torch.no_grad
def evaluate(args, accelerator, tokenizer, model, eval_dataloader, evaluator,
             completed_steps):
    model.eval()
    losses = []
    mse_values, psnr_values, ssim_values, lpips_values, = [], [], [], []
    real_feats, gen_feats = FeatureStats(capture_mean_cov=True), FeatureStats(
        capture_mean_cov=True)
    eval_iters = min(len(eval_dataloader), args.max_eval_iters)
    bar = tqdm(range(eval_iters),
               desc="validation",
               disable=not accelerator.is_local_main_process)

    for i, batch in enumerate(eval_dataloader):
        if i == args.max_eval_iters:
            break
        actions = None
        text_embeds = None
        if args.action_conditioned:
            pixel_values, actions = batch
            actions = actions.to(accelerator.device, non_blocking=True)
            pixel_values = pixel_values.to(accelerator.device,
                                           non_blocking=True)
        elif args.text_conditioned:
            pixel_values, text_embeds = batch
            text_embeds = text_embeds.to(accelerator.device, non_blocking=True)
            pixel_values = pixel_values.to(accelerator.device,
                                           non_blocking=True)
        else:
            pixel_values = batch.to(accelerator.device, non_blocking=True)
        batch_size = pixel_values.shape[0]

        if args.use_fvd:
            detector_kwargs = dict(rescale=True,
                                   resize=True,
                                   return_features=True)
            images = pixel_values.permute(
                0, 2, 1, 3, 4).contiguous()  # [batch_size, c, t, h, w]
            if args.max_decode_batchsize is not None and images.shape[
                    0] > args.max_decode_batchsize:
                features = batch_forward(
                    args.max_decode_batchsize, images * 255.,
                    lambda x: accelerator.unwrap_model(evaluator).i3d_model(
                        x, **detector_kwargs))
            else:
                features = accelerator.unwrap_model(evaluator).i3d_model(
                    images * 255., **detector_kwargs)
            gathered_features = accelerator.gather(features)
            if accelerator.is_main_process:
                real_feats.append_torch(gathered_features)

        tokens, labels = accelerator.unwrap_model(tokenizer).tokenize(
            pixel_values,
            args.context_length,
            #   special_token=args.special_token
        )
        model_input = {'input_ids': tokens, 'labels': labels}
        if args.action_conditioned:
            model_input['action'] = actions
        if args.text_conditioned:
            model_input['text_embeds'] = text_embeds

        if args.reward_prediction:
            if accelerator.num_processes > 1:
                outputs, rewards = model.module(**model_input)
            else:
                outputs, rewards = model(**model_input)
        else:
            if accelerator.num_processes > 1:
                outputs = model.module(**model_input)
            else:
                outputs = model(**model_input)

        loss = outputs.loss
        losses.append(accelerator.gather(loss.repeat(batch_size)))

        # predict next frames
        if (i % args.log_gif_interval == 0 and accelerator.is_main_process
            ) or args.use_frame_metrics or args.use_fvd:
            if args.special_token:
                gen_input = tokens[:, :args.prelude_tokens_num + 1]
                max_new_tokens = (args.tokens_per_dyna + 1) * (
                    args.segment_length - args.context_length) - 1
            else:
                gen_input = tokens[:, :args.context_length *
                                   args.tokens_per_ctx]
                max_new_tokens = args.tokens_per_dyna * (args.segment_length -
                                                         args.context_length)
            # generated_tokens = accelerator.unwrap_model(model).generate(
            #     gen_input,
            #     do_sample=True,
            #     temperature=1.0,
            #     top_k=100,
            #     max_new_tokens=max_new_tokens,
            #     **({'action': actions} if args.action_conditioned else {})
            # )
            if args.reward_prediction:
                generated_tokens, rewards = generate_multiple_times(
                    args.eval_generate_times,
                    accelerator,
                    model,
                    gen_input,
                    actions if args.action_conditioned else None,
                    text_embeds if args.text_conditioned else None,
                    gen_kwargs={
                        'do_sample': True,
                        'temperature': 1.0,
                        'top_k': 100,
                        'max_new_tokens': max_new_tokens,
                    },
                    max_batch_size=args.max_generate_batchsize,
                    verbose=False,
                    # verbose=True,
                    reward_prediction=True,
                )
            else:
                generated_tokens = generate_multiple_times(
                    args.eval_generate_times,
                    accelerator,
                    model,
                    gen_input,
                    actions if args.action_conditioned else None,
                    text_embeds if args.text_conditioned else None,
                    gen_kwargs={
                        'do_sample': True,
                        'temperature': 1.0,
                        'top_k': 100,
                        'max_new_tokens': max_new_tokens,
                    },
                    max_batch_size=args.max_generate_batchsize,
                    verbose=False,
                    # verbose=True,
                    reward_prediction=False,
                )
            if args.max_decode_batchsize is not None and generated_tokens.shape[
                    0] > args.max_decode_batchsize:
                recon_output = batch_forward(
                    args.max_decode_batchsize,
                    generated_tokens,
                    lambda x: accelerator.unwrap_model(tokenizer).detokenize(
                        x,
                        args.context_length,
                        # special_token=args.special_token
                    ))
            else:
                recon_output = accelerator.unwrap_model(tokenizer).detokenize(
                    generated_tokens,
                    args.context_length,
                    # special_token=args.special_token
                )  # generated_tokens will include gen_input
            recon_output = recon_output.clamp(0.0, 1.0)

        # save predicted video
        if i % args.log_gif_interval == 0 and accelerator.is_main_process:
            save_path = os.path.join(args.output_dir, "images",
                                     f"val-samples-{completed_steps}")
            os.makedirs(save_path, exist_ok=True)
            gt_frames = [
                (pixel_values[0, i].permute(1, 2, 0).detach().cpu().numpy() *
                 255).astype(np.uint8) for i in range(pixel_values.shape[1])
            ]
            recon_frames = [
                (recon_output[0, i].permute(1, 2, 0).detach().cpu().numpy() *
                 255).astype(np.uint8) for i in range(recon_output.shape[1])
            ]
            frames = [
                np.concatenate([
                    gt_frames[i], recon_frames[i],
                    np.abs(gt_frames[i].astype(float) -
                           recon_frames[i].astype(float)).astype(np.uint8)
                ]) for i in range(len(gt_frames))
            ]
            imageio.mimsave(
                f"{save_path}/val-samples-{completed_steps}-{i}.gif",
                frames,
                fps=4,
                loop=0)
            if not args.use_frame_metrics:
                assert pixel_values.shape[0] == recon_output.shape[0]
                mse_values.append(
                    torch.mean(
                        (pixel_values - recon_output)**2).repeat(batch_size))

        if args.use_fvd:
            detector_kwargs = dict(rescale=True,
                                   resize=True,
                                   return_features=True)
            images = recon_output.permute(
                0, 2, 1, 3, 4).contiguous()  # [batch_size, c, t, h, w]
            if args.max_decode_batchsize is not None and images.shape[
                    0] > args.max_decode_batchsize:
                features = batch_forward(
                    args.max_decode_batchsize, images * 255.,
                    lambda x: accelerator.unwrap_model(evaluator).i3d_model(
                        x, **detector_kwargs))
            else:
                features = accelerator.unwrap_model(evaluator).i3d_model(
                    images * 255., **detector_kwargs)
            gathered_features = accelerator.gather(features)
            if accelerator.is_main_process:
                gen_feats.append_torch(gathered_features)
                print(
                    "current fvd",
                    accelerator.unwrap_model(evaluator).compute_fvd(
                        real_feats, gen_feats))

        if args.use_frame_metrics:
            mse_value, psnr_value, ssim_value, lpips_value = evaluator(
                pixel_values.clamp(0.0, 1.0), recon_output
            )  # pixel_values can be 1.0000001192092896 numerically

            mse_values.append(accelerator.gather(mse_value.repeat(batch_size)))
            psnr_values.append(
                accelerator.gather(psnr_value.repeat(batch_size)))
            ssim_values.append(
                accelerator.gather(ssim_value.repeat(batch_size)))
            lpips_values.append(
                accelerator.gather(lpips_value.repeat(batch_size)))

        bar.update(1)

    if accelerator.is_main_process:
        try:
            eval_loss = torch.cat(losses, 0).mean().item()
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")
        eval_logs = {
            'eval/eval_loss': eval_loss,
            'eval/perplexity': perplexity,
            'eval/mse': torch.cat(mse_values, 0).mean().item(),
        }

        if args.use_fvd:
            fvd = accelerator.unwrap_model(evaluator).compute_fvd(
                real_feats, gen_feats)
            eval_logs.update({'eval/fvd': fvd})

        if args.use_frame_metrics:
            eval_logs.update({
                'eval/psnr':
                torch.cat(psnr_values, 0).mean().item(),
                'eval/ssim':
                torch.cat(ssim_values, 0).mean().item(),
                'eval/lpips':
                torch.cat(lpips_values, 0).mean().item(),
            })
        accelerator.log(eval_logs, step=completed_steps)

    model.train()

    if accelerator.is_main_process:
        return eval_logs
    else:
        return None


@torch.no_grad
def evaluate_agibot_3view(args, accelerator, tokenizer, model, eval_dataloader,
                          evaluator, completed_steps):
    model.eval()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    if args.context_length != 2:
        raise ValueError(
            f"evaluate_agibot_3view expects context_length=2, got {args.context_length}"
        )

    dataset_root = _resolve_split_dir(args.dataset_path, "eval")
    save_root = Path("/shared/lw/inference/agibot_text_cond")
    display_key = "image"
    window_stride = 40
    pred_len = args.segment_length - args.context_length
    gif_fps = 30

    if pred_len <= 0:
        raise ValueError(
            f"invalid pred_len={pred_len}, check segment_length/context_length"
        )
    if not dataset_root.exists():
        raise FileNotFoundError(f"dataset directory not found: {dataset_root}")

    episode_to_views, test_keys = collect_agibot_eval_episodes(
        dataset_root, args.eval_annotations_path)
    local_test_keys = test_keys[rank::world_size]
    save_root.mkdir(parents=True, exist_ok=True)

    gpu_tokenizer = accelerator.unwrap_model(tokenizer)

    text_embed_map = None
    if args.text_conditioned:
        if args.text_emb_eval_path is None:
            raise ValueError(
                "--eval_agibot_3view with --text_conditioned requires --text_emb_eval_path"
            )
        text_npz_path = Path(args.text_emb_eval_path)
        if not text_npz_path.exists():
            raise FileNotFoundError(
                f"text embedding file not found: {text_npz_path}")
        text_npz = np.load(text_npz_path, allow_pickle=True)
        episode_keys = text_npz["episode_keys"]
        text_embeds = text_npz["text_embeds"].astype(np.float32)
        if episode_keys.shape[0] != text_embeds.shape[0]:
            raise ValueError(
                f"text embedding file mismatch: keys={episode_keys.shape[0]} embeds={text_embeds.shape[0]}"
            )
        text_embed_map = {
            str(k): text_embeds[i]
            for i, k in enumerate(episode_keys)
        }

    def _build_start_list(overall_len):
        if overall_len <= 0:
            return []
        max_start = overall_len - pred_len
        if max_start >= 0:
            starts = list(range(0, max_start + 1, window_stride))
        else:
            starts = [0]
        next_start = starts[-1] + window_stride
        if next_start < overall_len:
            starts.append(next_start)
        return starts

    def _pad_frames(frames, target_len):
        cur = frames.shape[0]
        if cur >= target_len:
            return frames[:target_len]
        pad_n = target_len - cur
        return torch.cat([frames, frames[-1:].repeat(pad_n, 1, 1, 1)], dim=0)

    total_clips = 0
    used_episodes = 0
    skipped_episodes = 0

    planned_clips = 0
    for ep_key in local_test_keys:
        views = episode_to_views[ep_key]
        if len(views) < 3:
            continue
        chosen_views = sorted(views.keys())[:3]
        lens = []
        for view in chosen_views:
            with np.load(views[view]) as npz:
                img_len = npz[display_key].shape[0]
                if args.action_conditioned:
                    if "action" not in npz:
                        img_len = 0
                    else:
                        img_len = min(img_len, npz["action"].shape[0])
                lens.append(img_len)
        if len(lens) == 0:
            continue
        planned_clips += len(_build_start_list(min(lens)))

    clip_bar = tqdm(total=planned_clips,
                    desc="infer clips",
                    disable=not accelerator.is_local_main_process)
    ep_bar = tqdm(local_test_keys,
                  desc="validation_agibot_3view",
                  disable=not accelerator.is_local_main_process)

    for ep_key in ep_bar:
        views = episode_to_views[ep_key]
        if len(views) < 3:
            skipped_episodes += 1
            continue

        view_names = sorted(views.keys())[:3]
        image_map = {}
        action_map = {}
        valid = True
        lens = []
        for view in view_names:
            images, actions = load_episode_npz_full(
                views[view],
                display_key,
                args.action_conditioned,
                args.frame_height,
                args.frame_width,
            )
            if args.action_conditioned:
                if actions is None:
                    valid = False
                    break
                if actions.shape[-1] != args.action_dim:
                    raise ValueError(
                        f"action dim mismatch in {ep_key}:{view}, got {actions.shape[-1]}, expected {args.action_dim}"
                    )
            image_map[view] = images
            action_map[view] = actions
            lens.append(
                min(len(images),
                    len(actions) if actions is not None else len(images)))
        if not valid or len(lens) == 0:
            skipped_episodes += 1
            continue
        overall_len = min(lens)

        start_list = _build_start_list(overall_len)
        if len(start_list) == 0:
            skipped_episodes += 1
            continue

        used_episodes += 1

        if "__" in ep_key:
            task_name, episode_id = ep_key.rsplit("__", 1)
        else:
            task_name, episode_id = ep_key, "unknown"

        for start in start_list:
            if start == 0:
                hist_idx = np.array([0, 0], dtype=np.int64)
            else:
                hist_idx = np.array([start - 2, start - 1], dtype=np.int64)

            future_len = min(pred_len, overall_len - start)
            if future_len <= 0:
                continue
            fut_idx = np.arange(start, start + future_len, dtype=np.int64)
            clip_out_dir = save_root / task_name / f"{episode_id}_{start}"
            required_outputs = [clip_out_dir / "comparison.mp4"]
            for view in view_names:
                required_outputs.append(clip_out_dir / f"{view}.gt.npy")
                required_outputs.append(clip_out_dir / f"{view}.pred.npy")
            if all(p.exists() for p in required_outputs):
                clip_bar.update(1)
                continue

            def _prepare_view(images, actions):
                hist_images = images[hist_idx]
                fut_images = images[fut_idx]
                input_images = torch.cat([hist_images, fut_images], dim=0)
                if actions is None:
                    input_actions = None
                else:
                    hist_actions = actions[hist_idx]
                    fut_actions = actions[fut_idx]
                    input_actions = torch.cat([hist_actions, fut_actions],
                                              dim=0)
                input_images, input_actions = pad_to_length(
                    input_images, input_actions, args.segment_length)
                return input_images, input_actions, fut_images

            ep_text_embed = None
            if args.text_conditioned:
                text_vec = text_embed_map.get(ep_key, None)
                if text_vec is None:
                    raise KeyError(
                        f"Missing text embedding for eval episode key: {ep_key}"
                    )
                ep_text_embed = torch.from_numpy(text_vec.astype(
                    np.float32)).unsqueeze(0).to(accelerator.device,
                                                 non_blocking=True)

            def _predict_one_view(input_images, input_actions, input_text):
                pixel_values = input_images.unsqueeze(0).to(accelerator.device,
                                                            non_blocking=True)
                actions = None
                if args.action_conditioned:
                    actions = input_actions.unsqueeze(0).to(accelerator.device,
                                                            non_blocking=True)

                tokens, _ = gpu_tokenizer.tokenize(pixel_values,
                                                   args.context_length)

                if args.special_token:
                    gen_input = tokens[:, :args.prelude_tokens_num + 1]
                    max_new_tokens = (args.tokens_per_dyna + 1) * (
                        args.segment_length - args.context_length) - 1
                else:
                    gen_input = tokens[:, :args.context_length *
                                       args.tokens_per_ctx]
                    max_new_tokens = args.tokens_per_dyna * (
                        args.segment_length - args.context_length)

                gen_kwargs = {
                    "do_sample": True,
                    "temperature": 1.0,
                    "top_k": 100,
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": 50256,
                }

                if args.action_conditioned:
                    generated_tokens = accelerator.unwrap_model(
                        model).generate(gen_input,
                                        action=actions,
                                        **gen_kwargs)
                elif args.text_conditioned:
                    generated_tokens = accelerator.unwrap_model(
                        model).generate(gen_input,
                                        text_embeds=input_text,
                                        **gen_kwargs)
                else:
                    generated_tokens = accelerator.unwrap_model(
                        model).generate(gen_input, **gen_kwargs)

                # Time-chunk detokenize to reduce peak VRAM on 192x256 eval.
                if args.special_token:
                    step_tokens = args.tokens_per_dyna + 1
                    prelude_len = args.prelude_tokens_num
                    future_flat = generated_tokens[:, prelude_len:]
                    available_frames = future_flat.shape[1] // step_tokens
                    decode_frames = min(pred_len, available_frames)
                    if decode_frames <= 0:
                        return torch.zeros(
                            (pred_len, pixel_values.shape[2],
                             pixel_values.shape[3], pixel_values.shape[4]),
                            dtype=pixel_values.dtype,
                        )

                    # Fixed small chunk keeps memory bounded and avoids OOM in cond_decoder.
                    decode_chunk_frames = 8
                    pred_chunks = []
                    context_prefix = generated_tokens[:, :prelude_len]
                    for s in range(0, decode_frames, decode_chunk_frames):
                        e = min(s + decode_chunk_frames, decode_frames)
                        future_chunk = future_flat[:, s * step_tokens:e *
                                                   step_tokens]
                        chunk_tokens = torch.cat(
                            [context_prefix, future_chunk], dim=1)
                        chunk_recon = gpu_tokenizer.detokenize(
                            chunk_tokens, args.context_length).clamp(0.0, 1.0)
                        chunk_pred = chunk_recon[:, args.context_length:args.
                                                 context_length + (e - s)]
                        pred_chunks.append(chunk_pred)

                    pred = torch.cat(pred_chunks, dim=1)[0].cpu()
                    if pred.shape[0] < pred_len:
                        pred = torch.cat([
                            pred, pred[-1:].repeat(pred_len - pred.shape[0], 1,
                                                   1, 1)
                        ],
                                         dim=0)
                    return pred[:pred_len]
                else:
                    recon_output = gpu_tokenizer.detokenize(
                        generated_tokens, args.context_length).clamp(0.0, 1.0)
                    pred = recon_output[
                        0, args.context_length:args.context_length +
                        pred_len].cpu()
                    return pred

            gt_save_map = {}
            pred_save_map = {}
            for view in view_names:
                inp, act_inp, gt_future = _prepare_view(
                    image_map[view], action_map[view])
                pred = _predict_one_view(inp, act_inp, ep_text_embed)
                pred_valid = pred[:future_len]
                gt_save_map[view] = _pad_frames(gt_future, pred_len)
                pred_save_map[view] = _pad_frames(pred_valid, pred_len)

            out_dir = save_root / task_name / f"{episode_id}_{start}"
            out_dir.mkdir(parents=True, exist_ok=True)

            for view in view_names:
                np.save(
                    out_dir / f"{view}.gt.npy",
                    np.clip(
                        np.rint(
                            rearrange(gt_save_map[view],
                                      "t c h w -> t h w c").cpu().numpy() *
                            255.0), 0, 255).astype(np.int32))
                np.save(
                    out_dir / f"{view}.pred.npy",
                    np.clip(
                        np.rint(
                            rearrange(pred_save_map[view],
                                      "t c h w -> t h w c").cpu().numpy() *
                            255.0), 0, 255).astype(np.int32))

            frames = compose_2x3_frames(
                [gt_save_map[v] for v in view_names],
                [pred_save_map[v] for v in view_names],
            )
            imageio.mimsave(str(out_dir / "comparison.mp4"),
                            frames,
                            fps=gif_fps)

            total_clips += 1
            clip_bar.update(1)

    clip_bar.close()

    accelerator.wait_for_everyone()

    local_stats = torch.tensor(
        [used_episodes, total_clips, skipped_episodes],
        dtype=torch.long,
        device=accelerator.device,
    )
    gathered_stats = accelerator.gather(local_stats).view(world_size, 3)

    if accelerator.is_main_process:
        eval_logs = {
            "eval/agibot_3view_episodes": int(gathered_stats[:,
                                                             0].sum().item()),
            "eval/agibot_3view_clips": int(gathered_stats[:, 1].sum().item()),
            "eval/agibot_3view_skipped": int(gathered_stats[:,
                                                            2].sum().item()),
        }
        accelerator.log(eval_logs, step=completed_steps)
    else:
        eval_logs = None

    accelerator.wait_for_everyone()
    model.train()
    return eval_logs


def collect_agibot_eval_episodes(dataset_root, eval_annotations_path=None):
    episode_to_views = _group_episode_views(dataset_root)
    allowed_keys = None
    if eval_annotations_path is not None:
        allowed_keys = load_episode_keys_from_annotations(
            eval_annotations_path)
        missing_keys = sorted(
            [k for k in allowed_keys if k not in episode_to_views])
        if len(missing_keys) > 0:
            raise KeyError(
                f"{len(missing_keys)} eval episodes from annotations not found in npz dir {dataset_root}. "
                f"examples={missing_keys[:5]}")
    episode_keys = sorted(
        k for k, v in episode_to_views.items()
        if len(v) >= 3 and (allowed_keys is None or k in allowed_keys))
    if len(episode_keys) == 0:
        raise RuntimeError(f"no >=3-view episodes found in {dataset_root}")
    return episode_to_views, episode_keys


def load_episode_npz_full(npz_path, display_key, load_action, frame_height,
                          frame_width):
    data = np.load(npz_path)
    images = torch.from_numpy(data[display_key]).float().permute(0, 3, 1,
                                                                 2) / 255.0
    if images.shape[-2] != frame_height or images.shape[-1] != frame_width:
        images = TVF.resize(images, [frame_height, frame_width])

    actions = None
    if load_action:
        actions = torch.from_numpy(data["action"]).float()
        if actions.ndim == 1:
            actions = actions.unsqueeze(-1)
    return images, actions


def slice_with_stepsize(images, actions, start, length, stepsize):
    eps_len = len(images)
    idx = [min(start + i * stepsize, eps_len - 1) for i in range(length)]
    img = images[idx]
    act = actions[idx] if actions is not None else None
    return img, act


def pad_to_length(images, actions, target_len):
    cur_len = images.shape[0]
    if cur_len >= target_len:
        return images, actions

    pad_n = target_len - cur_len
    images = torch.cat([images, images[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
    if actions is not None:
        actions = torch.cat([actions, actions[-1:].repeat(pad_n, 1)], dim=0)
    return images, actions


def to_u8_frame(x):
    return (x.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)


def compose_2x3_frames(gt_list, pred_list):
    total = min([len(x) for x in gt_list + pred_list])
    frames = []
    for t in range(total):
        top = np.concatenate([
            to_u8_frame(gt_list[0][t]),
            to_u8_frame(gt_list[1][t]),
            to_u8_frame(gt_list[2][t])
        ],
                             axis=1)
        bottom = np.concatenate([
            to_u8_frame(pred_list[0][t]),
            to_u8_frame(pred_list[1][t]),
            to_u8_frame(pred_list[2][t])
        ],
                                axis=1)
        frames.append(np.concatenate([top, bottom], axis=0))
    return frames


def _parse_args_with_eval_agibot_3view():
    eval_flag = "--eval_agibot_3view"
    use_eval_agibot = eval_flag in sys.argv
    original_argv = None
    if use_eval_agibot:
        original_argv = list(sys.argv)
        sys.argv = [x for x in sys.argv if x != eval_flag]
    try:
        args = _ORIGINAL_PARSE_ARGS()
    finally:
        if original_argv is not None:
            sys.argv = original_argv
    args.eval_agibot_3view = use_eval_agibot
    return args


def _evaluate_dispatch(args, accelerator, tokenizer, model, eval_dataloader,
                       evaluator, completed_steps):
    if getattr(args, "eval_agibot_3view", False):
        return evaluate_agibot_3view(args, accelerator, tokenizer, model,
                                     eval_dataloader, evaluator,
                                     completed_steps)
    return _ORIGINAL_EVALUATE(args, accelerator, tokenizer, model,
                              eval_dataloader, evaluator, completed_steps)


_ORIGINAL_PARSE_ARGS = parse_args
parse_args = _parse_args_with_eval_agibot_3view
_ORIGINAL_EVALUATE = evaluate
evaluate = _evaluate_dispatch


def plot_gif(x, postfix=''):
    # [B, T, C, H, W]
    frames = [(x[0, i].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(
        np.uint8) for i in range(x.shape[1])]
    imageio.mimsave(f"tmp{postfix}.gif", frames, fps=4, loop=0)


def start_train():
    args = parse_args()
    args.output_dir = os.path.join(
        args.output_dir,
        time.strftime("%Y-%m-%d-%X", time.localtime()) +
        ("" if args.exp_name is None else f"-{args.exp_name}"))
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment

    logging_dir = os.path.join(args.output_dir, 'logs')
    os.makedirs(logging_dir, exist_ok=True)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir)

    pg_kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=7200))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[pg_kwargs],
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed, device_specific=True)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

            with open(os.path.join(args.output_dir, "cmd.sh"), "w") as f:
                f.write("python " + " ".join(sys.argv))

            src_path = os.path.join(args.output_dir, 'src')
            os.makedirs(src_path, exist_ok=True)
            # os.system(f"rsync -rv --exclude-from=.gitignore . {src_path}")

    accelerator.wait_for_everyone()

    # See more about loading any type of standard or custom dataset (from files, python dict, pandas DataFrame, etc) at
    # https://huggingface.co/docs/datasets/loading_datasets.

    # Load pretrained model and tokenizer
    #
    # In distributed training, the .from_pretrained methods guarantee that only one local process can concurrently
    # download model & vocab.
    train_dataloader, eval_dataloader = get_dataloaders(args)
    tokenizer, vocab_size = get_tokenizer(args)
    ctx_h = int(
        tokenizer.config.get(
            "max_att_height",
            tokenizer.config.get("max_att_resolution",
                                 args.frame_height // 4)))
    ctx_w = int(
        tokenizer.config.get(
            "max_att_width",
            tokenizer.config.get("max_att_resolution", args.frame_width // 4)))
    patch = int(getattr(tokenizer, "patch_size", 4))
    tokens_per_ctx = ctx_h * ctx_w
    tokens_per_dyna = (ctx_h // patch) * (ctx_w // patch)

    args.tokens_per_ctx = tokens_per_ctx
    args.tokens_per_dyna = tokens_per_dyna
    args.prelude_tokens_num = args.context_length * (
        tokens_per_ctx + 1) - 1  # special_token=True path

    if args.config_name:
        config = AutoConfig.from_pretrained(
            args.config_name,
            trust_remote_code=args.trust_remote_code,
        )
        if args.model_type == "llama" and args.llama_attn_drop is not None:
            config.attention_dropout = args.llama_attn_drop
    else:
        assert False
    config.vocab_size = vocab_size
    if args.reward_prediction:
        config.output_hidden_states = True
    need = args.prelude_tokens_num + (args.tokens_per_dyna + 1) * (
        args.segment_length - args.context_length)
    if need > config.max_position_embeddings:
        raise ValueError(
            f"Sequence too long: need {need}, but max_position_embeddings={config.max_position_embeddings}"
        )

    model = AutoModelForCausalLM.from_config(
        config, trust_remote_code=args.trust_remote_code)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("gradient checkpointing enabled")

    if args.action_conditioned:
        # TODO: magic number
        perlude_tokens_num = args.prelude_tokens_num
        tokens_per_dyna = args.tokens_per_dyna
        model = HeadModelWithAction(model,
                                    action_dim=args.action_dim,
                                    prelude_tokens_num=perlude_tokens_num,
                                    tokens_num_per_dyna=tokens_per_dyna,
                                    context=args.context_length,
                                    segment_length=args.segment_length,
                                    model_type=args.model_type,
                                    reward_prediction=args.reward_prediction,
                                    action_recon=args.action_recon)
    elif args.text_conditioned:
        if args.text_embed_dim is None:
            text_meta = np.load(args.text_emb_train_path, allow_pickle=True)
            args.text_embed_dim = int(text_meta["text_embeds"].shape[1])
        perlude_tokens_num = args.prelude_tokens_num
        tokens_per_dyna = args.tokens_per_dyna
        model = HeadModelWithText(
            model,
            text_embed_dim=args.text_embed_dim,
            prelude_tokens_num=perlude_tokens_num,
            tokens_num_per_dyna=tokens_per_dyna,
            context=args.context_length,
            segment_length=args.segment_length,
            model_type=args.model_type,
            reward_prediction=args.reward_prediction,
        )

    if args.pretrained_transformer_path is not None:
        state_dict = load_file(
            os.path.join(args.pretrained_transformer_path,
                         'model.safetensors'))
        if args.load_internal_llm:
            model.llm.load_state_dict(state_dict, strict=True)
        else:
            model.load_state_dict(state_dict, strict=True)
        logger.info("Finetuning the model from " +
                    args.pretrained_transformer_path)
    else:
        logger.info("Training new model from scratch")

    if args.lora:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                "down_proj", "embed_tokens", "lm_head"
            ],  # ! only for llama
        )
        if args.action_conditioned or args.text_conditioned:
            model.llm = get_peft_model(model.llm, peft_config)
        else:
            model = get_peft_model(model, peft_config)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    # no_decay = ["bias", "layer_norm.weight"]
    no_decay = []
    if args.embed_no_wd:
        for mn, m in model.named_modules():
            for pn, p in m.named_parameters():
                if pn.endswith('bias') or \
                    (pn.endswith('weight') and isinstance(m, torch.nn.Embedding)) or \
                    (pn.endswith('weight') and isinstance(m, torch.nn.LayerNorm)) or \
                        (pn.endswith('weight') and isinstance(m, LlamaRMSNorm)):
                    fpn = '%s.%s' % (mn, pn) if mn else pn
                    no_decay.append(fpn)
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay":
            args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay":
            0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters,
                                  lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    evaluator = Evaluator(args.i3d_path,
                          max_batchsize=args.max_decode_batchsize)

    # Prepare everything with our `accelerator`.
    # we do not need to prepare train dataloader
    model, tokenizer, optimizer, lr_scheduler, evaluator, eval_dataloader = accelerator.prepare(
        model, tokenizer, optimizer, lr_scheduler, evaluator, eval_dataloader)

    # On TPU, the tie weights in our model have been disconnected, so we need to restore the ties.
    if accelerator.distributed_type == DistributedType.TPU:
        model.tie_weights()

    # Figure out how many steps we should save the Accelerator states
    checkpointing_steps = args.checkpointing_steps

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if args.with_tracking:
        experiment_config = vars(args)
        # TensorBoard cannot log Enums, need the raw value
        experiment_config["lr_scheduler_type"] = experiment_config[
            "lr_scheduler_type"].value
        accelerator.init_trackers("clm_no_trainer", experiment_config)

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(
        f"  Instantaneous batch size per device = {args.per_device_train_batch_size}"
    )
    logger.info(
        f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
    )
    logger.info(
        f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps),
                        disable=not accelerator.is_local_main_process)
    completed_steps = 0
    if args.start_completed_steps is not None:
        completed_steps = args.start_completed_steps
        progress_bar.update(completed_steps)
    starting_epoch = 0
    end = time.time()

    lastest_output_dir, lastest_completed_steps = None, None
    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint is not None or args.resume_from_checkpoint != "":
            checkpoint_path = args.resume_from_checkpoint
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = [f.name for f in os.scandir(os.getcwd()) if f.is_dir()]
            dirs.sort(key=os.path.getctime)
            path = dirs[
                -1]  # Sorts folders by date modified, most recent checkpoint is the last
            checkpoint_path = path
            path = os.path.basename(checkpoint_path)

        accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")
        accelerator.load_state(checkpoint_path)
        # Extract `epoch_{i}` or `step_{i}`
        training_difference = os.path.splitext(path)[0]

        if "epoch" in training_difference:
            raise NotImplementedError
            starting_epoch = int(training_difference.replace("epoch_", "")) + 1
            resume_step = None
            completed_steps = starting_epoch * num_update_steps_per_epoch
        else:
            # need to multiply `gradient_accumulation_steps` to reflect real steps
            # resume_step = int(training_difference.replace("step_", "")) * args.gradient_accumulation_steps
            resume_step = int(training_difference.replace(
                "checkpoint_", "")) * args.gradient_accumulation_steps
            starting_epoch = resume_step // len(train_dataloader)
            completed_steps = resume_step // args.gradient_accumulation_steps
            resume_step -= starting_epoch * len(train_dataloader)

        lastest_output_dir, lastest_completed_steps = args.resume_from_checkpoint, completed_steps

    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)

    avg_loss = None

    if args.eval_only:
        eval_logs = evaluate(args, accelerator, tokenizer, model,
                             eval_dataloader, evaluator, completed_steps)
        if eval_logs is not None:
            print(args.pretrained_model_name_or_path)
            print(args.pretrained_transformer_path)
            print(eval_logs)
        return

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        if args.resume_from_checkpoint and epoch == starting_epoch and resume_step is not None:
            # We skip the first `n` batches in the dataloader when resuming from a checkpoint
            active_dataloader = accelerator.skip_first_batches(
                train_dataloader, resume_step)
            print("skip first batches", resume_step)
        else:
            active_dataloader = train_dataloader

        for step, batch in enumerate(active_dataloader):
            actions = None
            text_embeds = None
            if args.action_conditioned:
                pixel_values, actions = batch
                actions = actions.to(accelerator.device, non_blocking=True)
                pixel_values = pixel_values.to(accelerator.device,
                                               non_blocking=True)
            elif args.text_conditioned:
                pixel_values, text_embeds = batch
                text_embeds = text_embeds.to(accelerator.device,
                                             non_blocking=True)
                pixel_values = pixel_values.to(accelerator.device,
                                               non_blocking=True)
            else:
                pixel_values = batch.to(accelerator.device, non_blocking=True)

            optimizer.zero_grad()

            with torch.no_grad():
                tokens, labels = accelerator.unwrap_model(tokenizer).tokenize(
                    pixel_values,
                    args.context_length,
                    #   special_token=args.special_token
                )
                # recon = accelerator.unwrap_model(tokenizer).detokenize(tokens, args.context_length, special_token=args.special_token) # for debug
                model_input = {
                    'input_ids': tokens,
                    'labels': labels,
                }
                if args.action_conditioned:
                    model_input['action'] = actions
                if args.text_conditioned:
                    model_input['text_embeds'] = text_embeds

            with accelerator.accumulate(model):
                if args.reward_prediction:
                    outputs, rewards = model(**model_input)
                else:
                    outputs = model(**model_input)
                loss = outputs.loss
                avg_loss = accelerator.gather(
                    loss.repeat(
                        args.per_device_train_batch_size)).float().mean()
                if args.action_recon:
                    avg_action_recon_loss = accelerator.gather(
                        accelerator.unwrap_model(model).action_recon_loss.
                        repeat(
                            args.per_device_train_batch_size)).float().mean()
                accelerator.backward(loss)

                if args.max_grad_norm is not None and accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(),
                                                args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1

            if accelerator.sync_gradients and accelerator.is_main_process:
                batch_time = time.time() - end
                progress_bar.set_postfix(batch_time=batch_time)
                end = time.time()
                # Log metrics
                if completed_steps % args.log_steps == 0:
                    logs = {
                        "batch_time": batch_time,
                        "lr": lr_scheduler.get_last_lr()[0],
                        "loss": avg_loss.item(),
                    }
                    if args.action_recon:
                        logs.update({
                            "action_recon_loss":
                            avg_action_recon_loss.item()
                        })
                    accelerator.log(logs, step=completed_steps)

                # Save model checkpoint
                if completed_steps % checkpointing_steps == 0 and avg_loss < 4.0:
                    output_dir = f"checkpoints/checkpoint_{completed_steps}"
                    if args.output_dir is not None:
                        output_dir = os.path.join(args.output_dir, output_dir)
                    accelerator.save_state(output_dir)
                    lastest_output_dir = output_dir
                    lastest_completed_steps = completed_steps
                    if args.latest_checkpoint_only:
                        latest_checkpoint_path = os.path.join(
                            args.output_dir,
                            f"checkpoints/checkpoint_{completed_steps - checkpointing_steps}"
                        )
                        if os.path.exists(latest_checkpoint_path):
                            os.system(f"rm -rf {latest_checkpoint_path}")

            if accelerator.sync_gradients:
                # Validation
                if completed_steps == args.max_train_steps or (
                        completed_steps % args.validation_steps == 1 and
                    (completed_steps > 1 or not args.skip_first_val)):
                    evaluate(args, accelerator, tokenizer, model,
                             eval_dataloader, evaluator, completed_steps)

                # if avg_loss > 4.0:
                #     accelerator.load_state(lastest_output_dir)
                #     progress_bar.update(lastest_completed_steps - completed_steps)
                #     completed_steps = lastest_completed_steps
                #     print(f"Encounter avg_loss {avg_loss}, load state from", lastest_output_dir)

            if completed_steps >= args.max_train_steps:
                break

    if args.with_tracking:
        accelerator.end_training()

    if args.output_dir is not None:
        accelerator.wait_for_everyone()
        unwrapped_model = accelerator.unwrap_model(model)
        if hasattr(unwrapped_model, "save_pretrained"):
            unwrapped_model.save_pretrained(
                args.output_dir,
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save)
        else:
            if accelerator.is_main_process:
                save_file(unwrapped_model.state_dict(),
                          os.path.join(args.output_dir, "model.safetensors"))
                if hasattr(unwrapped_model, "llm") and hasattr(
                        unwrapped_model.llm, "config"):
                    unwrapped_model.llm.config.save_pretrained(args.output_dir)


if __name__ == "__main__":
    start_train()
